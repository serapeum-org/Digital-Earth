"""Scene3DBase — the core PyVista-plotter plumbing the 3D capability mixins build on.

``Scene3DBase`` owns the :class:`pyvista.Plotter`, the layer registry, and the render/export/context-manager
lifecycle. Capability mixins (terrain, point clouds, volumes, vectors, globe) live in sibling modules and add
``terrain()`` / ``point_cloud()`` / … methods that call ``self.add_mesh(...)``; the public
:class:`digitalearth.three_d.scene3d.Scene3D` composes the base with those mixins — exactly mirroring the 2-D
``Map(GeoLayerBase, RasterMixin, …)`` pattern.

PyVista is a renderer, not a GIS engine: meshes are built from pyramids-sourced numpy (never xarray/rasterio — see
the tier's HARD RULE); all CRS/reproject work stays in pyramids. digitalearth owns the off-screen decision
through the ``three_d.off_screen`` option (default ``"auto"``, which renders headless where there is no display
and on-screen on a desktop); a caller never has to set :data:`pyvista.OFF_SCREEN` themselves, and the
static-image path always renders off-screen on its own (#573).
"""

import logging
import os
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import suppress
from dataclasses import replace as with_fields
from pathlib import Path
from typing import TYPE_CHECKING, Any, Self, Union

import numpy as np

from digitalearth.base.animation import DEFAULT_FPS
from digitalearth.base.bigdata import validate_big_data_threshold
from digitalearth.base.crs import OffLimbError, declared_crs, reproject
from digitalearth.base.custom import custom_kind
from digitalearth.base.display import auto_cmap, needs_reproject
from digitalearth.base.engines import supports
from digitalearth.base.guards import above_zero
from digitalearth.base.options import get_option
from digitalearth.base.registry import (
    OBJECT_SCHEME,
    forget_namespace,
    forget_object,
    kind_info,
    object_namespace,
)
from digitalearth.base.sources import Source
from digitalearth.base.spec import (
    Camera,
    DataRef,
    Encoding,
    FigureSpec,
    LayerSpec,
    PanelSpec,
    Scale,
    Selection,
    Symbology,
)
from digitalearth.three_d.builders.bigdata import DEFAULT_CELL_BUDGET
from digitalearth.three_d.capabilities import CAPABILITIES
from digitalearth.three_d.core.layer import (
    REFERENCE_KEY,
    next_layer_id,
    stored_props,
)
from digitalearth.three_d.core.spread import settle_spread
from digitalearth.three_d.render.animated_page import write_animated_page
from digitalearth.three_d.render.exporters import EXPORTERS, Exporter
from digitalearth.three_d.render.kinds import KINDS
from digitalearth.three_d.render.renderer import Renderer3D
from digitalearth.three_d.view.views import (
    camera_of,
    keep_default_angle,
    named_view,
)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

logger = logging.getLogger(__name__)

#: Anything acceptable as an output destination.
Destination = Union[str, "os.PathLike[str]"]

#: Suffixes :meth:`Scene3DBase.save` renders as a raster frame. PyVista writes the format the suffix names —
#: ``.tif`` really is a TIFF — so this is "a rendered frame", not "a PNG".
IMAGE_SUFFIXES: tuple[str, ...] = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff")

#: The one scene-export suffix :meth:`Scene3DBase.save` does not look up in :data:`SCENE_EXPORTERS`:
#: it routes through :meth:`Scene3DBase.export_html`, which normalises the suffix and guards the
#: VTK build. Named once so the dispatch, the normalisation and the help text cannot drift apart.
HTML_SUFFIX: str = ".html"

#: Suffixes :meth:`Scene3DBase.save` writes geometry to, with the object that writes each
#: (:mod:`digitalearth.three_d.render.exporters`). `.html` is dispatched separately because it routes through
#: :meth:`Scene3DBase.export_html`, which normalises the suffix and guards the VTK build.
SCENE_EXPORTERS: Mapping[str, Exporter] = EXPORTERS

#: Suffixes :meth:`Scene3DBase.save` / :meth:`Scene3DBase.export_vector` write as a vector graphic, through
#: VTK's GL2PS exporter (:meth:`pyvista.Plotter.save_graphic`). GL2PS rasterises what it cannot draw as vectors —
#: a textured surface or a ray-cast volume embeds as a raster inset — so these are "a vector page of the scene",
#: not a guarantee every mark is a path. EXR and other HDR raster formats are deliberately absent: VTK's
#: screenshot path writes 8-bit rasters only, so there is no lossless-float export to offer.
VECTOR_SUFFIXES: tuple[str, ...] = (".svg", ".pdf", ".eps", ".ps", ".tex")


def _reused_categories(scale: Scale | None) -> list[Any] | None:
    """Return a categorical scale's categories — the pass over the column — or ``None``.

    Args:
        scale: The colour encoding's scale, or ``None`` when the caller has none to offer.

    Returns:
        The categories, in the order their colours were assigned, for a categorical scale;
        ``None`` for a non-categorical scale and for ``None`` itself, so the caller categorises the column
        itself as it always did.

        Only the **categories** come back, never the colours the scale carries. Finding the distinct values
        is the pass over the data this reuse exists to save; which colour each of them gets is settled by
        the ``cmap`` this call is drawing with, and a recorded colour that outvoted it left
        ``replace_layer(cmap=...)`` unable to repaint a cloud — ``Set1`` asked for and ``tab10`` painted
        (review R2-H3). Reading no colour also retires the one shape they had to be screened for: a colour
        list as long as its categories whose entries are ``None``, as
        ``Scale.categorical(["a", "b"], [None, None])`` builds and ``color_for`` answers ``None`` for.
    """
    if scale is None or not scale.is_categorical:
        return None
    return list(scale.categories)


def _reused_edges(scale: Scale | None, scheme: Any, k: int) -> tuple[float, ...] | None:
    """Return the class edges a graduated request may draw from the description, or ``None``.

    Args:
        scale: The colour encoding's scale, or ``None`` when the caller has none to offer.
        scheme: The scheme this call is classifying with.
        k: The class count this call is classifying with.

    Returns:
        The recorded edges when they are the edges **this** request asks for — the same scheme, cut into as
        many classes as the request wants — so cutting the column again would hand back the same numbers.
        ``None`` otherwise, and the column is cut here: a description cut with another ``scheme`` or another
        ``k`` is not an answer to this request, and letting it win left ``replace_layer(k=6)`` painting the
        three classes the layer was built with (review R2-H3).

        ``k`` is only asked of a **named** scheme. An explicit sequence of edges carries its own class count
        and :meth:`~digitalearth.base.spec.scale.Scale.breaks_of` ignores ``k`` for it, so there the scheme
        alone settles the question.
    """
    if scale is None or not scale.is_classified or scale.scheme != scheme:
        return None
    if isinstance(scheme, str) and len(scale.breaks) - 1 != k:
        return None
    return scale.breaks


def _category_codes(values: Any, categories: Sequence[Any]) -> tuple[np.ndarray, bool]:
    """Code every value by its position among ``categories``, saying whether they all landed.

    Args:
        values: The colour column, as the caller handed it over.
        categories: The categories to code against, in class order.

    Returns:
        ``(codes, placed)`` — one class index per value with ``NaN`` where it has none, and whether every
        value that **is** a value found a category. `categorical_colors` builds its categories from the
        non-null values alone, so a value the index has no entry for is a missing one; coding it ``NaN``
        rather than defaulting it into category 0 is what stops a feature with no value being painted in
        the first category's colour. ``placed`` is ``False`` only for a value that is not null and still
        found no category, which cannot happen for categories cut from this very column — it is how a
        **reused** set from another column is recognised.
    """
    from digitalearth.base.symbology import is_null

    index = {category: position for position, category in enumerate(categories)}
    codes: list[float] = []
    placed = True
    for value in np.asarray(values, dtype=object).ravel():
        position = index.get(value)
        if position is None:
            codes.append(float("nan"))
            placed = placed and is_null(value)
        else:
            codes.append(float(position))
    return np.array(codes, dtype="float64"), placed


def classified_scalars(
    values: Any, *, scheme: Any | None, k: int, cmap: Any, scale: Scale | None = None
) -> dict[str, Any]:
    """Turn a value column into the ``scalars``/``cmap`` keywords that colour a PyVista layer.

    The 3-D counterpart of the classification the other tiers apply to a choropleth, and deliberately the
    same computation: a graduated ``scheme`` gets its class edges from
    :meth:`~digitalearth.base.spec.scale.Scale.breaks_of` (which reaches the registered classifier, so every
    tier cuts identical edges) and ``scheme="categorical"`` its colours from
    :func:`digitalearth.base.symbology.categorical_colors`, so one ``scheme``/``k``/``cmap`` triple paints the
    same classes here as on a static, interactive or web map.

    What differs is only how the result is handed to the engine. VTK has no notion of class breaks: it maps a
    scalar range through a lookup table. So a classified layer is rendered by replacing the values with their
    **class index** and handing PyVista a table of exactly that many colours — ``clim`` set to
    ``(-0.5, n - 0.5)`` so index *i* lands in the middle of the *i*-th colour. The picture is a flat-filled
    classified layer, which is what the scheme asked for.

    **A missing value stays missing.** A feature whose value is ``NaN``/``None``/``pd.NA`` gets no class
    index at all: it reaches the engine as ``NaN``, and the style carries ``nan_color`` —
    :data:`~digitalearth.base.symbology.MISSING_COLOR`, the same neutral grey the static, interactive and web
    choropleths paint missing data with. A lookup table's NaN colour is VTK's own mechanism for "no value",
    so nothing is squeezed into the ramp to express it. It has to be done deliberately because both
    classifiers would otherwise give missing data a real class: ``np.digitize`` sorts ``NaN`` above every
    edge, so a graduated scheme would clip it into the **top** class and draw it as the column's maximum — a
    hotspot that is not in the data — and a categorical scheme would fall back to the first category.

    Args:
        values: The per-feature values to colour by; coerced to float for the graduated schemes, taken as-is
            (labels or codes) for ``"categorical"``.
        scheme: ``None`` for a continuous ramp over the raw values (the default everywhere);
            ``"categorical"`` for one colour per distinct value; any other
            ``cleopatra.styling.styles.classify`` scheme name (``"quantiles"``, ``"equal_interval"``,
            ``"fisher_jenks"``, …) — or an explicit sequence of class edges — for graduated colouring.
        k: Number of classes for the graduated schemes; ignored when ``scheme`` is ``None`` or
            ``"categorical"``.
        cmap: Colormap name for the ramp / classes. For ``"categorical"`` it is resolved through
            :func:`~digitalearth.base.symbology.resolve_categorical_cmap`, which swaps a continuous default
            for a qualitative one. An explicit **sequence** of colours is taken as given rather than
            sampled, so on a graduated scheme it must carry exactly one colour per class; a shorter list is
            refused, not recycled, because the lookup table would otherwise clamp every class past its end
            onto the last colour and they would all render identically.
        scale: The classification the layer's colour encoding already carries, when the caller has one.
            The builder cuts the same column with the same ``scheme``/``k`` to describe the layer, so
            computing it again here is a second full pass over the data for a result that is by
            construction identical — a cost a large cloud paid even when no key was ever asked for (review
            N4).

            **It is read only as far as it answers this call, never as an override of it.** A graduated
            scheme takes the recorded edges when they are the edges this request asks for — the same
            ``scheme``, cut into ``k`` classes (:func:`_reused_edges`); a categorical one takes the
            recorded **categories**, which is the pass over the column, and samples their colours from
            this call's ``cmap`` (:func:`_reused_categories`). Anything else is classified here as if no
            scale had been passed: a description cut with another ``scheme``, ``k`` or ``cmap`` — which is
            what :meth:`Scene3DBase.replace_layer` installs, since it does not republish the encoding —
            would otherwise decide the picture and silently refuse the restyle (review R2-H3). ``None``
            classifies here too: a column the builder could not cut publishes no scale, and the refusal
            below is the one a caller should see.

    Returns:
        dict: keyword arguments to splat into :meth:`pyvista.Plotter.add_mesh` /
        :meth:`pyvista.Plotter.add_points` — always ``scalars``, ``cmap`` and ``nan_color``, plus ``clim``
        and ``n_colors`` when the layer was classified.

    Raises:
        ValueError: when the column cannot be classified — an unknown scheme, a constant column with no
            spread to split, ``k`` below 1, or (for ``"categorical"``) no non-null values — and when an
            explicit ``cmap`` sequence carries a different number of colours than the scheme produced
            classes. The message names the scheme and ``k`` so the caller can see which of those it was.

    Examples:
        - No scheme is a continuous ramp: the values reach the engine unchanged:
            ```python
            >>> from digitalearth.three_d.core.base import classified_scalars
            >>> style = classified_scalars([1.0, 5.0, 9.0], scheme=None, k=5, cmap="viridis")
            >>> sorted(style), [float(v) for v in style["scalars"]]
            (['cmap', 'nan_color', 'scalars'], [1.0, 5.0, 9.0])

            ```
        - A graduated scheme replaces the values with class indices and supplies one colour per class:
            ```python
            >>> from digitalearth.three_d.core.base import classified_scalars
            >>> style = classified_scalars(
            ...     [1.0, 2.0, 3.0, 40.0], scheme="quantiles", k=2, cmap="viridis"
            ... )
            >>> style["n_colors"], len(style["cmap"]), style["clim"]
            (2, 2, (-0.5, 1.5))
            >>> sorted(set(int(v) for v in style["scalars"]))
            [0, 1]

            ```
        - A categorical scheme gives every distinct value its own colour:
            ```python
            >>> from digitalearth.three_d.core.base import classified_scalars
            >>> style = classified_scalars(
            ...     ["a", "b", "a", "c"], scheme="categorical", k=5, cmap="tab10"
            ... )
            >>> style["n_colors"], [int(v) for v in style["scalars"]]
            (3, [0, 1, 0, 2])

            ```
        - A feature with no value is drawn as missing, never as the top class:
            ```python
            >>> import numpy as np
            >>> from digitalearth.three_d.core.base import classified_scalars
            >>> style = classified_scalars(
            ...     [1.0, 2.0, 3.0, 40.0, np.nan], scheme="quantiles", k=4, cmap="viridis"
            ... )
            >>> [float(v) for v in style["scalars"]]
            [0.0, 1.0, 2.0, 3.0, nan]
            >>> style["nan_color"]
            '#cccccc'

            ```
    """
    from digitalearth.base.symbology import (
        MISSING_COLOR,
        categorical_colors,
        resolve_categorical_cmap,
        sample_cmap,
    )

    if scheme is None:
        return {
            "scalars": np.asarray(values, dtype="float64"),
            "cmap": cmap,
            "nan_color": MISSING_COLOR,
        }

    if isinstance(scheme, str) and scheme.lower() == "categorical":
        resolved = resolve_categorical_cmap(cmap)
        reused = _reused_categories(scale)
        # The description's categories stand in for the pass over the column, which is the cost; the
        # colours are always this call's, sampled from `cmap`. Categorising the categories is the same
        # computation `categorical_colors` would do over the whole column — the distinct values of a set of
        # distinct values are themselves — at the length of the key rather than the length of the data.
        categories, colours = categorical_colors(
            values if reused is None else reused, cmap=resolved
        )
        codes, placed = _category_codes(values, categories)
        if reused is not None and not placed:
            # A recorded set that cannot place a value this column carries was cut from another column, and
            # painting from it draws every unplaced feature as missing data. Categorise here instead.
            categories, colours = categorical_colors(values, cmap=resolved)
            codes, _ = _category_codes(values, categories)
        return _discrete_style(codes, colours)

    numbers = np.asarray(values, dtype="float64")
    edges = _reused_edges(scale, scheme, k)
    if edges is None:
        try:
            edges = Scale.breaks_of(numbers, scheme, k)
        # ValueError, not Exception: get_classifier raises RuntimeError when nothing filled the seam, and
        # swallowing that would present a wiring failure as bad data. The other two tiers already let it
        # through, so catching it here made the three disagree on exactly that case.
        except ValueError as error:  # unknown scheme, constant column, k < 1 …
            # Scale's own message already names the scheme and `k`, and there is no column here to add, so
            # this only normalises the exception type the tiers raise.
            raise ValueError(f"cannot classify values: {error}") from error
    # `edges` bounds the classes, so it holds one more entry than there are classes; digitize against the
    # interior edges to land every value in 0 .. n_classes - 1 (clip catches the closed upper bound).
    n_classes = max(len(edges) - 1, 1)
    codes = np.clip(
        np.digitize(numbers, np.asarray(edges)[1:-1]), 0, n_classes - 1
    ).astype("float64")
    # `np.digitize` sorts NaN above every edge, so a missing value would be clipped into the top class and
    # render as the column's maximum. `classify` already cut the edges from the finite values alone, so the
    # classes themselves are unaffected — only the missing values need lifting back out of the ramp.
    codes[np.isnan(numbers)] = np.nan
    colours = sample_cmap(cmap, n_classes)
    if len(colours) != n_classes:
        # A colormap *name* is sampled to fit; an explicit sequence is taken as given. `_discrete_style`
        # then derives `clim`/`n_colors` from the sequence's length, so a short one clamped every class past
        # its end onto the last colour — three of five classes vanished with no warning (review M5).
        raise ValueError(
            f"cannot classify values (scheme={scheme!r}, k={k}): cmap has {len(colours)} colours for "
            f"{n_classes} classes; pass one colour per class, or a colormap name to sample"
        )
    return _discrete_style(codes, colours)


def _discrete_style(codes: np.ndarray, colours: list[str]) -> dict[str, Any]:
    """Build the add_mesh keywords that paint integer ``codes`` with one flat colour each.

    Args:
        codes: Per-feature class index, ``0 .. len(colours) - 1``, with ``NaN`` where the feature had no
            value to classify.
        colours: One colour per class, in class order.

    Returns:
        dict: ``scalars``/``cmap``/``clim``/``n_colors``/``nan_color`` for :meth:`pyvista.Plotter.add_mesh`.
        ``clim`` is half-open around the integers so each index sits at the centre of its colour band rather
        than on the boundary between two, and ``nan_color`` is what the lookup table paints the ``NaN``
        codes with — so missing data reads as missing instead of borrowing a class's colour.
    """
    from digitalearth.base.symbology import MISSING_COLOR

    return {
        "scalars": codes,
        "cmap": colours,
        "clim": (-0.5, len(colours) - 0.5),
        "n_colors": len(colours),
        "nan_color": MISSING_COLOR,
    }


def supported_destinations() -> str:
    """Return the "use one of these suffixes" sentence :meth:`Scene3DBase.save` raises with.

    Kept next to :data:`IMAGE_SUFFIXES` / :data:`SCENE_EXPORTERS` so the error text and the dispatch table
    cannot drift apart.

    Returns:
        The supported suffixes, split into the two families ``save`` dispatches.

    Examples:
        ```python
        >>> from digitalearth.three_d.core.base import supported_destinations
        >>> supported_destinations().startswith("use a raster-frame suffix")
        True

        ```
    """
    frames = " ".join(IMAGE_SUFFIXES)
    exports = " ".join([HTML_SUFFIX, *sorted(SCENE_EXPORTERS)])
    vectors = " ".join(VECTOR_SUFFIXES)
    return (
        f"use a raster-frame suffix ({frames}), a vector-graphic suffix ({vectors}) "
        f"or a scene-export suffix ({exports})"
    )


def house_theme() -> "pv.themes.Theme":
    """Return Digital-Earth's default PyVista theme (document-style, anti-aliased).

    Returns:
        pyvista.themes.Theme: a tuned :class:`pyvista.themes.DocumentTheme` — white background, `viridis`
        default colormap, SSAA anti-aliasing, and no notebook backend of its own — for clean publication-grade frames.

    Examples:
        - Read back the settings a scene renders with by default:
            ```python
            >>> from digitalearth.three_d.core.base import house_theme
            >>> theme = house_theme()
            >>> theme.cmap
            'viridis'
            >>> theme.background.hex_rgb
            '#ffffff'
            >>> theme.anti_aliasing
            'ssaa'

            ```
        - Every call hands back a fresh theme, so tweaking one scene's colours leaves the next untouched:
            ```python
            >>> from digitalearth.three_d.core.base import house_theme
            >>> mine = house_theme()
            >>> mine.cmap = "magma"
            >>> house_theme().cmap
            'viridis'

            ```

    See Also:
        Scene3DBase: applies this theme whenever its `theme` argument is left as `None`.
    """
    import pyvista as pv

    theme = pv.themes.DocumentTheme()
    theme.background = "white"
    theme.cmap = "viridis"
    theme.anti_aliasing = "ssaa"
    theme.font.color = "black"
    # A theme takes this from the environment. Left there it would hide a later `pv.set_jupyter_backend()`, which has
    # the same starting point.
    theme.jupyter_backend = None
    return theme


def _env_flag(env: Mapping[str, str], key: str) -> bool:
    """Read ``env[key]`` as a boolean, so ``0``/``false``/``no``/``off``/empty read as false (#573).

    Raw string truthiness would read ``CI=false`` or ``PYVISTA_OFF_SCREEN=0`` — a hand-set opt-*out* — as
    true, since any non-empty string is truthy. This parses the common opt-out spellings instead.

    Args:
        env: The process environment (``os.environ`` in production, a literal in tests).
        key: The variable to read.

    Returns:
        ``True`` only when the variable is set to a truthy spelling.
    """
    return env.get(key, "").strip().lower() not in ("", "0", "false", "no", "off")


def _headless(env: Mapping[str, str], platform: str, pyvista_off_screen: bool) -> bool:
    """Decide whether the ``"auto"`` off-screen setting should render headless (#573).

    Pure so it is testable without a real display: it reads only its arguments, not the live environment.
    A render is headless when there is no window server to open onto. In priority order:

    - a PyVista global/env the caller set by hand wins (``pyvista.OFF_SCREEN`` / a truthy ``PYVISTA_OFF_SCREEN``)
      — the power-user fallback the issue allows, so an existing workflow that set it keeps working;
    - a known CI runner (a truthy ``CI``) is headless, including on Windows and macOS where there is no display
      variable to key off;
    - macOS (Aqua) and Windows desktops always have a window server, so they are on-screen (a genuinely
      headless Windows service without ``CI`` is the documented gap — pass ``off_screen=`` or set the option);
    - any other POSIX host (Linux/BSD) is headless only when it has no ``DISPLAY`` / ``WAYLAND_DISPLAY``.

    Args:
        env: The process environment (``os.environ`` in production, a literal in tests).
        platform: ``sys.platform`` — ``"darwin"`` / ``"win32"`` name the always-windowed desktops; everything
            else is treated as X11/Wayland-style and gated on the display variables.
        pyvista_off_screen: Whether PyVista's own ``OFF_SCREEN`` global is set.

    Returns:
        ``True`` to render off-screen, ``False`` to open a window.
    """
    if pyvista_off_screen or _env_flag(env, "PYVISTA_OFF_SCREEN"):
        return True
    if _env_flag(env, "CI"):
        return True
    if platform == "darwin" or platform.startswith("win"):
        return False
    return not env.get("DISPLAY") and not env.get("WAYLAND_DISPLAY")


def _auto_off_screen() -> bool:
    """Resolve the ``"auto"`` off-screen setting against the live environment (#573)."""
    import sys

    import pyvista as pv

    return _headless(os.environ, sys.platform, bool(getattr(pv, "OFF_SCREEN", False)))


def _resolve_off_screen(explicit: bool | None) -> bool:
    """Resolve a scene's effective off-screen mode, digitalearth owning the decision (#573).

    The precedence the issue asks for: a per-call ``off_screen=`` wins; otherwise the
    ``three_d.off_screen`` package option decides (``True``/``False`` outright, or ``"auto"`` →
    :func:`_auto_off_screen`). The raw PyVista global is never the interface — it is consulted only inside
    ``"auto"`` as a power-user fallback — so a caller never has to set ``pyvista.OFF_SCREEN`` themselves.

    Args:
        explicit: The constructor's ``off_screen`` argument; ``None`` means "decide for me".

    Returns:
        A concrete ``bool`` the plotter is built with, so the render never silently follows a global.
    """
    if explicit is not None:
        return bool(explicit)
    setting = get_option("three_d.off_screen")
    if isinstance(setting, bool):
        return setting
    return _auto_off_screen()


def _pyvista_vtk_root() -> str:
    """Return the top-level VTK package pyvista is bound to (``vtkmodules`` for a stock build).

    pyvista resolves this itself and caches it as ``pyvista._vtk._VTK_ROOT``, which is the authoritative
    answer: the backend can be any distribution name, not only a ``vtk``-prefixed one — ``PYVISTA_VTK_BACKEND``
    names it outright, and ``cvista`` is selected merely by being importable. That attribute arrived in pyvista
    0.49, exactly the versions where the trame component branch is reachable. On 0.48, where it is absent, the
    MRO of a pyvista type gives the same answer for every stock build.

    Returns:
        The package name, e.g. ``"vtkmodules"``.
    """
    import pyvista as pv

    resolved = getattr(getattr(pv, "_vtk", None), "_VTK_ROOT", None)
    if resolved:
        return str(resolved)
    for klass in pv.PolyData.__mro__:
        root: str = klass.__module__.split(".")[0]
        if root.startswith("vtk"):
            return root
    return "vtkmodules"


def _trame_vtk_root() -> str:
    """Return the top-level VTK package trame will use.

    trame resolves its VTK binding through ``VTK_MODULE_NAME``, caching the import as ``vtk_module``.

    Returns:
        The package name, e.g. ``"vtkmodules"``.
    """
    resolved = sys.modules.get("vtk_module")
    if resolved is not None:
        return resolved.__name__
    return os.environ.get("VTK_MODULE_NAME", "vtkmodules")


def _require_one_vtk_build() -> None:
    """Raise if trame and pyvista are bound to different VTK builds.

    A process must use one VTK build: objects cannot be shared between two, and handing a mesh from one to a
    renderer built against the other fails deep inside trame on a wrapped-type mismatch. pyvista 0.49 makes
    this check inside its (deprecated) ``Plotter.export_html`` and raises a ``RuntimeError`` rather than an
    ``ImportError``, so a misconfiguration cannot be mistaken for a missing package; going straight to the
    plotter component skips it. pyvista 0.48 makes no such check anywhere. Running it here therefore restores
    it on the component branch and adds it on the fallback, so every export is guarded on both versions.

    Raises:
        RuntimeError: If the two roots differ, naming the variable to set.
    """
    trame_root, pyvista_root = _trame_vtk_root(), _pyvista_vtk_root()
    if trame_root != pyvista_root:
        raise RuntimeError(
            f"trame is using the {trame_root!r} VTK build but PyVista is using {pyvista_root!r}. Objects "
            f"cannot be shared between two VTK builds — set VTK_MODULE_NAME={pyvista_root} before importing "
            "trame, or install a single VTK."
        )


#: The id of the one panel a 3-D scene draws into. A scene is a single view of a single set of layers, so the
#: figure it writes has exactly one panel; the name is fixed so a stored figure reads the same way every time.
PANEL_ID: str = "scene"

#: Where a scene looks from before anything has been drawn or asked for — the isometric view a reader expects
#: of a 3-D figure. PyVista fits its own camera to the first mesh, so this is what the description says until
#: either the scene has rendered or a caller sets a camera.
DEFAULT_CAMERA: Camera = Camera((1.0, -1.0, 1.0))


def _vector3(values: Any) -> tuple[float, float, float]:
    """Return VTK's three coordinates as the triple a `Camera` field holds.

    Args:
        values: A position, focal point or up vector, as PyVista hands it out.

    Returns:
        The three values as floats.
    """
    x, y, z = (float(value) for value in values)
    return x, y, z


def _with_panel_layers(figure: FigureSpec) -> FigureSpec:
    """Return `figure` with its panel listing exactly the layers in its tree.

    Args:
        figure: The figure to correct.

    Returns:
        The figure, with the panel's `layers` in tree order. A scene has one panel showing everything, so the
        panel follows the tree rather than being maintained beside it.
    """
    panel = with_fields(figure.panels[0], layers=tuple(figure.layers.ids))
    return with_fields(figure, panels=(panel,))


class Scene3DBase:
    """Core single-:class:`pyvista.Plotter` host: layer registry + render/export lifecycle.

    **The scene has one display CRS, and every layer is placed in it.** Given as `crs=`, or — when omitted —
    taken from the first layer that declares a CRS, so a scene whose layers share one CRS reprojects nothing
    and renders exactly as its data is. A later layer in another CRS is reprojected through pyramids
    (`Dataset.spatial.to_crs` / `FeatureCollection.to_crs`) before it becomes geometry; data that declares no CRS — a
    bare array, a hand-built mesh — is placed as given. `globe()` draws in EPSG:4326 and declares it. Unlike a
    2-D map, the camera, not a projection, then decides what the viewer sees.

    Args:
        off_screen: Render without opening a window. ``None`` (default) lets digitalearth decide via the
            ``three_d.off_screen`` option (``"auto"`` by default); an explicit ``True``/``False`` is the
            highest-priority override. A caller never needs to set :data:`pyvista.OFF_SCREEN` (#573).
        window_size: Render window size in pixels (``(width, height)``).
        theme: A PyVista theme to apply. ``None`` uses :func:`house_theme`.
        strict: How a layer with nothing to draw is handled. ``False`` (default) skips it with a warning
            naming the layer and why, so one empty layer never kills a composed scene; ``True`` raises
            :class:`~digitalearth.base.crs.OffLimbError` instead.
        crs: The display CRS every layer is placed in. `None` (default) takes the CRS of the first layer that
            declares one.
        **plotter_kwargs: Forwarded to :class:`pyvista.Plotter`.

    Attributes:
        plotter: The wrapped :class:`pyvista.Plotter`.
        layers: Registered ``(mesh, actor)`` pairs, in add order.
        strict: Whether an empty layer raises rather than being skipped (see ``strict`` above).
        display_crs: The CRS the scene draws in, or `None` while no `crs=` was given and no layer has declared
            one (see the paragraph above).

    Examples:
        - A scene given a display CRS reports it before any layer is added, and builds no plotter to do so:
            ```python
            >>> from digitalearth.three_d.core.base import Scene3DBase
            >>> scene = Scene3DBase(off_screen=True, crs=4326)
            >>> scene.display_crs, scene.layers
            (4326, [])
            >>> scene.close()

            ```
        - Build a scene, stack two meshes on its single plotter, and read the layer registry back:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.core.base import Scene3DBase
            >>> scene = Scene3DBase(off_screen=True)
            >>> _ = scene.add_mesh(pv.Sphere())
            >>> _ = scene.add_mesh(pv.Cube(center=(3, 0, 0)))
            >>> len(scene.layers)
            2
            >>> scene.close()

            ```
        - Size the render window, then render a frame from it:
            ```python
            >>> from digitalearth.three_d.core.base import Scene3DBase
            >>> scene = Scene3DBase(off_screen=True, window_size=(320, 240))
            >>> list(scene.plotter.window_size)
            [320, 240]
            >>> scene.screenshot().ndim
            3
            >>> scene.close()

            ```
        - Used as a context manager the plotter is closed on the way out, even if the body raises:
            ```python
            >>> import pyvista as pv
            >>> from digitalearth.three_d.core.base import Scene3DBase
            >>> with Scene3DBase(off_screen=True) as scene:
            ...     _ = scene.add_mesh(pv.Sphere())
            ...     len(scene.layers)
            1

            ```

    See Also:
        digitalearth.three_d.scene3d.Scene3D: composes this base with the terrain/point-cloud/volume/vector
            capability mixins, and is the class to use directly.
    """

    def __init__(
        self,
        off_screen: bool | None = None,
        window_size: tuple[int, int] = (1024, 768),
        theme: "pv.themes.Theme | None" = None,
        strict: bool = False,
        crs: Any = None,
        **plotter_kwargs: Any,
    ):
        """Build the 3-D scene; the PyVista plotter behind it is built when something first needs it.

        Args:
            off_screen: Render without opening a window. `None` (default) lets digitalearth decide via the
                `three_d.off_screen` option (`"auto"` by default: headless where there is no display,
                on-screen on a desktop); `True`/`False` overrides it. No `pyvista.OFF_SCREEN` needed (#573).
            window_size: Render size in pixels, used for both the window and `screenshot`.
            theme: PyVista theme; defaults to the package's document-style theme.
            strict: Raise `OffLimbError` for a layer with nothing to draw — an empty point table, a DEM with
                no finite elevation — instead of skipping it with a warning.
            crs: The display CRS every layer is placed in. `None` takes the CRS of the first layer that
                declares one.
            **plotter_kwargs: Forwarded to `pyvista.Plotter` when it is built.
        """
        self._plotter_settings: dict[str, Any] = {
            "off_screen": off_screen,
            "window_size": list(window_size),
            "theme": theme,
            **plotter_kwargs,
        }
        self._plotter: pv.Plotter | None = None
        #: What the scene draws, as data. Every builder adds a layer to it; `figure_spec` hands it out with the
        #: live camera on its panel.
        self._figure: FigureSpec = FigureSpec(
            panels=(PanelSpec(PANEL_ID, DEFAULT_CAMERA),)
        )
        #: Draws the figure onto the plotter, and holds the `(mesh, actor)` pair of every drawn layer.
        self._renderer: Renderer3D = Renderer3D(self)
        #: The objects a caller handed to `add_mesh`/`add_volume`, keyed by layer id (#293).
        self._custom: dict[str, Any] = {}
        #: This scene's prefix in the process-global object registry, so its in-memory sources are its own
        #: and not whichever scene numbered its layers the same way last (review H1).
        self._objects_ns: str = object_namespace()
        #: The camera a caller set, and whether they set one. Applied to the plotter before each render, since
        #: PyVista resets its own camera to fit the first mesh added.
        self._camera: Camera = DEFAULT_CAMERA
        self._camera_set: bool = False
        #: The vertical view scale, kept here so it survives a plotter that has not been built yet and so it
        #: can be written onto the figure's camera.
        self._vertical: float = 1.0
        # What the viewer moves each imported model with, by layer id.
        self._model_widgets: dict[str, Any] = {}
        # What read each animated model, which is what can move its parts.
        self._model_importers: dict[str, Any] = {}
        #: How the scene's figure furniture is drawn (#203), keyed by the method that asked for it — the
        #: title's size, colour and subtitle. Kept here, beside the view scale and the camera, for the same
        #: reason: it belongs to the scene rather than to whichever plotter happens to exist, so
        #: `_dress_plotter` puts it onto a window the scene has just been given. The heading itself is on the
        #: figure instead, as the panel's own `title`, since `PanelSpec` carries one.
        self._decoration: dict[str, Any] = {}
        #: How each layer's colour key is *drawn*, keyed by layer id (order 24) — the title the scalar bar is
        #: currently on the plotter under, whether the layer is in the keyed list, and the row labels a caller
        #: overrode. The same split as `_decoration`: what the key **is** travels on the layer's encoding as a
        #: `Guide`, and this is the drawing state that cannot, because a bar's title is a slot on one plotter
        #: rather than a property of the figure. :func:`~digitalearth.three_d.legends.legend.redraw_guides` owns it
        #: and prunes an entry when its layer goes.
        self._guides: dict[str, dict[str, Any]] = {}
        #: Whether a layer with nothing to draw raises instead of being skipped with a warning.
        self.strict: bool = strict
        #: The CRS every layer is placed in; `None` until given or declared by the first layer carrying one.
        self.display_crs: Any = crs
        #: Cells above which a layer takes this tier's big-data route (#207, contract C8). The scene-wide reach
        #: of the cutoff: every builder that can reduce reads it, and each takes its own
        #: `big_data_threshold=` for one call without changing this. **Cells, not rows** — see
        #: :data:`~digitalearth.three_d.builders.bigdata.DEFAULT_CELL_BUDGET`.
        self.big_data_threshold: int = DEFAULT_CELL_BUDGET

    @property
    def plotter(self) -> "pv.Plotter":
        """The PyVista plotter the scene draws on, built the first time it is asked for.

        Building a scene opens no render window: describing layers needs none, and a scene that is only
        described never pays for one. The settings given to the constructor are applied when the plotter is
        built, with :func:`house_theme` when no theme was given.

        Returns:
            The scene's `pyvista.Plotter`.

        Examples:
            - The plotter carries the size the scene was built with:
                ```python
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True, window_size=(320, 240))
                >>> list(scene.plotter.window_size)
                [320, 240]
                >>> scene.close()

                ```
            - Asking twice returns the same plotter:
                ```python
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> scene.plotter is scene.plotter
                True
                >>> scene.close()

                ```
        """
        if self._plotter is None:
            import pyvista as pv

            settings = dict(self._plotter_settings)
            settings["theme"] = settings["theme"] or house_theme()
            # Resolve the off-screen decision HERE, at the lazy build, not in `__init__` (#573 review M1):
            # describing a scene then stays renderer-free (no pyvista import at construction), and a late
            # `set_option`/`DISPLAY`/`pyvista.OFF_SCREEN` change made before the first render is still honoured.
            settings["off_screen"] = _resolve_off_screen(settings["off_screen"])
            self._plotter = pv.Plotter(**settings)
            self._dress_plotter()
        return self._plotter

    @plotter.setter
    def plotter(self, plotter: Any) -> None:
        """Replace the plotter the scene draws on.

        The scene's view state — its vertical exaggeration and its camera — is applied to the new plotter,
        which is what makes this a swap of the *window* rather than a reset of the scene.

        Args:
            plotter: The plotter to use from now on; a stand-in with the methods the scene calls will do.
        """
        self._plotter = plotter
        # A stand-in need not implement the whole view API; it is still a valid plotter to draw on, and
        # `_dress_plotter` applies whichever halves it has (review L14).
        self._dress_plotter()

    def _dress_plotter(self) -> None:
        """Put the scene's own view state and figure furniture onto the plotter it is about to draw on.

        A view scale or a camera set before anything was drawn belongs to the scene, not to whichever plotter
        happens to exist, so both are applied to a window the scene has just been given — whether it built it
        or a caller handed it over. Only the lazy build did this, so swapping a plotter in silently reverted
        the scene to true scale and PyVista's default viewpoint, permanently (review M7).

        The scene's decoration is the same kind of state and is applied here for the same reason (#203):
        `set_title()` on a described scene must not force a render window open, and a heading drawn only at
        the call would be missing from the window that is finally built — and from the next one the scene is
        handed. :func:`~digitalearth.three_d.decoration.decoration.redraw_decoration` reads the heading off the figure
        and its styling off :attr:`_decoration`.

        The scale is applied unconditionally: `set_scale(zscale=1.0)` leaves a fresh plotter at
        `[1.0, 1.0, 1.0]`, so skipping it for the identity bought nothing and asked a float to be exactly 1.0
        to be correct.
        """
        plotter = self._plotter
        if plotter is None:  # pragma: no cover - only called with one in hand
            return
        keep_default_angle(plotter)
        if hasattr(plotter, "set_scale"):
            plotter.set_scale(zscale=self._vertical, render=False)
        self._apply_camera()
        # Imported here rather than at module level: `decoration` is one of the builder modules, and every one
        # of them declares this class as its typing base, so a module-level import would close a cycle.
        from digitalearth.three_d.decoration.decoration import redraw_decoration

        redraw_decoration(self)

    def _place(self, data: Any, *, layer: str) -> Any:
        """Return `data` in the scene's display CRS, adopting the data's CRS when the scene has none yet.

        Args:
            data: A layer's input — a pyramids `Dataset` or `FeatureCollection`, a `GeoDataFrame`, a `Source`,
                a `PointArrays`, or a bare array.
            layer: The builder's name, for the message.

        Returns:
            `data` itself when it declares no CRS, when it sets the scene's CRS, or when it is already in it;
            otherwise the reprojected data.

        Raises:
            ValueError: when `data` is in another CRS and cannot be reprojected — a `Source` or `PointArrays`,
                which hold coordinates rather than a warpable dataset.
            OffLimbError: when the reprojection places none of the data.

        Examples:
            - The first layer carrying a CRS sets the scene's; data with none is placed as given:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> placed = scene._place(np.zeros((2, 3)), layer="demo")
                >>> scene.display_crs is None
                True
                >>> _ = scene._place(Dataset.read_file("examples/data/acc4000.tif"), layer="demo")
                >>> scene.display_crs
                32618

                ```
        """
        own = declared_crs(data)
        if own is None:
            return data
        if self.display_crs is None:
            self.display_crs = own
            return data
        if not needs_reproject(data, self.display_crs):
            return data
        if not supports(data, "to_crs"):
            raise ValueError(
                f"{layer}() got data in {own!r}, but this scene is drawn in {self.display_crs!r}, and a "
                f"{type(data).__name__} cannot be reprojected; reproject it in pyramids first "
                "(Dataset.spatial.to_crs / FeatureCollection.to_crs)"
            )
        return reproject(data, self.display_crs)

    def _skip_empty(self, layer: str, reason: str) -> None:
        """Report that ``layer`` drew nothing, by warning (default) or raising (``strict=True``).

        A 3-D scene is usually composed from several layers, and one of them having nothing to place — an
        all-nodata DEM tile, a feature collection whose geometries carry no rings, an empty point table — is
        not a reason to lose the other layers. So the default is to skip it and say so at ``WARNING``, which
        is visible without configuring logging; otherwise the only symptom is a missing layer.

        ``strict=True`` is for pipelines where a silently absent layer is worse than a failure: it raises
        :class:`~digitalearth.base.crs.OffLimbError`, the same type the 2-D tiers use for "none of the data
        could be placed".

        Args:
            layer: The public method that drew nothing, named in the warning / error.
            reason: Why there was nothing to draw, phrased to complete "``layer``: ``reason``".

        Raises:
            OffLimbError: when the scene was constructed with ``strict=True``.
        """
        if self.strict:
            raise OffLimbError(f"{layer}: {reason}")
        logger.warning("%s: %s — nothing drawn", layer, reason)

    @property
    def vertical_exaggeration(self) -> float:
        """The vertical (z) scale the whole scene is rendered at (``1.0`` = true scale).

        Exaggeration is a property of the **view**, never of the geometry. PyVista applies it as a renderer
        transform (:meth:`pyvista.Plotter.set_scale`), which scales every actor — including ones added after it
        is set — so one scene has exactly one exaggeration, the value can be read back, and changing it costs a
        camera reset rather than a mesh rebuild. :meth:`digitalearth.three_d.Scene3D.terrain`'s
        ``z_exaggeration`` argument sets this.

        Returns:
            float: the current z scale.

        Examples:
            - A fresh scene renders at true scale; the value set reads straight back:
                ```python
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> scene.vertical_exaggeration
                1.0
                >>> scene.vertical_exaggeration = 4.0
                >>> scene.vertical_exaggeration
                4.0
                >>> scene.close()

                ```
            - It is the view that stretches, not the mesh — and a layer added afterwards is stretched too:
                ```python
                >>> import pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> scene.vertical_exaggeration = 4.0
                >>> sphere = pv.Sphere()
                >>> actor = scene.add_mesh(sphere)
                >>> round(sphere.bounds[5] - sphere.bounds[4], 3)
                1.0
                >>> round(actor.scale[2], 3)
                4.0
                >>> scene.close()

                ```
        """
        if self._plotter is None:
            # Readable before anything is drawn: the value belongs to the view (`Camera.vertical_exaggeration`),
            # and asking for it should not build a render window (#290).
            return self._vertical
        return float(self._plotter.renderer.scale[2])

    @vertical_exaggeration.setter
    def vertical_exaggeration(self, factor: float) -> None:
        """Set the scene's vertical (z) view scale.

        Args:
            factor: The z scale to render at (``1.0`` = true scale, ``>1`` accentuates relief).
        """
        self._vertical = float(factor)
        if self._plotter is not None:
            self._plotter.set_scale(zscale=float(factor), render=False)
        self._renderer.stretch_labels()
        settle_spread(self, self._renderer)
        if self._plotter is not None and self._decoration.get("lights"):
            from digitalearth.three_d.decoration.look import place_lights

            place_lights(self)

    def _auto_cmap(
        self, source: Source, cmap: str | None, fallback: str = "viridis"
    ) -> str:
        """Resolve a colormap: the caller's ``cmap`` if given, else the autostyle default.

        Mirrors the ``interactive`` and ``web`` tiers' ``_auto_cmap`` (and the static ``Map``'s ``auto_style``
        call), so a variable is drawn in the same colours whichever tier renders it — the same
        :func:`digitalearth.base.autostyle.auto_style` variable→style lookup, including the ECMWF-Magics match.
        ``fallback`` is the tier's own last-resort literal, and sits *behind* the lookup: it is reached only
        when ``auto_style`` yields no colormap at all.

        Args:
            source: The :class:`~digitalearth.base.sources.Source` whose variable drives the lookup.
            cmap: The caller-supplied colormap, or ``None`` to auto-resolve.
            fallback: Colormap to fall back on when the lookup yields none.

        Returns:
            The colormap name to use.
        """
        return auto_cmap(source, cmap, fallback)

    def _add_custom(
        self,
        obj: Any,
        *,
        name: Any,
        band: Any,
        volume: bool,
        color_field: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Register an object the caller built, and draw it.

        Args:
            obj: The PyVista mesh or volume.
            name: The id to address it by; `None` numbers it.
            band: Where it is drawn (#292); `None` draws it among the data.
            volume: Whether it is ray-cast (`add_volume`) rather than surfaced (`add_mesh`).
            color_field: The field the object's colour encodes, published as a colour `Encoding` on the
                layer so a key can explain it (#349); `None` records no colour encoding.
            **kwargs: Forwarded to PyVista.

        Returns:
            The actor PyVista produced.
        """
        # Built before the object is held, so an empty `color_field` is refused by `Encoding.by_field`
        # without leaving a held object under an id no layer owns.
        encodings = (
            {"color": Encoding.by_field("color", color_field)}
            if color_field is not None
            else None
        )
        layer_id = next_layer_id(self._figure.layers, custom_kind("pyvista"), name)
        self._custom[layer_id] = obj
        # The object is held before the draw, because the drawer reads it from there — so every way out of
        # the draw has to put it back if no layer was recorded. A rejected keyword propagated with the
        # object still held under an id no layer owned (review L8).
        try:
            actor = self._add_described_layer(
                kind=custom_kind("pyvista"),
                name=layer_id,
                band=band,
                volume=volume,
                encodings=encodings,
                **kwargs,
            )
        except BaseException:
            # `BaseException`, the class the three renderers already catch: what the restore has to survive is
            # the draw stopping part-way, and a `KeyboardInterrupt` stops it exactly as an error does. Three
            # tiers signing one contract with two answers to "what is a refusal" is the drift (review N2).
            self._custom.pop(layer_id, None)
            raise
        if (
            actor is None
        ):  # pragma: no cover - the object was stored a line above, so the drawer finds it and never skips
            self._custom.pop(layer_id, None)
        return actor

    def add_mesh(
        self,
        mesh: Any,
        *,
        name: Any = None,
        band: Any = None,
        color_field: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Add a PyVista ``mesh`` to the scene and register it as a layer.

        The low-level entry point the capability mixins build on. ``kwargs`` pass straight to
        :meth:`pyvista.Plotter.add_mesh` (``scalars``, ``cmap``, ``opacity``, ``show_edges``, ``pbr`` …).

        An object you build yourself is a **custom layer**: what a figure keeps is its description — an id, the
        kind `custom:pyvista`, a label, a band and whether it is visible — and never the object, which has no
        description to write. The object stays with the scene that was handed it, so a figure saved and loaded
        again names the layer but cannot rebuild it, and another backend cannot draw it at all
        (:mod:`digitalearth.base.custom` says which case a reader is in). Name what the object's colour
        encodes with ``color_field`` and the layer carries a colour key, published as
        ``Encoding.by_field("color", color_field)`` the way a builder's is (#349).

        Args:
            mesh: Any PyVista dataset (``ImageData``/``StructuredGrid``/``PolyData``/``UnstructuredGrid``).
            color_field: The name of the value the mesh's colour encodes. Names it so the custom layer carries
                a colour key for :meth:`colorbar`/:meth:`legend` (#349); ``None`` leaves it keyless.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered :class:`pyvista.Actor`.

        Examples:
            - Add one mesh and find it, paired with its actor, in the layer registry:
                ```python
                >>> import pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> actor = scene.add_mesh(pv.Sphere())
                >>> mesh, registered = scene.layers[0]
                >>> registered is actor
                True
                >>> scene.close()

                ```
            - Style the mesh through ``kwargs``, then tune the returned actor further:
                ```python
                >>> import numpy as np, pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> grid = pv.ImageData(dimensions=(8, 8, 1))
                >>> grid.point_data["z"] = np.linspace(0.0, 1.0, 64)
                >>> scene = Scene3DBase(off_screen=True)
                >>> actor = scene.add_mesh(grid, scalars="z", cmap="terrain", show_edges=True)
                >>> actor.prop.opacity = 0.5
                >>> len(scene.layers)
                1
                >>> scene.close()

                ```

        See Also:
            add_volume: the ray-cast counterpart, for scalar fields rather than surfaces.
        """
        return self._add_custom(
            mesh, name=name, band=band, volume=False, color_field=color_field, **kwargs
        )

    def add_volume(
        self,
        volume: Any,
        *,
        name: Any = None,
        band: Any = None,
        color_field: str | None = None,
        **kwargs: Any,
    ) -> Any:
        """Add a volumetric ``volume`` (ray-cast rendering) and register it as a layer.

        An object you build yourself is a **custom layer**: what a figure keeps is its description — an id, the
        kind `custom:pyvista`, a label, a band and whether it is visible — and never the object, which has no
        description to write. The object stays with the scene that was handed it, so a figure saved and loaded
        again names the layer but cannot rebuild it, and another backend cannot draw it at all
        (:mod:`digitalearth.base.custom` says which case a reader is in). Name what the object's colour
        encodes with ``color_field`` and the layer carries a colour key, published as
        ``Encoding.by_field("color", color_field)`` the way a builder's is (#349).

        Args:
            volume: An ``ImageData``/``UnstructuredGrid`` carrying a scalar field to ray-cast.
            color_field: The name of the value the volume's colour encodes. Names it so the custom layer
                carries a colour key for :meth:`colorbar`/:meth:`legend` (#349); ``None`` leaves it keyless.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_volume`.

        Returns:
            The registered volume actor.

        Examples:
            - Ray-cast a 3-D scalar field and see it registered as one layer:
                ```python
                >>> import numpy as np, pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> grid = pv.ImageData(dimensions=(6, 6, 6))
                >>> grid.cell_data["v"] = np.linspace(0.0, 1.0, 125)
                >>> scene = Scene3DBase(off_screen=True)
                >>> _ = scene.add_volume(grid, cmap="viridis")
                >>> len(scene.layers)
                1
                >>> scene.close()

                ```
            - A volume and a surface share the one plotter, stacking in add order:
                ```python
                >>> import numpy as np, pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> grid = pv.ImageData(dimensions=(6, 6, 6))
                >>> grid.cell_data["v"] = np.linspace(0.0, 1.0, 125)
                >>> scene = Scene3DBase(off_screen=True)
                >>> _ = scene.add_volume(grid)
                >>> _ = scene.add_mesh(pv.Sphere(radius=1.0, center=(2, 2, 2)))
                >>> len(scene.layers)
                2
                >>> scene.close()

                ```

        See Also:
            add_mesh: the surface counterpart, and the method the capability mixins call.
        """
        return self._add_custom(
            volume, name=name, band=band, volume=True, color_field=color_field, **kwargs
        )

    @property
    def figure_spec(self) -> FigureSpec:
        """What the scene draws, as data: its layers, their sources, and the camera it is seen from.

        Returns:
            A :class:`~digitalearth.base.spec.FigureSpec` with one panel, `"scene"`, whose view is the scene's
            current :attr:`camera` and whose layers are the ids in draw order. Every builder writes into it, so
            it is the scene's description rather than a report about it: written with `to_dict()`, read back
            with `from_dict()` and drawn again with :meth:`from_figure`, it renders the same picture.

            A scene built from data already in memory can be handed straight to :meth:`from_figure`, but not
            written: `to_dict()` refuses an `object:` source, because a reference into this process's memory
            would be unreadable everywhere else. Give a builder a path to get a figure that can be stored.

        Examples:
            - A built scene describes itself, and the description names what was drawn:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
                >>> layer = scene.figure_spec.layers.get("terrain-1")
                >>> layer.kind, layer.symbology.props["scalars"]
                ('terrain', 'elevation')
                >>> scene.close()

                ```
        """
        panel = with_fields(
            self._figure.panels[0],
            view=self.camera,
            layers=tuple(self._figure.layers.ids),
        )
        return with_fields(self._figure, panels=(panel,))

    @property
    def renderer(self) -> Renderer3D:
        """The renderer that draws this scene's figure, and holds what it drew.

        Returns:
            The :class:`~digitalearth.three_d.render.renderer.Renderer3D`. Its `drawn` mapping is how a layer id
            reaches the mesh and actor behind it.
        """
        return self._renderer

    @property
    def held_objects(self) -> dict[str, Any]:
        """The engine objects a caller handed to :meth:`add_mesh`/:meth:`add_volume`, keyed by layer id.

        Returns:
            The table the renderer looks a `custom:pyvista` layer up in. A figure describes such a layer but
            never carries the object (:mod:`digitalearth.base.custom`), so this is where it lives.
        """
        return self._custom

    @property
    def layers(self) -> list[tuple[Any, Any]]:
        """The drawn `(mesh, actor)` pairs, in draw order — the view this tier has always exposed.

        Returns:
            One pair per layer that was actually drawn, ordered as :attr:`layer_ids` is. A described layer that
            was skipped (an empty raster, a missing custom object) has no pair.

        Note:
            This is a **compatibility view** of what the renderer holds, not the scene's state: the scene is
            described by :attr:`figure_spec`, and layers are addressed by id through :attr:`layer_ids`,
            :meth:`mesh_of`, :meth:`actor_of`, :meth:`remove_layer` and :meth:`set_visible`. It is kept
            because it is what `record`'s callback and a good deal of user code reach for.
        """
        drawn = self._renderer.drawn
        return [
            drawn[layer_id] for layer_id in self._figure.layers.ids if layer_id in drawn
        ]

    @property
    def layer_ids(self) -> list[str]:
        """The ids of the scene's layers, in draw order.

        Returns:
            The ids, bottom first. A builder that was given `name=` used it; the others were numbered by kind.

        Examples:
            - Two layers, each addressable by the name the scene gave it:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> dem = get_source(np.add.outer(np.arange(4.0), np.arange(5.0)))
                >>> _ = scene.terrain(dem)
                >>> _ = scene.point_cloud(np.array([[0.0, 0.0, 9.0]]), name="peak")
                >>> scene.layer_ids
                ['terrain-1', 'peak']
                >>> scene.close()

                ```
        """
        return list(self._figure.layers.ids)

    def mesh_of(self, layer_id: str) -> Any:
        """Return the mesh drawn for a layer.

        Args:
            layer_id: The layer to look up.

        Returns:
            The PyVista mesh, or `None` when the layer was described but not drawn.

        Raises:
            KeyError: if no layer has that id, naming the ids that do.

        Examples:
            - The mesh a builder produced, reached by the layer's id rather than by position:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
                >>> scene.mesh_of("terrain-1").n_points
                20
                >>> scene.close()

                ```
        """
        return self._drawn_pair(layer_id, "mesh")

    def actor_of(self, layer_id: str) -> Any:
        """Return the actor drawn for a layer.

        Args:
            layer_id: The layer to look up.

        Returns:
            The PyVista actor, or `None` when the layer was described but not drawn.

        Raises:
            KeyError: if no layer has that id, naming the ids that do.
        """
        return self._drawn_pair(layer_id, "actor")

    def _drawn_pair(self, layer_id: str, part: str) -> Any:
        """Return one half of what was drawn for a layer.

        Args:
            layer_id: The layer to look up.
            part: `"mesh"` or `"actor"`.

        Returns:
            The mesh or the actor, or `None` when nothing was drawn for the layer.

        Raises:
            KeyError: if no layer has that id.
        """
        self._require_layer(layer_id)
        drawn = self._renderer.drawn.get(layer_id)
        if drawn is None:
            return None
        return drawn[0] if part == "mesh" else drawn[1]

    def _require_layer(self, layer_id: str) -> None:
        """Refuse an id this scene has no layer for, in the scene's own words.

        The one place this tier spells that refusal. It was written out at each of the five call sites, and
        `move_layer` had none — it left the question to `LayerTree.move`, whose message names *the tree*, so
        one mistake got two answers depending on which structure noticed it first (review R2-N6). The static
        and interactive tiers settled the same third of this the same way.

        Six callers: `_drawn_pair` (behind `mesh_of`/`actor_of`), `get_layer`, `replace_layer`, `remove_layer`,
        `set_visible` and `move_layer`. The first five each spelled this raise out and produced exactly this
        message, so routing them through one function changes nothing they answer; `move_layer` is the one
        whose answer changes.

        Args:
            layer_id: The id the caller named.

        Raises:
            KeyError: naming the id and the ids this scene does have.
        """
        if layer_id not in self._figure.layers:
            raise KeyError(
                f"no layer {layer_id!r} in this scene; its layers are {self.layer_ids}"
            )

    def get_layer(self, layer_id: str) -> LayerSpec:
        """Return the description of one layer, by id.

        Args:
            layer_id: The layer to look up.

        Returns:
            Its :class:`~digitalearth.base.spec.LayerSpec` — kind, source, symbology, band and visibility.

        Raises:
            KeyError: if no layer has that id, naming the ids that do.

        Examples:
            - What a builder recorded, read back by id:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
                >>> scene.get_layer("terrain-1").kind
                'terrain'
                >>> scene.close()

                ```
        """
        self._require_layer(layer_id)
        return self._figure.layers.get(layer_id)

    def replace_layer(self, layer: LayerSpec) -> Self:
        """Swap a layer's description for another, keeping its id and its place in draw order.

        This is how a layer is restyled or re-pointed after it has been added: the renderer draws it again
        from the new description, since VTK bakes a colormap into the mesh it built.

        Args:
            layer: The new description. Its id names the layer it replaces.

        Returns:
            This scene (chainable).

        Raises:
            CapabilityError: if the replacement names a kind this tier does not declare — a plugin's kind on
                a machine without the plugin reads as that.
            KeyError: if no layer has that id, naming the ids that do.
            ValueError: if `layer` is not a `LayerSpec` — naming the method and the type it was handed, since
                the commonest form of this is passing the id where the description belongs — or if it draws
                from data and names no `source_id`: the drawers read the source from the figure, and a missing
                one reached `get_source(None)` and answered with a `TypeError` nothing documents.

        Examples:
            - A layer redrawn in another colormap keeps its id:
                ```python
                >>> import numpy as np
                >>> from dataclasses import replace
                >>> from digitalearth.base.spec import Symbology
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
                >>> held = scene.get_layer("terrain-1")
                >>> _ = scene.replace_layer(replace(held, symbology=Symbology(props={"cmap": "magma"})))
                >>> scene.get_layer("terrain-1").symbology.props["cmap"]
                'magma'
                >>> scene.close()

                ```
        """
        # By type before by id: `layer.id` was read straight off the argument, so anything that is not a
        # description died as `AttributeError: 'str' object has no attribute 'id'` — Python's words about this
        # tier's internals, naming neither the method nor what it wanted. `isinstance` rather than a duck-typed
        # `hasattr`, because an object carrying only `.id` and `.kind` got past the id lookup *and* the
        # capability gate and died three checks deep at `layer.source_id`, having already been accepted twice
        # (review R2-M9). The four tiers gave four classes for one bad argument; this is the fourth to settle.
        if not isinstance(layer, LayerSpec):
            raise ValueError(
                f"{type(self).__name__}.replace_layer needs a LayerSpec — the new description, not an id; "
                f"got {type(layer).__name__}"
            )
        self._require_layer(layer.id)
        # The fourth production caller of `Capabilities.require` (D-10), joining the other three tiers. A
        # replacement is the one layer-management call that can name a **new kind**, so it is the one that can
        # ask this tier for something it does not have — and refusing here, off the declaration, refuses
        # before a description is built or the plotter is touched. Without it the refusal came from the drawer
        # table part-way through a reconcile, as a `KeyError` that said nothing about what the tier declares.
        CAPABILITIES.require(layer.kind, caller="Scene3D.replace_layer")
        if layer.source_id is None and kind_info(layer.kind).takes != "none":
            # The drawers hand `_source_object`'s `None` straight to `get_source`, which answers with a
            # `TypeError` nothing documents — and, going through `_change`, used to leave the scene holding
            # a figure it could not draw (review L9). A layer that draws from data says where it is.
            raise ValueError(
                f"layer {layer.id!r} is a {layer.kind!r} layer, which draws from data, so its replacement "
                f"needs a source_id; got None"
            )
        self._change(self._figure_with(layers=self._figure.layers.replace(layer)))
        return self

    def render(self) -> Any:
        """Build and return the renderer's own object — this tier's plotter.

        Every tier answers to `render()` with the thing its engine draws on, so a caller who wants to reach
        past the facade has one name to learn. Here that is the `pyvista.Plotter`, built on first use (#290).

        Returns:
            The scene's plotter, with every layer drawn on it.

        Examples:
            - The plotter is what a 3-D scene renders to:
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> scene.render() is scene.plotter
                True
                >>> scene.close()

                ```
        """
        self._apply_camera()
        return self.plotter

    def remove_layer(self, layer_id: str) -> Self:
        """Take a layer off the scene, by id.

        Args:
            layer_id: The layer to remove.

        Returns:
            This scene (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do.

        Examples:
            - A layer added and then removed leaves nothing behind:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
                >>> scene.remove_layer("terrain-1").layer_ids
                []
                >>> len(scene.layers)
                0
                >>> scene.close()

                ```
        """
        self._require_layer(layer_id)
        dropped = self._figure.layers.get(layer_id).source_id
        sources = {
            key: ref for key, ref in self._figure.sources.items() if key != dropped
        }
        self._change(
            self._figure_with(
                layers=self._figure.layers.remove(layer_id), sources=sources
            )
        )
        self._custom.pop(layer_id, None)
        # The reference goes out of *this* scene's figure and the object stays registered — the policy the
        # other three tiers settled in round 1 and state at their own `remove_layer`: a `FigureSpec` captured
        # before the removal still names the source, so forgetting here made every such figure undrawable
        # (`KeyError: no object is registered as ...`). This tier forgot and cited the web tier for it, which
        # says the opposite in so many words (review R2-M12). The leak that forgetting was added for is
        # answered by :meth:`close`, which calls `forget_namespace` on this scene's own namespace — the caller
        # saying they are finished with every figure it produced.
        return self

    def set_visible(self, layer_id: str, visible: bool = True) -> Self:
        """Show or hide a layer, by id.

        The layer stays in the scene and in its description — which is what lets a viewer switch it back on,
        and what tells a saved figure that the layer is there but hidden.

        Args:
            layer_id: The layer to toggle.
            visible: Whether it is drawn. Read for its truth, so `0` hides the layer and `1` shows it, and
                the description holds a plain `True` or `False` whatever was passed.

        Returns:
            This scene (chainable).

        Raises:
            KeyError: if no layer has that id, naming the ids that do.

        Examples:
            - A hidden layer is still described, and comes back on:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
                >>> hidden = scene.set_visible("terrain-1", False)
                >>> hidden.figure_spec.layers.is_visible("terrain-1")
                False
                >>> scene.set_visible("terrain-1").figure_spec.layers.is_visible("terrain-1")
                True
                >>> scene.close()

                ```
            - A flag that is not a boolean is read for its truth, and described as one:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
                >>> scene.set_visible("terrain-1", 0).get_layer("terrain-1").visible
                False
                >>> scene.set_visible("terrain-1", "yes").get_layer("terrain-1").visible
                True
                >>> scene.close()

                ```
            - An id no layer has is refused, and the refusal lists the ids the scene does have:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))))
                >>> scene.set_visible("relief", False)
                Traceback (most recent call last):
                    ...
                KeyError: "no layer 'relief' in this scene; its layers are ['terrain-1']"
                >>> scene.close()

                ```

        See Also:
            remove_layer: takes the layer out of the scene, where this only stops drawing it.
        """
        self._require_layer(layer_id)
        # The description holds a boolean and nothing else, so the flag is read for its truth here: `0` hides
        # the layer and `1` shows it, as `False` and `True` do.
        shown = bool(visible)
        self._change(
            self._figure_with(layers=self._figure.layers.set_visible(layer_id, shown))
        )
        return self

    def move_layer(self, layer_id: str, index: int) -> Self:
        """Move a layer in draw order, by id.

        Args:
            layer_id: The layer to move.
            index: Its position afterwards, counted as a list index is — `0` is the bottom, `-1` the top.

        Returns:
            This scene (chainable).

        Raises:
            KeyError: if no layer has that id.
            IndexError: if the position is outside the scene, or outside the layer's band (#292).

        Note:
            VTK composites its actors by depth, so this changes the description rather than the picture. It is
            recorded because the figure is drawn by the other tiers too, where order decides what is on top.

        Examples:
            - Two layers, reordered by id:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> dem = get_source(np.add.outer(np.arange(4.0), np.arange(5.0)))
                >>> _ = scene.terrain(dem, name="under")
                >>> _ = scene.terrain(dem, name="over")
                >>> scene.move_layer("over", 0).layer_ids
                ['over', 'under']
                >>> scene.close()

                ```
        """
        # Asked here rather than left to `LayerTree.move`, so an unknown id is refused in the same words as
        # every other layer-management call on this tier: the tree names itself, the facade names the scene.
        self._require_layer(layer_id)
        self._change(
            self._figure_with(layers=self._figure.layers.move(layer_id, index))
        )
        return self

    def draw_figure(self, figure: FigureSpec) -> Self:
        """Draw a figure into this scene, bringing it from whatever it showed before.

        Args:
            figure: The figure to draw. Its one panel's camera becomes the scene's. A layer drawn from a file
                is read from that file again. A dataset given as an object in memory, and every array a builder
                was given as a keyword, is kept by the scene that drew the layer until that scene is closed, so
                a figure with such a layer can be drawn only while that scene is open.

        Returns:
            This scene (chainable).

        Raises:
            KeyError: when a layer names a kind this tier does not draw, or when the scene that holds a
                layer's data or arrays has been closed.
            OffLimbError: when a layer cannot be drawn and the scene is `strict`.

        Examples:
            - A scene that shows something else is brought to the figure, while the scene that holds the
              figure's data is open:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> first, second = Scene3D(off_screen=True), Scene3D(off_screen=True)
                >>> _ = first.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))), name="relief")
                >>> _ = second.terrain(get_source(np.zeros((4, 5))), name="flat")
                >>> second.draw_figure(first.figure_spec).layer_ids
                ['relief']
                >>> first.close()
                >>> second.close()

                ```
            - Once that scene is closed its data is gone, and the scene keeps the layers it had:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> first, second = Scene3D(off_screen=True), Scene3D(off_screen=True)
                >>> _ = first.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))), name="relief")
                >>> _ = second.terrain(get_source(np.zeros((4, 5))), name="flat")
                >>> described = first.figure_spec
                >>> first.close()
                >>> second.draw_figure(described)
                Traceback (most recent call last):
                    ...
                KeyError: "no object is registered as '...:relief'. ..."
                >>> second.layer_ids
                ['flat']
                >>> second.close()

                ```

        See Also:
            from_figure: builds the scene too, with the figure's CRS.
            close: lets go of the data and the arrays the scene holds.
        """
        view = figure.panels[0].view
        if isinstance(view, Camera):
            self.camera = view
        self._change(figure)
        # The panel's own `title` is part of the figure (#203), and nothing in the layer diff re-reads it, so
        # a heading drawn only at `set_title()` would be lost on exactly the round trip the seam exists for.
        from digitalearth.three_d.decoration.decoration import redraw_decoration

        redraw_decoration(self)
        return self

    @classmethod
    def from_figure(cls, figure: FigureSpec, **scene_kwargs: Any) -> Self:
        """Build a scene and draw a figure into it.

        This is the round trip the seam exists for: a scene describes itself with :attr:`figure_spec`, the
        description survives `to_dict()`/`from_dict()`, and this draws it again.

        **A figure holds no data, only where to find it.** A layer drawn from a file is read from that file
        again, so its figure can be drawn for as long as the file is there. A dataset given as an object in
        memory, and every array a builder was given as a keyword (the line and the heights of
        :meth:`~digitalearth.three_d.Scene3D.curtain`, the `values` of
        :meth:`~digitalearth.three_d.Scene3D.point_cloud`), is kept by the scene that drew the layer until
        :meth:`close`. A figure with such a layer can be drawn only while that scene is open. The scene built
        here keeps what it drew after that scene closes, and its layers can still be hidden, shown, moved and
        removed, but :meth:`replace_layer` cannot draw such a layer in another style.

        Args:
            figure: The figure to draw.
            **scene_kwargs: Passed to the constructor — `off_screen`, `window_size`, `strict`, …. The display
                CRS comes from the figure's camera unless `crs=` is given here.

        Returns:
            The scene, with every layer drawn.

        Raises:
            KeyError: when a layer names a kind this tier does not draw, or when the scene that holds a
                layer's data or arrays has been closed.
            OffLimbError: when a layer cannot be drawn and `strict=True` was passed.

        Examples:
            - A figure written by one scene is drawn by another. The relief is a file, so the first scene can be
              closed before the second is built:
                ```python
                >>> from digitalearth.base.spec import FigureSpec
                >>> from digitalearth.three_d import Scene3D
                >>> first = Scene3D(off_screen=True)
                >>> _ = first.terrain("examples/data/acc4000.tif")
                >>> stored = first.figure_spec.to_dict()
                >>> first.close()
                >>> second = Scene3D.from_figure(FigureSpec.from_dict(stored), off_screen=True)
                >>> second.layer_ids
                ['terrain-1']
                >>> second.close()

                ```
            - A relief held in memory is drawn again while the first scene is open, and not after it is closed:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> first = Scene3D(off_screen=True)
                >>> _ = first.terrain(get_source(np.add.outer(np.arange(4.0), np.arange(5.0))), name="relief")
                >>> described = first.figure_spec
                >>> second = Scene3D.from_figure(described, off_screen=True)
                >>> second.layer_ids
                ['relief']
                >>> first.close()
                >>> Scene3D.from_figure(described, off_screen=True)
                Traceback (most recent call last):
                    ...
                KeyError: "no object is registered as '...:relief'. ..."
                >>> second.close()

                ```

        See Also:
            draw_figure: draws a figure into a scene that is there already, on the same condition.
            close: lets go of the data and the arrays the scene holds.
        """
        view = figure.panels[0].view
        crs = getattr(view, "crs", None)
        scene = cls(**{"crs": crs, **scene_kwargs})
        scene.draw_figure(figure)
        return scene

    def _figure_with(self, *, layers: Any = None, sources: Any = None) -> FigureSpec:
        """Return the scene's figure with other layers or sources, and its panel kept in step.

        The panel lists the layers it shows, so it has to change in the same construction: a figure built with
        new layers and an old panel names a layer that is not there, and `FigureSpec` refuses it — correctly.

        Args:
            layers: The new `LayerTree`, or `None` to keep the current one.
            sources: The new sources, or `None` to keep the current ones.

        Returns:
            The new figure.
        """
        tree = self._figure.layers if layers is None else layers
        panel = with_fields(self._figure.panels[0], layers=tuple(tree.ids))
        return with_fields(
            self._figure,
            panels=(panel,),
            layers=tree,
            sources=self._figure.sources if sources is None else sources,
        )

    def _change(self, figure: FigureSpec) -> None:
        """Move the scene to another figure, applying the difference to the plotter.

        Args:
            figure: The figure the scene should show.

        The scene moves only if the plotter does. A figure that cannot be drawn -- a kind this tier has no
        drawer for, a layer whose data will not load -- used to be installed first and left in place when
        `apply` raised, so `layer_ids`, `figure_spec` and `to_dict` all advertised a layer that was never
        drawn and could not be (review H7). `_add_described_layer` already committed only on success; this
        is the path every other change goes through, and it agrees with it now.

        The plotter is rolled back with it. `apply` draws layer by layer and is not atomic, so a change whose
        second layer is refused has already drawn its first — and rolling back only the description left that
        actor on the plotter under an id no layer owned, which `remove_layer` could then never reach
        (review H2). The rollback is the same operation in reverse: bring the plotter from where it got to
        back to the figure the scene still shows.

        Raises:
            KeyError: when a layer names a kind this tier does not draw.
            OffLimbError: when a layer cannot be drawn and the scene is `strict`.
        """
        before = self._figure
        candidate = _with_panel_layers(figure)
        try:
            self._renderer.apply(before, candidate)
        except BaseException:
            # `BaseException` for the same reason the three renderers' `apply` catches it (review N2): the
            # scene must not keep a figure the plotter never reached, and a `KeyboardInterrupt` mid-reconcile
            # leaves exactly that. The inner `suppress` stays at `Exception` deliberately — a Ctrl-C *during*
            # the rollback is the caller asking to stop, so it propagates instead of being swallowed.
            # Best effort, and second: the caller's failure is the one worth raising. A rollback that fails
            # leaves the scene as the original exception found it, which is what it would have been anyway.
            with suppress(Exception):
                self._renderer.apply(candidate, before)
            raise
        self._figure = candidate

    def _resolve_big_data_threshold(
        self, big_data_threshold: int | None = None, *, caller: str
    ) -> int:
        """Resolve a builder's cell budget: the per-call value, else the scene's attribute (#207, C8).

        The tier's half of the one cutoff every backend spells `big_data_threshold` — an attribute on the scene
        and an override on the builder. The per-call value goes through
        :func:`~digitalearth.base.bigdata.validate_big_data_threshold`, the guard the interactive and web tiers
        apply, so a negative or fractional cutoff is refused the same way on all three rather than raising on
        two and reducing everything on this one.

        There is **no second spelling** here, unlike the interactive tier's former `rasterize_threshold`:
        nothing on this tier ever spelled the cutoff another way, and shipping one in order to retire it would
        be deprecating something nobody has written. The web tier has no alias either, for the same reason.

        Args:
            big_data_threshold: The per-call override, or `None` to use the scene's attribute.
            caller: The builder the keyword was written on, named in the error so the message points at the
                call rather than at this helper.

        Returns:
            The cell count above which the calling builder takes its reduction route.

        Raises:
            ValueError: when the per-call cutoff is negative, or is not a whole number of cells.
        """
        if big_data_threshold is None:
            return int(self.big_data_threshold)
        return validate_big_data_threshold(big_data_threshold, caller=caller)

    def _add_described_layer(
        self,
        *,
        kind: str,
        data: Any = None,
        name: Any = None,
        band: Any = None,
        selection: Any = None,
        label: Any = None,
        visible: bool = True,
        encodings: Mapping[str, Encoding] | None = None,
        **props: Any,
    ) -> Any:
        """Describe a layer, add it to the scene's figure, and draw it.

        Every builder ends here. It is where a layer gets its id, its source and the keywords the renderer
        redraws it with — the description that used to be lost the moment PyVista had the mesh.

        A layer that is not added leaves nothing behind. Whether the drawer declines it, the description is
        refused or the draw raises, the source and the arrays this call registered are forgotten before the
        call returns or the error leaves. What it did not register is left alone: a path registers nothing, a
        `DataRef` is the caller's to forget, and the data of a removed layer of the same id is still named by
        the figures captured before it was removed.

        Args:
            kind: The registered layer kind (#288) — `"terrain"`, `"point_cloud"`, `"extrusion"`, ….
            data: What the layer draws: a path or URL, a `DataRef`, or an object already in memory. `None` for
                a layer drawn from no data at all, such as the globe's coastlines. A path is stored as a
                reference to that path, so the figure can be written to disk and drawn again elsewhere; an
                object is stored as a reference that resolves in this process only.
            name: The caller's name for the layer; `None` numbers it by kind.
            band: Where it is drawn relative to the data (#292); `None` takes the kind's own band.
            selection: Which slice of the source it draws.
            label: What a layer switcher would call it.
            visible: Whether the layer is drawn when it is added. `False` adds it hidden — described and
                addressable by id, so `set_visible(id, True)` later reveals it without a rebuild — which is
                what the Core `visible=` keyword means on every tier.
            encodings: The visual channels this layer's data drives, by channel name — today the `color`
                encoding a builder publishes when its colour comes from a band, a variable or a column
                (order 24). `None` for a layer whose look is engine keywords alone, which is what publishing
                nothing means: a key over it is refused rather than drawn over nothing.
            **props: The engine keywords, stored on the layer's symbology. An array among them is stored as a
                reference rather than copied (:mod:`digitalearth.three_d.core.layer`).

        Returns:
            The actor PyVista produced, or `None` when the layer had nothing to draw. A skipped layer is not
            added to the figure, so the description lists what is actually there, and the data this call
            registered for it is forgotten — as it is when the draw raises.

        Raises:
            OffLimbError: when the layer has nothing to draw and the scene is `strict`.
            TypeError: when `name` is neither a string nor `None`.
            ValueError: when the description is refused, such as a `band` no layer can be drawn in.
            KeyError: when the tier has no drawer for `kind`.

        Examples:
            - A layer is described under its id, with its source and its keywords, and drawn:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> relief = get_source(np.add.outer(np.arange(4.0), np.arange(5.0)))
                >>> _ = scene._add_described_layer(kind="terrain", data=relief, name="relief", cmap="terrain")
                >>> layer = scene.get_layer("relief")
                >>> layer.kind, layer.source_id, dict(layer.symbology.props)
                ('terrain', 'relief', {'cmap': 'terrain'})
                >>> scene.figure_spec.sources["relief"].open() is relief
                True
                >>> scene.close()

                ```
            - An array among the keywords is stored as a reference, held in the scene's own namespace:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> from digitalearth.three_d.core.layer import resolved
                >>> scene = Scene3D(off_screen=True)
                >>> points, values = np.zeros((3, 3)), np.array([1.0, 2.0, 3.0])
                >>> _ = scene._add_described_layer(kind="point_cloud", data=points, name="cloud", values=values)
                >>> stored = scene.get_layer("cloud").symbology.props["values"]
                >>> stored["$ref"].startswith(f"object:{scene._objects_ns}:cloud:values:")
                True
                >>> resolved(stored).tolist()
                [1.0, 2.0, 3.0]
                >>> scene.close()

                ```
            - A layer with nothing to draw is not added, and the source it registered is forgotten:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.registry import resolve_uri
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> empty = get_source(np.full((4, 4), np.nan))
                >>> scene._add_described_layer(kind="terrain", data=empty, name="gone") is None
                True
                >>> scene.layer_ids
                []
                >>> resolve_uri(f"object:{scene._objects_ns}:gone")
                Traceback (most recent call last):
                    ...
                KeyError: ...
                >>> scene.close()

                ```

        See Also:
            remove_layer: takes a layer out of the figure and keeps its data registered until `close()`.
        """
        layer_id = next_layer_id(self._figure.layers, kind, name)
        own = f"{self._objects_ns}:{layer_id}"
        sources = dict(self._figure.sources)
        # What this call puts in the object registry, so that a layer which is not added takes it back out.
        # Only that: a path registers nothing, a `DataRef` is the caller's to forget, and a key an earlier
        # layer of this id left behind is still named by the figures captured before it was removed.
        registered: list[str] = []
        actor = None
        try:
            source_id = None
            if data is not None:
                source_id = layer_id
                # Keyed by this scene's namespace and the layer's own id, not by its kind: the object
                # registry is process-global, so `name=kind` made every terrain in every scene share one
                # entry, last write winning — two terrains in one scene described the same data, and a
                # second scene re-pointed the first scene's already-captured figure (review H1).
                source = DataRef.of(data, name=own)
                if source is not data and source.uri == f"{OBJECT_SCHEME}:{own}":
                    registered.append(source.uri)
                sources[source_id] = source
            # An array among the keywords is registered under this scene's namespace, as the source above
            # is, so `close()` releases it: under a key of no namespace it outlived the scene.
            stored = stored_props(own, **props)
            registered += [
                value[REFERENCE_KEY]
                for key, value in stored.items()
                if value is not props[key]
            ]
            spec = LayerSpec(
                layer_id,
                kind,
                source_id=source_id,
                band=band,
                label=label,
                selection=selection if selection is not None else Selection(),
                symbology=Symbology(encodings=dict(encodings or {}), props=stored),
            )
            layers = self._figure.layers.add(spec)
            if not visible:
                # Added hidden: the layer is described and keeps its id, and `draw_layer` reads the tree's
                # visibility and draws the actor hidden — so `set_visible(id, True)` later reveals it with
                # no rebuild.
                layers = layers.set_visible(layer_id, False)
            candidate = self._figure_with(layers=layers, sources=sources)
            actor = self._renderer.draw_layer(candidate, layer_id)
        finally:
            if actor is None:
                # Declined, or stopped by an error on the way: the layer is in no figure, so nothing can
                # reach its data again, and it would stay registered until `close()`.
                for uri in registered:
                    forget_object(uri)
        if actor is None:
            # A skipped layer is not kept: `layer_ids` lists what the scene actually draws, and a figure that
            # named a layer nothing was drawn for would draw nothing on the way back either.
            return None
        self._figure = candidate
        return actor

    @property
    def camera(self) -> Camera:
        """Where the scene is looked at from, as a :class:`~digitalearth.base.spec.Camera`.

        Reading it once the scene has rendered gives the live view — pan, zoom and orbit included — so a camera
        found interactively can be written down, stored with `to_dict()` and set again later. Before the
        plotter exists it is the camera that was set, or the scene's default isometric view.

        Reading it does not set it: while nobody has set a camera, the first picture still frames the whole scene.

        Returns:
            The camera, carrying the scene's vertical exaggeration and display CRS.

        Examples:
            - A camera set on a scene is the camera it reports:
                ```python
                >>> from digitalearth.base.spec import Camera
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> scene.camera = Camera.look_at((0.0, 0.0, 0.0), azimuth=225.0, elevation=30.0, distance=10.0)
                >>> [round(value, 3) for value in scene.camera.position]
                [-6.124, -6.124, 5.0]
                >>> scene.close()

                ```
        """
        if self._plotter is None:
            return with_fields(
                self._camera,
                vertical_exaggeration=self.vertical_exaggeration,
                crs=self.display_crs,
            )
        return self._live_camera()

    @camera.setter
    def camera(self, camera: Camera) -> None:
        """Look at the scene from `camera`.

        The camera is applied to the plotter immediately when there is one, and again just before each render:
        PyVista resets its camera to fit the first mesh added, which would otherwise undo a view set before the
        layers were.

        Args:
            camera: Where to look from.

        Raises:
            ValueError: if `camera` is not a `Camera` — a tuple of three points is PyVista's `camera_position`,
                which this deliberately does not accept, since it says nothing about projection or exaggeration.
        """
        if not isinstance(camera, Camera):
            raise ValueError(
                f"Scene3D.camera must be a Camera; got {type(camera).__name__}. Build one with "
                "Camera(position=...) or Camera.look_at(focal_point, azimuth=..., elevation=..., distance=...)"
            )
        self._camera = camera
        self._camera_set = True
        # Only a camera that names one. `Camera.look_at(...)` says where to stand; it does not say the
        # relief is flat, and reading its default as an instruction reset a scene built with
        # `terrain(z_exaggeration=3.0)` to true scale without a word (review H6).
        if camera.vertical_exaggeration is not None:
            self.vertical_exaggeration = camera.vertical_exaggeration
        if self._plotter is not None:
            self._apply_camera()

    def _apply_camera(self) -> None:
        """Put the stored camera on the plotter, if one was ever set."""
        if not self._camera_set or self._plotter is None:
            return
        # Reached for, not asked about. PyVista's `camera` property *resets the camera* when nothing has
        # set one, so `hasattr(plotter, "camera")` is a question that changes the answer: asked from the
        # lazy plotter getter, before the first mesh is added, it framed a renderer holding no actors and
        # every layer drawn afterwards rendered off-camera — a blank image, which is how the 3-D notebooks
        # found it. Here the reset is harmless, because a camera was set and is about to be written. A
        # stand-in plotter that implements only half the view API still has no `camera`, and is left alone.
        live = getattr(self._plotter, "camera", None)
        if live is None:
            return
        live.position = tuple(self._camera.position)
        live.focal_point = tuple(self._camera.focal_point)
        live.up = tuple(self._camera.view_up)
        live.view_angle = float(self._camera.view_angle)
        live.parallel_projection = bool(self._camera.parallel)
        if self._camera.parallel and self._camera.parallel_scale is not None:
            live.parallel_scale = float(self._camera.parallel_scale)

    def _live_camera(self) -> Camera:
        """Read the plotter's current viewpoint as a :class:`~digitalearth.base.spec.Camera`.

        The read half of the round-trip, split out of :attr:`camera` because :meth:`view` needs it too: a named
        view is applied by PyVista and then has to be *captured*, or :meth:`_apply_camera` would write the
        scene's own camera back over it before the next frame.

        Returns:
            The live view, carrying the scene's vertical exaggeration and display CRS.
        """
        live = camera_of(self.plotter)
        parallel = bool(live.parallel_projection)
        return Camera(
            position=_vector3(live.position),
            focal_point=_vector3(live.focal_point),
            view_up=_vector3(live.up),
            view_angle=float(live.view_angle),
            parallel=parallel,
            parallel_scale=float(live.parallel_scale) if parallel else None,
            vertical_exaggeration=self.vertical_exaggeration,
            crs=self.display_crs,
        )

    def _frame(self, bounds: tuple[float, ...] | None) -> None:
        """Move the camera until a part of the scene fills the picture, and keep it there.

        Args:
            bounds: The part, as `(xmin, xmax, ymin, ymax, zmin, zmax)`, or `None` for the whole scene.
        """
        # PyVista aims a camera that nobody has set when it is read, which would undo the framing below.
        camera_of(self.plotter)
        self.plotter.camera_set = True
        self.plotter.reset_camera(bounds=bounds)
        self.camera = self._live_camera()

    def view(self, name: str) -> Self:
        """Look at the scene from a named view — ``"top"``, ``"front"``, ``"isometric"``, ….

        The one-word half of the camera API. :attr:`camera` says exactly where to stand; this says it the way a
        figure caption does, over PyVista's own ``view_*`` methods, which frame the scene's current bounds from
        a direction. The names are a table a caller can add to
        (:func:`~digitalearth.three_d.view.views.register_view`), not a fixed list of methods.

        The view is **captured**, not only applied: PyVista aims its camera, the scene reads the result back as
        a `Camera` and stores it. That is what makes the viewpoint survive the next render — which writes the
        stored camera onto the plotter — and what puts it on the figure's panel, in `to_dict()`, and anywhere
        else the view is read.

        Args:
            name: The view's name, as :func:`~digitalearth.three_d.view.views.view_names` lists it.

        Returns:
            The scene, so a view chains with the builders.

        Raises:
            KeyError: for a name nothing registered; the message lists the names that do exist.

        Examples:
            - Look at a DEM from straight above, and read the viewpoint back:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> dem = np.add.outer(np.linspace(0, 1, 8), np.linspace(0, 1, 8))
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(dem))
                >>> camera = scene.view("top").camera
                >>> camera.position[2] > camera.focal_point[2]
                True
                >>> scene.close()

                ```
            - The presets are absolute viewpoints, not turns, so the last one wins:
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> position = scene.view("top").view("front").camera.position
                >>> position[1] < 0.0, round(position[2], 6)
                (True, 0.0)
                >>> scene.close()

                ```

        See Also:
            digitalearth.three_d.view.views: the table, and how to put a view of your own in it.
        """
        named_view(name).apply(self.plotter)
        self.camera = self._live_camera()
        return self

    def view_angles(
        self, azimuth: float, elevation: float, *, distance: float | None = None
    ) -> Self:
        """Frame the scene from a compass ``azimuth`` and ``elevation`` angle — the terms a GIS user thinks in.

        The pair half of the camera API, beside :meth:`view`'s named presets and :attr:`camera`'s exact
        placement. The camera looks at the centre of the scene's current bounds from the given direction, the
        same vocabulary `hillshade` and `orbit` use. This is the convenience over
        :meth:`~digitalearth.base.spec.Camera.look_at`: it reads the focal point and a sensible viewing
        distance off the scene instead of making the caller supply them.

        Args:
            azimuth: Compass bearing in degrees from the focal point to the camera — clockwise from north
                (north along `+y`, east along `+x`). `225` stands to the south-west.
            elevation: Angle in degrees above the horizontal; `90` looks straight down, `0` is edge-on.
            distance: How far back to stand, in scene units. `None` (the default) derives it from the
                scene's bounding-box diagonal so the whole scene is framed.

        Returns:
            The scene, so the view chains with the builders.

        Examples:
            - Look from the south-west at 30 degrees and read the viewpoint back:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> dem = np.add.outer(np.linspace(0, 1, 8), np.linspace(0, 1, 8))
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(dem))
                >>> cam = scene.view_angles(azimuth=225.0, elevation=30.0).camera
                >>> fp, pos = cam.focal_point, cam.position
                >>> pos[0] < fp[0], pos[1] < fp[1], pos[2] > fp[2]
                (True, True, True)
                >>> scene.close()

                ```
        """
        lo = self.plotter.bounds
        centre = ((lo[0] + lo[1]) / 2.0, (lo[2] + lo[3]) / 2.0, (lo[4] + lo[5]) / 2.0)
        if distance is None:
            span = (
                (lo[1] - lo[0]) ** 2 + (lo[3] - lo[2]) ** 2 + (lo[5] - lo[4]) ** 2
            ) ** 0.5
            distance = 1.5 * span if span > 0.0 else 1.0
        # Camera.look_at rejects a view_up parallel to the sightline, which the default vertical (0, 0, 1) only
        # truly becomes at the exact pole. Switch to a horizontal up perpendicular to the azimuth a little early
        # (within ~0.6 deg of the pole) as a safety margin, so the documented straight-down (elevation=90) /
        # straight-up (-90) frame works; that horizontal up is perpendicular to the sightline for any azimuth.
        # Everywhere else the vertical up reads naturally (terrain "up" is up on screen).
        az_rad = np.radians(float(azimuth))
        if abs(float(np.cos(np.radians(float(elevation))))) < 0.01:
            view_up = (float(np.cos(az_rad)), float(-np.sin(az_rad)), 0.0)
        else:
            view_up = (0.0, 0.0, 1.0)
        self.camera = Camera.look_at(
            centre,
            azimuth=azimuth,
            elevation=elevation,
            distance=distance,
            view_up=view_up,
            vertical_exaggeration=self.vertical_exaggeration,
        )
        return self

    def reset_camera(self, layer_id: str | None = None) -> Self:
        """Re-fit the view to the whole scene, or to a single layer.

        PyVista frames the scene on the first mesh added; once more layers are drawn — or a camera was set and
        the scene changed — the framing can be stale. This refits it and captures the result, so the new view
        survives the next render and reads back through :attr:`camera`. Pass a `layer_id` to frame on that
        one layer's bounds rather than the union of every actor.

        Args:
            layer_id: The layer to frame on, or `None` to frame the whole scene.

        Returns:
            The scene, so it chains with the builders.

        Raises:
            KeyError: if `layer_id` names no layer (the message lists the ids that exist).
            ValueError: if `layer_id` names a layer that was described but not drawn, so it has no bounds.

        Examples:
            - Frame the whole scene, then frame on one layer:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> dem = np.add.outer(np.linspace(0, 1, 8), np.linspace(0, 1, 8))
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(dem), name="dem")
                >>> scene.reset_camera() is scene
                True
                >>> scene.reset_camera("dem") is scene
                True
                >>> scene.close()

                ```
        """
        bounds = None
        if layer_id is not None:
            actor = self.actor_of(layer_id)
            if actor is None:
                raise ValueError(
                    f"layer {layer_id!r} was described but not drawn, so it has no bounds to frame on"
                )
            bounds = tuple(actor.bounds)
        self._frame(bounds)
        return self

    def domain(self, region: Any, *, crs: Any = 4326) -> Self:
        """Frame the camera on a named region or a bounding box (#294 follow-up).

        The 3-D counterpart of the static tier's ``domain=``. A scene is framed by its camera rather than by an
        extent, which is why this tier once declared ``domain`` absent — but *setting the camera to frame a
        given extent* is a thing a camera can do, and is what a caller reaching for ``domain`` wants: the same
        named regions every tier resolves (:func:`~digitalearth.base.domains.resolve_domain` — ``"europe"``,
        ``"germany"``, ``"uk"``, …) or an explicit ``(west, south, east, north)`` box, mapped into the scene's
        display CRS through pyramids and used to re-fit the view. The vertical range of whatever is already
        drawn is kept, so the relief is not flattened out of frame.

        Args:
            region: A registered region name or alias, an explicit ``(west, south, east, north)`` box, or a
                sequence of either resolved to the enclosing box — exactly what
                :func:`~digitalearth.base.domains.resolve_domain` accepts.
            crs: What the box is measured in. EPSG:4326 by default (the CRS the named regions are listed in);
                an explicit box in another CRS is reprojected into the scene's display CRS through pyramids.

        Returns:
            This scene, so it chains with the builders.

        Raises:
            KeyError: when ``region`` is a name no region is registered under (the message lists where to look).
            ValueError: when ``region`` is a numeric box that is not four numbers.

        Examples:
            - Draw a field, then frame the view on Europe:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> lon = np.linspace(-30.0, 50.0, 12)
                >>> lat = np.linspace(30.0, 75.0, 10)
                >>> z = np.add.outer(np.cos(np.radians(lat)), np.zeros_like(lon))
                >>> scene = Scene3D(off_screen=True, crs=4326)
                >>> _ = scene.terrain(get_source(z, x=lon, y=lat))
                >>> scene.domain("europe") is scene
                True
                >>> scene.close()

                ```
        """
        from digitalearth.base.domains import resolve_domain

        box = resolve_domain(region)
        if box is None:
            raise ValueError(
                "domain() needs a region name or a (west, south, east, north) box; got None"
            )
        west, south, east, north = box
        placed = self._domain_bounds(west, south, east, north, crs)
        existing = self._plotter.bounds if self._plotter is not None else None
        zmin, zmax = (
            (float(existing[4]), float(existing[5])) if existing else (0.0, 0.0)
        )
        self._frame((placed[0], placed[2], placed[1], placed[3], zmin, zmax))
        return self

    def _domain_bounds(
        self, west: float, south: float, east: float, north: float, crs: Any
    ) -> tuple[float, float, float, float]:
        """Return the box ``(xmin, ymin, xmax, ymax)`` the domain is in the scene's display CRS.

        Args:
            west: The box's western edge, in ``crs``.
            south: The box's southern edge, in ``crs``.
            east: The box's eastern edge, in ``crs``.
            north: The box's northern edge, in ``crs``.
            crs: What the four edges are measured in.

        Returns:
            The box in the scene's display CRS — unchanged when the scene has no display CRS yet or already
            draws in ``crs``; otherwise the axis-aligned envelope of the four reprojected corners, since a
            projected CRS does not map a box's edges to a box. The corner envelope is exact for the
            axis-aligned 4326↔3857 case; for a curved projection (conic/UTM/polar) over a wide extent the true
            edges bow outside the corner hull, so the frame may sit slightly inside the intended region.
        """
        display = getattr(self, "display_crs", None)
        from digitalearth.base.spec.bounds import same_crs

        if display is None or crs is None or same_crs(crs, display):
            return float(west), float(south), float(east), float(north)
        from pyramids.base.crs import reproject_coordinates

        xs, ys = reproject_coordinates(
            [west, east, west, east],
            [south, south, north, north],
            from_crs=crs,
            to_crs=display,
        )
        return float(min(xs)), float(min(ys)), float(max(xs)), float(max(ys))

    def set_bounds(self, bounds: Any = None, *, padding: float = 0.0) -> Self:
        """Frame the camera on a box, or fit it to the data — the Core contract's framing method.

        The tier already frames through :meth:`domain` (a named region or a box in a given CRS); this adopts the
        Core name every tier shares, so one framing call means the same thing everywhere. The vertical range of
        whatever is drawn is kept, so the relief is not flattened out of frame — the same way :meth:`domain`
        frames.

        Args:
            bounds: A :class:`~digitalearth.base.spec.bounds.Bounds` in any CRS — reprojected into the scene's
                display CRS — or a bare `(west, south, east, north)` sequence taken to be in the display CRS
                already (bbox order, as the interactive and web tiers' `set_bounds` take it). `None` (the
                default) fits the camera to the data.
            padding: Breathing room around a named box, as a fraction of its own span — `0.05` leaves a 5%
                margin on every side. Units are this tier's: a scene is framed in data coordinates, so a
                proportion of the span is the padding that means something. A negative fraction shrinks the
                box, down to `-0.5`, where its sides meet at the centre. Applies when `bounds` is a box;
                the `None` fit-to-data path uses PyVista's own framing.

        Returns:
            This scene, so it chains with the builders.

        Raises:
            ValueError: when `bounds` is a sequence that does not hold exactly four numbers, or when
                `padding` around a box is no number, is `nan` or infinite, or is below `-0.5`, which would
                turn the box inside out. The padding is judged first, before the box is read, and its
                message opens with `set_bounds(padding=...)`, the value as it was passed.

        Examples:
            - Draw a field, then frame the view on a box:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(6.0), np.arange(6.0))))
                >>> scene.set_bounds([0.0, 0.0, 5.0, 5.0]) is scene
                True
                >>> scene.close()

                ```
            - Look straight down, then frame a box, and the camera aims at the middle of it:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(6.0), np.arange(6.0))))
                >>> framed = scene.view("top").set_bounds([0.0, 0.0, 4.0, 2.0])
                >>> framed.camera.focal_point[:2]
                (2.0, 1.0)
                >>> scene.close()

                ```
            - A padding moves every side out by that share of the box's span, so the camera stands further back:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(6.0), np.arange(6.0))))
                >>> tight = scene.view("top").set_bounds([0.0, 0.0, 4.0, 2.0]).camera.position[2]
                >>> padded = scene.set_bounds([0.0, 0.0, 4.0, 2.0], padding=0.5).camera.position[2]
                >>> padded > tight
                True
                >>> scene.close()

                ```
            - A `Bounds` says which CRS its edges are in, and is reprojected into the scene's:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.base.spec.bounds import Bounds
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True, crs=3857)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(6.0), np.arange(6.0))))
                >>> box = Bounds.from_bbox([4.0, 51.0, 6.0, 53.0], 4326)
                >>> [round(edge / 1000) for edge in scene.view("top").set_bounds(box).camera.focal_point[:2]]
                [557, 6802]
                >>> scene.close()

                ```
            - A padding that takes away more than the box has is refused before the camera moves:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.sources import get_source
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(get_source(np.add.outer(np.arange(6.0), np.arange(6.0))))
                >>> scene.set_bounds([0.0, 0.0, 5.0, 5.0], padding=-0.75)
                Traceback (most recent call last):
                    ...
                ValueError: set_bounds(padding=-0.75): padded(-0.75) would invert this rectangle: ...
                >>> scene.close()

                ```
            - So is a padding that is no number at all, in a message of the same form:
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> scene.set_bounds([0.0, 0.0, 5.0, 5.0], padding="wide")
                Traceback (most recent call last):
                    ...
                ValueError: set_bounds(padding='wide'): must be real number, not str
                >>> scene.close()

                ```

        See Also:
            domain: the same framing by a named region, or a box in a named CRS.
        """
        if bounds is None:
            return self.reset_camera()
        from digitalearth.base.spec.bounds import Bounds, check_padding

        # Asked before the box is read, and so before the camera: a padding of `nan` gave the camera four
        # NaN edges, and one below the floor gave it a box turned inside out.
        try:
            check_padding(padding)
        except (TypeError, ValueError) as refused:
            # A value that is no number raises Python's own `TypeError`, which names neither the call nor the
            # keyword.
            raise ValueError(f"set_bounds(padding={padding!r}): {refused}") from refused
        if isinstance(bounds, Bounds):
            west, south, east, north = bounds.as_bbox()
            box = self._domain_bounds(west, south, east, north, bounds.crs)
        else:
            values = list(bounds)
            if len(values) != 4:
                raise ValueError(
                    "set_bounds() needs a Bounds or a (west, south, east, north) box; "
                    f"got {len(values)} values"
                )
            box = (
                float(values[0]),
                float(values[1]),
                float(values[2]),
                float(values[3]),
            )
        xmin, ymin, xmax, ymax = box
        if padding:
            dx = (xmax - xmin) * padding
            dy = (ymax - ymin) * padding
            xmin, ymin, xmax, ymax = xmin - dx, ymin - dy, xmax + dx, ymax + dy
        existing = self._plotter.bounds if self._plotter is not None else None
        zmin, zmax = (
            (float(existing[4]), float(existing[5])) if existing else (0.0, 0.0)
        )
        self._frame((xmin, xmax, ymin, ymax, zmin, zmax))
        return self

    def screenshot(self, path: Destination | None = None, **kwargs: Any) -> np.ndarray:
        """Render the scene off-screen and return the RGB image (optionally writing it to ``path``).

        Args:
            path: Optional destination for the PNG, as a string or ``os.PathLike``. When ``None`` the
                image is only returned.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.screenshot`.

        Returns:
            numpy.ndarray: the ``(height, width, 3)`` RGB frame.

        Examples:
            - Render to memory and work with the frame as an array:
                ```python
                >>> import pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True, window_size=(200, 150))
                >>> _ = scene.add_mesh(pv.Sphere())
                >>> frame = scene.screenshot()
                >>> frame.ndim, frame.shape[-1]
                (3, 3)
                >>> bool(frame.any())
                True
                >>> scene.close()

                ```
            - Write a PNG to disk; the frame is still returned:
                ```python
                >>> import os, tempfile, pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> with tempfile.TemporaryDirectory() as folder:
                ...     scene = Scene3DBase(off_screen=True)
                ...     _ = scene.add_mesh(pv.Cube())
                ...     out = os.path.join(folder, "frame.png")
                ...     frame = scene.screenshot(path=out)
                ...     scene.close()
                ...     os.path.getsize(out) > 0
                True

                ```

        See Also:
            save: dispatches here for the raster-frame suffixes (:data:`IMAGE_SUFFIXES`).
        """
        if not self._effective_off_screen():
            # The scene renders on-screen, but a screenshot never needs a window: take it from a faithful
            # off-screen copy so the static-image path (this, `_repr_png_`, and `save` to a file) works
            # regardless of the resolved live mode or any pyvista global (#573) — that is what makes
            # `ds.plot(var, backend="3d")` embed inline in a notebook whose kernel never set
            # `pyvista.OFF_SCREEN` — without opening or disturbing the scene's live window.
            return self._offscreen_snapshot(path, **kwargs)
        self._apply_camera()
        # PyVista hands back the last frame of a window it has drawn, which misses whatever was changed since.
        if hasattr(self.plotter, "render"):
            self.plotter.render()
        return self.plotter.screenshot(filename=path, return_img=True, **kwargs)

    def _effective_off_screen(self) -> bool:
        """Whether the scene renders off-screen — the built plotter's mode, else the resolved setting (#573).

        Resolving without building: an already-built plotter's ``off_screen`` is the truth; otherwise the
        ``three_d.off_screen`` setting is resolved (:func:`_resolve_off_screen`) so the static-image path can
        choose between a direct screenshot and an off-screen copy without forcing a window open first.

        Returns:
            ``True`` when the scene renders off-screen, ``False`` when it opens (or would open) a window.
        """
        if self._plotter is not None:
            return bool(self._plotter.off_screen)
        return _resolve_off_screen(self._plotter_settings["off_screen"])

    def _offscreen_snapshot(
        self, path: Destination | None, **kwargs: Any
    ) -> np.ndarray:
        """Render an off-screen copy of an on-screen scene and screenshot it, for the static-image path (#573).

        A screenshot of an on-screen scene would need the window shown first (and no window exists on a
        headless host), so the frame is taken from an off-screen rebuild of the same figure, leaving the
        scene's own (live) plotter untouched. The copy is faithful to the scene's *description*: its layers and
        live camera (from :attr:`figure_spec`), the raw ``add_mesh``/``add_volume`` objects
        (:attr:`held_objects`, which the figure describes but does not carry, review H1), and its ``theme``,
        ``strict`` and plotter kwargs (review M1). The one thing it cannot reproduce is a direct post-draw edit
        to a returned actor (e.g. ``actor.prop.opacity = 0.5``), which lives on the live actor, not in the
        figure — such a tweak is absent from the inline image.

        Args:
            path: Optional destination for the PNG, forwarded to :meth:`screenshot`.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.screenshot`.

        Returns:
            numpy.ndarray: the ``(height, width, 3)`` RGB frame.
        """
        from contextlib import closing

        reserved = {"off_screen", "window_size", "theme"}
        settings = self._plotter_settings
        extra = {k: v for k, v in settings.items() if k not in reserved}
        crs = getattr(self.figure_spec.panels[0].view, "crs", None)
        # Build inside the `with` (closing) so a failure during the rebuild's draw still closes the snapshot's
        # plotter rather than leaking a VTK context (review M3).
        with closing(
            type(self)(
                crs=crs,
                off_screen=True,
                window_size=tuple(settings["window_size"]),
                theme=settings.get("theme"),
                strict=self.strict,
                **extra,
            )
        ) as snapshot:
            # Carry the raw add_mesh/add_volume objects the figure describes but does not hold, so a custom
            # layer is redrawn rather than silently skipped as a missing object (review H1).
            snapshot._custom.update(self._custom)
            # The figure does not hold the axes, the lights or an inset either.
            snapshot._decoration.update(self._decoration)
            snapshot.draw_figure(self.figure_spec)
            return snapshot.screenshot(path, **kwargs)

    def export_html(
        self,
        path: Destination,
        *,
        frames: Iterable[Any] | None = None,
        update: Callable[[Any, Any], Any] | None = None,
        fps: float = DEFAULT_FPS,
        labels: Sequence[str] | None = None,
    ) -> str:
        """Export the scene to a self-contained interactive HTML page (via trame/vtk.js).

        The page embeds the whole mesh, so it grows with the geometry rather than with the rendered image: about
        a 1 MB vtk.js floor plus ~19 bytes per point (a 12x12 grid gives 1.1 MB, 512x512 gives 6 MB, and a
        4700x4700 DEM gives ~430 MB). Past a modest tile the result is technically interactive but too heavy to
        sit beside a notebook or in docs — prefer :meth:`digitalearth.three_d.Scene3D.orbit`, which writes a
        compact GIF/MP4 fly-through of the same scene.

        With `frames` and `update`, which are those of
        :meth:`~digitalearth.three_d.temporal.animation.AnimationMixin.record`, the page holds a whole animation, with
        a slider and a play button, and can still be turned and zoomed while it plays. It holds the geometry of every
        frame, so it grows with their number. Text and colour bars are those of the last frame.

        The destination is normalised to a ``.html`` suffix before writing, and that normalised path is what
        comes back. pyvista's own behaviour here differs by version — the ``trame-pyvista`` component used from
        0.49 rewrites a non-``.html`` suffix, while 0.48's native export honours the name it was given — so
        normalising up front is what makes the two agree and keeps the returned path the file that exists.

        Args:
            path: Destination file. A suffix other than ``.html`` (including ``.HTML``) is replaced with
                ``.html``; a name with no suffix gains one. Replacement is :meth:`pathlib.Path.with_suffix`,
                matching what ``trame-pyvista`` does, so a dotted stem loses its last segment
                (``report.v2`` becomes ``report.html``). Note :meth:`save` dispatches only on a literal
                ``.html`` suffix, so ``save(\"x.htm\")`` raises on the unknown suffix while
                ``export_html(\"x.htm\")`` writes ``x.html``.
            frames: The states of an animation, passed one at a time to `update`.
            update: Draws one of them, as `update(scene, frame)`.
            fps: How many frames a second the page plays.
            labels: What to call each frame beside the slider. `None` counts them.

        Returns:
            The ``.html`` path written, as a string.

        Raises:
            ValueError: for `frames` without `update` or the reverse, no frames, a different number of labels than
                frames, or a rate that is not above 0.
            ImportError: If the trame/vtk.js export stack is missing. pyvista raises this itself and its message
                names the package to install; the ``3d`` extra pulls the stack via ``pyvista[jupyter]``.
                Note pyvista's registry turns a *failing* plugin import into a ``UserWarning`` and drops the
                entry, so a broken-but-installed ``trame-pyvista`` reports that same message — when the
                package is present, read the warning for the real cause.
            RuntimeError: If trame and pyvista are bound to different VTK builds — the message names
                ``VTK_MODULE_NAME``, the variable that reconciles them.

        Examples:
            - Export a small scene. Asking for ``scene.HTML`` writes ``scene.html``, and the returned path is
              the normalised one — the page that exists, on either pyvista — so it can be passed straight on:
                ```python
                >>> import os, tempfile, pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> with tempfile.TemporaryDirectory() as folder:
                ...     scene = Scene3DBase(off_screen=True)
                ...     _ = scene.add_mesh(pv.Sphere())
                ...     out = scene.export_html(os.path.join(folder, "scene.HTML"))
                ...     scene.close()
                ...     os.path.basename(out), os.path.getsize(out) > 0, sorted(os.listdir(folder))
                ('scene.html', True, ['scene.html'])

                ```

        See Also:
            digitalearth.three_d.Scene3D.orbit: a compact GIF/MP4 fly-through, the better choice for a heavy
                scene.
            save: routes here automatically for a ``*.html`` destination.
        """
        # pyvista >=0.49 moved trame support out into the separate `trame-pyvista` package: the export now lives
        # on a registered `trame` plotter component and `Plotter.export_html` is deprecated. This is a capability
        # switch, not a version one — 0.48 ships the same component registry, so a 0.48 user who installs
        # trame-pyvista takes the component branch too. Falling back (rather than raising here) hands the
        # not-installed case to pyvista's own actionable ImportError. The VTK-build check runs before either
        # branch: 0.49 makes it inside the deprecated Plotter.export_html we no longer call, and 0.48 makes
        # it nowhere at all, so doing it here is what guards both versions rather than neither.
        destination = str(Path(path).with_suffix(HTML_SUFFIX))
        _require_one_vtk_build()
        component = getattr(self.plotter, "trame", None)
        export = (
            self.plotter.export_html if component is None else component.export_html
        )
        self.name_what_no_page_shows()
        if frames is None and update is None:
            export(destination)
            return destination
        steps = None if frames is None else tuple(frames)
        if not steps or update is None:
            raise ValueError("an animated page needs frames= and update=, and a frame")
        names = [f"{n} of {len(steps)}" for n in range(1, len(steps) + 1)]
        names = names if labels is None else list(labels)
        if len(names) != len(steps) or not above_zero(fps):
            raise ValueError(
                f"an animated page needs one label per frame and a rate above 0, got {len(names)} labels for "
                f"{len(steps)} frames and fps={fps!r}"
            )
        write_animated_page(self, destination, steps, update, fps, names, export)
        return destination

    def name_what_no_page_shows(self) -> None:
        """Log the layers a page the browser draws leaves out, because it has no way to draw them."""
        layers = [self.get_layer(name) for name in self.layer_ids]
        left = [
            layer.id
            for layer in layers
            if layer.kind in KINDS
            and not KINDS[layer.kind].paged
            and self.figure_spec.layers.is_visible(layer.id)
        ]
        if left:
            logger.warning(
                "the page leaves out %s: a browser cannot draw them; save a picture, or use serve(mode='server')",
                ", ".join(map(repr, left)),
            )

    def export_vector(self, path: Destination) -> Path:
        """Export the current view as a vector graphic (SVG/PDF/EPS/PS/TEX) through VTK's GL2PS exporter.

        Vector SVG/PDF export, for a publication figure that scales without pixelation. The format is the
        suffix of ``path`` — one of :data:`VECTOR_SUFFIXES` — and PyVista's
        :meth:`~pyvista.Plotter.save_graphic` writes it. **GL2PS rasterises what it cannot draw as vectors**: a
        textured terrain, a draped basemap or a ray-cast volume embeds as a raster inset inside the
        otherwise-vector page, so a scene of flat geometry (lines, polygons, a graticule) vectorises cleanly
        while a textured one does not.

        Args:
            path: Output file. Its suffix picks the format and must be one of :data:`VECTOR_SUFFIXES`.

        Returns:
            pathlib.Path: the file that was written.

        Raises:
            ValueError: when ``path``'s suffix is not one this tier exports as a vector — the message names the
                supported set — or when the installed pyvista has no ``save_graphic``.

        Examples:
            - Export a scene to SVG; the file is written and its path handed back:
                ```python
                >>> import os, tempfile, pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> with tempfile.TemporaryDirectory() as folder:
                ...     scene = Scene3DBase(off_screen=True)
                ...     _ = scene.add_mesh(pv.Sphere())
                ...     written = scene.export_vector(os.path.join(folder, "scene.svg"))
                ...     scene.close()
                ...     written.suffix, written.stat().st_size > 0
                ('.svg', True)

                ```
            - A suffix GL2PS cannot write is refused by name, not by a cryptic VTK error:
                ```python
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> try:
                ...     scene.export_vector("scene.png")
                ... except ValueError as error:
                ...     print(str(error).split(";")[0])
                ... finally:
                ...     scene.close()
                export_vector() writes a vector graphic and '.png' is not one it can write

                ```

        See Also:
            save: dispatches here for the vector-graphic suffixes (:data:`VECTOR_SUFFIXES`).
            screenshot: a rendered raster frame, which takes ``scale=`` for a high-resolution master.
        """
        suffix = Path(str(path)).suffix.lower()
        if suffix not in VECTOR_SUFFIXES:
            raise ValueError(
                f"export_vector() writes a vector graphic and {suffix or 'no suffix'!r} is not one it can "
                f"write; use one of {' '.join(VECTOR_SUFFIXES)}"
            )
        exporter = getattr(self.plotter, "save_graphic", None)
        if exporter is None:
            import pyvista as pv

            raise ValueError(
                f"the installed pyvista ({pv.__version__}) has no Plotter.save_graphic, so {suffix!r} cannot "
                "be exported as a vector graphic"
            )
        self._apply_camera()
        exporter(str(path))
        return Path(str(path))

    def save(self, path: Destination, **kwargs: Any) -> Path:
        """Save the scene, dispatching on ``path``'s suffix — a rendered frame, or a scene export.

        Two families share the one entry point, and the suffix decides which:

        - ``.html`` → :meth:`export_html`, a self-contained interactive page (see there for why a heavy scene
          is better served by :meth:`digitalearth.three_d.Scene3D.orbit`, and for the suffix normalisation it
          applies).
        - :data:`IMAGE_SUFFIXES` (``.png`` ``.jpg`` ``.jpeg`` ``.bmp`` ``.tif`` ``.tiff``) →
          :meth:`screenshot`, a rendered raster frame **in the format the suffix names** — ``.tif`` writes a
          TIFF, not a PNG.
        - :data:`SCENE_EXPORTERS` (`.glb` `.gltf` `.obj` `.vrml` `.wrl` `.vtksz`) → an exporter that
          writes the geometry of the whole scene rather than a picture of it.
        - `.stl` `.ply` `.vtp` → the surface of one layer, named with `layer=` when there are several.
          `.ply` keeps its colours, `.vtp` its values, and `.stl` neither.
        - :data:`VECTOR_SUFFIXES` (``.svg`` ``.pdf`` ``.eps`` ``.ps`` ``.tex``) → :meth:`export_vector`, a
          vector graphic of the view (GL2PS), with textured surfaces embedded as raster insets. These take
          **no** ``**kwargs`` — passing any with a vector suffix is refused rather than dropped.
        - anything else — **including a path with no suffix at all** — raises. A format is never invented on
          the caller's behalf, so ``save("scene")`` no longer quietly writes ``scene.png``.

        The suffix match is case-insensitive throughout (``SCENE.HTML`` exports a page).

        **It returns the path it wrote**, like every other tier's ``save()``, so a caller can chain on the
        result without rebuilding the filename — and ``.html`` returns the *normalised* name, which is not
        always the one passed in.

        **Changed, with no transition: it used to return the RGB frame** for a raster suffix, and ``None``
        for an export — a return type that depended on the suffix, and gave the one branch producing a
        useful value no counterpart on the others. Ask for the frame by name instead:
        :meth:`screenshot` writes the same file *and* hands back the array, so ``frame = scene.save(out)``
        becomes ``frame = scene.screenshot(out)`` — one call, the same two effects. Unlike the renamed
        keywords in this batch, which keep their old spelling for a release, a return *type* has no shim to
        offer: a value contrived to read as both a ``Path`` and an array would be worse than the break, so
        this one is announced rather than eased.

        Args:
            path: Output file, as a string or ``os.PathLike``. Its suffix selects the branch.
            **kwargs: Forwarded to the branch that runs — :meth:`screenshot` for a raster frame, the
                ``pyvista.Plotter`` exporter for a scene export (e.g. ``inline_data=False`` for ``.gltf``);
                ignored for HTML.

        Returns:
            pathlib.Path: the file that was written — ``path`` itself for every branch but ``.html``, which
            returns the suffix-normalised name :meth:`export_html` actually wrote.

        Raises:
            ValueError: when ``path`` has no suffix, or one outside the dispatch table; the message names both
                families' supported suffixes. Also when the installed pyvista lacks the exporter a supported
                scene suffix needs.

        Examples:
            - A raster suffix screenshots, and hands back the path it wrote — not the frame:
                ```python
                >>> import os, tempfile, pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> with tempfile.TemporaryDirectory() as folder:
                ...     scene = Scene3DBase(off_screen=True, window_size=(200, 150))
                ...     _ = scene.add_mesh(pv.Sphere())
                ...     out = os.path.join(folder, "scene.png")
                ...     written = scene.save(out)
                ...     scene.close()
                ...     written.name, written.is_file()
                ('scene.png', True)

                ```
            - A scene-export suffix writes the geometry through PyVista's own exporter, and returns its path
              the same way:
                ```python
                >>> import os, tempfile, pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> with tempfile.TemporaryDirectory() as folder:
                ...     scene = Scene3DBase(off_screen=True)
                ...     _ = scene.add_mesh(pv.Sphere())
                ...     written = scene.save(os.path.join(folder, "scene.gltf"))
                ...     scene.close()
                ...     written.suffix, written.stat().st_size > 0
                ('.gltf', True)

                ```
            - An ``.html`` suffix exports an interactive page instead. The match is case-insensitive, and
              :meth:`export_html` normalises the suffix it writes — so ``SCENE.HTML`` lands as ``SCENE.html``
              and the returned path is the normalised one, not the name that was passed:
                ```python
                >>> import os, tempfile, pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> with tempfile.TemporaryDirectory() as folder:
                ...     scene = Scene3DBase(off_screen=True)
                ...     _ = scene.add_mesh(pv.Sphere())
                ...     written = scene.save(os.path.join(folder, "SCENE.HTML"))
                ...     scene.close()
                ...     written.name, sorted(os.listdir(folder))
                ('SCENE.html', ['SCENE.html'])

                ```
            - A suffix-less destination is an error, not a silent ``.png``:
                ```python
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> try:
                ...     scene.save("scene")
                ... except ValueError as error:
                ...     print(str(error).split(";")[0])
                ... finally:
                ...     scene.close()
                save() cannot infer a format from 'scene': it has no suffix

                ```

        See Also:
            screenshot: the raster-frame branch, where its ``**kwargs`` end up, and the only method that
                returns the rendered array.
            export_html: the interactive-page branch.
        """
        suffix = Path(str(path)).suffix.lower()
        if suffix == HTML_SUFFIX:
            # export_html normalises the suffix it writes, so report the name it actually produced rather
            # than the one that was asked for.
            return Path(self.export_html(path))
        if suffix in IMAGE_SUFFIXES:
            self.screenshot(path=path, **kwargs)
            return Path(str(path))
        exporter = SCENE_EXPORTERS.get(suffix)
        if exporter is not None:
            exporter.write(self, Path(str(path)), **kwargs)
            return Path(str(path))
        if suffix in VECTOR_SUFFIXES:
            # A vector graphic routes through save_graphic, which takes none of save()'s **kwargs — so refuse
            # them by name rather than drop them silently (a raster suffix forwards them to screenshot).
            if kwargs:
                raise ValueError(
                    f"save() passes no keywords to a vector export; got {sorted(kwargs)} with {suffix!r}. "
                    "Drop them, or render a high-resolution raster master with screenshot(scale=N)"
                )
            return self.export_vector(path)
        reason = (
            "it has no suffix"
            if not suffix
            else f"{suffix!r} is not a format it can write"
        )
        raise ValueError(
            f"save() cannot infer a format from {str(path)!r}: {reason}; {supported_destinations()}"
        )

    def save_bundle(self, path: Destination) -> Path:
        """Save the whole scene to a versioned zip that :meth:`open_bundle` reads back (#495).

        A scene bundle stores the scene's **description** — its `figure_spec` plus its drawn decoration — in one
        zip, so the picture can be put down and picked up again, on another machine or another day. The camera
        and vertical exaggeration travel inside the figure, so the bundle reproduces the view as well as the
        layers.

        It stores a description, not the data: a layer drawn from a path or URL is re-opened from it on load. A
        scene whose layers were built from an **in-memory** array or object has nothing a description can point
        back at, so it is refused with a message that says to draw from a path instead — the same boundary
        ``figure_spec.to_dict()`` keeps.

        Args:
            path: The bundle file to write.

        Returns:
            pathlib.Path: the file that was written.

        Raises:
            ValueError: when the scene holds a caller-built mesh (``add_mesh``/``add_volume``), a layer drawn
                from an in-memory source, or decoration that is not JSON-serialisable — none of which a
                description can store.

        Examples:
            - Bundle a file-backed scene and read it back into an equivalent one:
                ```python
                >>> import os, shutil, tempfile
                >>> from digitalearth.three_d import Scene3D
                >>> folder = tempfile.mkdtemp()
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain("examples/data/acc4000.tif")
                >>> _ = scene.set_title("Relief")
                >>> out = scene.save_bundle(os.path.join(folder, "scene.dez"))
                >>> scene.close()
                >>> reopened = Scene3D.open_bundle(out, off_screen=True)
                >>> reopened.layer_ids
                ['terrain-1']
                >>> reopened.figure_spec.panels[0].title
                'Relief'
                >>> reopened.close()
                >>> shutil.rmtree(folder)

                ```

        See Also:
            open_bundle: reads a bundle back into a scene.
        """
        if self.held_objects:
            raise ValueError(
                "save_bundle(): a scene holding caller-built meshes (add_mesh/add_volume) cannot be bundled — "
                "the object is not described in the figure; export the geometry with save('scene.gltf'), or "
                "draw from a pyramids source, which a bundle can store"
            )
        try:
            figure_dict = self.figure_spec.to_dict()
        except ValueError as error:
            raise ValueError(
                f"save_bundle(): {error} A bundle stores the description, so bundle a scene whose layers are "
                "drawn from a path or URL rather than an in-memory array"
            ) from error
        import json

        decoration = dict(self._decoration)
        try:
            json.dumps(decoration)
        except TypeError as error:
            raise ValueError(
                f"save_bundle(): the scene's decoration is not JSON-serialisable ({error}); a decoration value "
                "a bundle cannot store — a keyword passed to axes()/orientation_axes(), a chart() figure, or an "
                "in-memory environment() texture (array) — must be removed before bundling"
            ) from error
        from digitalearth.three_d.app.bundle import write_bundle

        return write_bundle(path, figure_dict=figure_dict, decoration=decoration)

    @classmethod
    def open_bundle(cls, path: Destination, **scene_kwargs: Any) -> Self:
        """Read a scene bundle written by :meth:`save_bundle` back into a scene.

        The figure is rebuilt and drawn (:meth:`from_figure`), then the stored decoration is re-applied, so the
        reopened scene draws the same picture — the same layers, the same view, the same title, furniture and
        lighting.

        Args:
            path: The bundle file to read.
            **scene_kwargs: Passed to the scene constructor — ``off_screen``, ``window_size``, ``strict``, ….

        Returns:
            The scene the bundle describes, with every layer drawn.

        Raises:
            ValueError: when the file is not a scene bundle, or is a format version this release cannot read.

        See Also:
            save_bundle: writes the bundle this reads.
        """
        from digitalearth.base.spec import FigureSpec
        from digitalearth.three_d.app.bundle import read_manifest
        from digitalearth.three_d.decoration.decoration import redraw_decoration

        manifest = read_manifest(path)
        scene = cls.from_figure(
            FigureSpec.from_dict(manifest["figure"]), **scene_kwargs
        )
        scene._decoration = dict(manifest.get("decoration", {}))
        redraw_decoration(scene)
        # The layers were drawn before the scene knew that they are drawn apart.
        settle_spread(scene, scene._renderer)
        return scene

    def show(self, **kwargs: Any) -> Any:
        """Display the scene interactively (or render a frame off-screen).

        In a notebook the scene is displayed with the backend named by `jupyter_backend=` here, else by the theme the
        scene was given, else by :meth:`~digitalearth.three_d.Scene3D.jupyter` or `pyvista.set_jupyter_backend()`.

        Args:
            **kwargs: Forwarded to :meth:`pyvista.Plotter.show`.

        Returns:
            Whatever :meth:`pyvista.Plotter.show` returns.

        Examples:
            - Off-screen (as in CI, or under :data:`pyvista.OFF_SCREEN`) it renders a frame and returns without
              opening a window. What comes back is pyvista's own return value, which its `return_cpos`
              theme setting decides — do not rely on it:
                ```python
                >>> import pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> _ = scene.add_mesh(pv.Sphere())
                >>> _ = scene.show()
                >>> scene.close()

                ```
            - Keyword arguments reach :meth:`pyvista.Plotter.show`, so the camera can be framed on the way in:
                ```python
                >>> import pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> _ = scene.add_mesh(pv.Cube())
                >>> _ = scene.show(cpos="xy")
                >>> scene.close()

                ```

        See Also:
            screenshot: returns the rendered frame as an array instead of displaying it.
        """
        self._apply_camera()
        plotter = self.plotter
        # PyVista warns about a notebook backend outside a notebook.
        if (
            getattr(plotter, "notebook", False)
            and kwargs.get("jupyter_backend") is None
        ):
            import pyvista as pv

            kwargs["jupyter_backend"] = (
                plotter.theme.jupyter_backend or pv.global_theme.jupyter_backend
            )
        return plotter.show(**kwargs)

    def close(self) -> None:
        """Close the wrapped plotter and free its render window.

        Closing twice is harmless, so a scene can be closed explicitly inside a ``with`` block that will close
        it again on exit. A scene that never drew has no render window, and closing it opens none.

        Examples:
            - Free the render window when the scene is finished with:
                ```python
                >>> import pyvista as pv
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> _ = scene.add_mesh(pv.Sphere())
                >>> scene.close()
                >>> len(scene.layers)
                1

                ```
            - A second close is a no-op, not an error:
                ```python
                >>> from digitalearth.three_d.core.base import Scene3DBase
                >>> scene = Scene3DBase(off_screen=True)
                >>> scene.close()
                >>> scene.close()

                ```

        See Also:
            __exit__: calls this on the way out of a ``with`` block.
        """
        # A scene that never drew has no render window to free, and must not open one in order to close it.
        if self._plotter is not None:
            self._plotter.close()
        # And the data goes with it. The registry holds strong references, so a session that builds scenes
        # keeps every dataset they drew until something says otherwise — and this is the caller saying so
        # (review M1/M2). A captured `figure_spec` cannot resolve an `object:` source afterwards, which is
        # what "closed" means for a figure whose data lived only in this process.
        forget_namespace(self._objects_ns)

    def __enter__(self) -> Self:
        """Enter the runtime context, returning the scene.

        Returns:
            The same scene instance, so ``with Scene3D(...) as scene:`` binds this object (and
            :meth:`__exit__` closes its plotter).
        """
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> bool:
        """Close the plotter on exit (whether or not the body raised); exceptions propagate.

        Args:
            exc_type: Exception class raised in the block, or ``None``.
            exc: The exception instance, or ``None``.
            tb: The traceback, or ``None``.

        Returns:
            ``False`` — exceptions are not suppressed.
        """
        self.close()
        return False

    def _repr_png_(self) -> bytes | None:
        """Return a PNG of the scene so a notebook embeds a static image inline (#558).

        IPython calls this for the last expression in a cell, so a plain ``ds.plot(var, backend="3d")`` — which
        returns a ``Scene3D`` — shows a rendered image with no caller-side screenshot code, the 3-D counterpart
        of the inline PNG a matplotlib figure embeds. It renders the off-screen frame through
        :meth:`screenshot` and encodes it as PNG bytes, which the saved notebook keeps, so the image survives
        ``nbconvert --execute`` and ``mkdocs-jupyter`` (``execute: false``) static export. The live, interactive
        view stays available through :meth:`~digitalearth.three_d.Scene3D.show` and
        :meth:`~digitalearth.three_d.app.serve.ServeMixin.serve`.

        Rendering is off-screen on its own: :meth:`screenshot` builds the scene's lazy plotter off-screen for
        the snapshot regardless of any setting or the :data:`pyvista.OFF_SCREEN` global (#573), so a plain
        ``ds.plot(var, backend="3d")`` embeds inline in a notebook whose kernel never set that flag — the blank
        cell that used to appear when it was unset is gone.

        Returns:
            bytes: the ``image/png`` payload Jupyter embeds in the cell's saved output, or ``None`` when the
            frame genuinely cannot be rendered (e.g. a frame PIL cannot encode), so the notebook falls back to
            the text repr instead of showing a traceback — a repr must never raise.
        """
        import io

        try:
            from PIL import Image

            buffer = io.BytesIO()
            Image.fromarray(self.screenshot()).save(buffer, format="PNG")
            return buffer.getvalue()
        except Exception:  # noqa: BLE001 - a repr must never raise; degrade to the text repr
            # Covers the whole render→encode path (a GPU/driver that cannot render even off-screen, or a frame
            # PIL cannot encode). The common blank-cell cause — an unset `pyvista.OFF_SCREEN` — no longer
            # reaches here, since `screenshot` now forces off-screen (#573). None → the text repr.
            return None
