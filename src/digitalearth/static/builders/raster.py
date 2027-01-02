"""RasterMixin — raster field rendering: field/contours/pcolormesh/block, composites, spaghetti.

Wires a pyramids ``Dataset`` (reprojected to the display CRS by the base) into cleopatra ``ArrayGlyph`` field
renders, plus the RGB/HSV composites and the ensemble spaghetti overlay.

**A field is read at the size the figure will draw it (ST-5).** Every cell of every raster used to be decoded,
warped whole, and then handed to matplotlib to be resampled down onto a few hundred thousand device pixels. A
band well past the canvas is now read through :class:`~digitalearth.base.sources.view.SourceView` instead — the
canvas and the budget as a :class:`~digitalearth.base.spec.target.RenderTarget` request, answered by pyramids'
windowed read, and warped one window at a time through ``Dataset.spatial.to_crs(..., multithread=True)`` — the
read the interactive tier's viewport loop has driven all along. Below :data:`_DECIMATE_ABOVE` times the canvas
on a side the full read stands, so nothing already drawn moves.
"""

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from math import isfinite
from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph, RgbBands
from cleopatra.styling.perceptual import make_diverging
from cleopatra.styling.scaling import ColorScale
from matplotlib import colormaps
from matplotlib.colors import (
    BoundaryNorm,
    ListedColormap,
    LogNorm,
    Normalize,
    SymLogNorm,
    to_hex,
)

from digitalearth.base.autostyle import auto_style
from digitalearth.base.display import auto_cmap
from digitalearth.base.engines import supports
from digitalearth.base.levels import levels_every
from digitalearth.base.raster_classes import (
    BandClasses,
    asks_categorical,
    classes_of,
)
from digitalearth.base.sources import Source, get_stack, require_drawable
from digitalearth.base.spec import (
    DEFAULT_BAND,
    Bounds,
    LayerSpec,
    RenderTarget,
    Scale,
    Symbology,
)
from digitalearth.base.spec._serial import thawed_value
from digitalearth.base.stretch import (
    DEFAULT_COMPOSITE_BANDS,
    ChannelLimits,
    require_three_bands,
    stretch_to_unit,
)
from digitalearth.static.builders.base import OffLimbError
from digitalearth.static.builders.preprocess import add_cyclic_column
from digitalearth.static.core.scene import LayerRecord, drawing_style
from digitalearth.static.legends.legend import drawn_scale, source_field
from digitalearth.static.render.compat import (
    CENTER_KEY,
    EXTREME_KEYS,
    relocate_flat_style,
)
from digitalearth.static.render.renderer import DrawnLayer
from digitalearth.static.render.style_fold import coerce_color_scale

#: The tier logs through the standard library, as `static/maps/base.py` does — not loguru, which is the web
#: tier's choice. One logger per tier, so a skip and a fallback from the same draw land in the same place.
logger = logging.getLogger(__name__)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.static.builders.base import GeoLayerBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

#: Colormap a field falls back to when ``cmap=None`` and ``auto_style`` resolves none — the tier's literal,
#: kept *behind* the lookup rather than in a signature, so one variable-driven default decides the colour of
#: every backend's render of the same data.
DEFAULT_FIELD_CMAP = "viridis"

#: The named non-linear colour scales ``field()``'s ``scale=`` accepts (SMF-3). Each builds a matplotlib
#: norm in :func:`_scale_norm`, recorded as a plain string on the layer so it is rebuilt — not held as a
#: ``Normalize`` object, which could not travel — when a stored figure is redrawn. ``"power"`` is left out
#: deliberately: a power scale needs a ``gamma`` the other two do not, so it is a follow-up, not a member here.
_COLOUR_SCALES = frozenset({"log", "symlog"})


def _scale_norm(scale: str, vmin: float | None, vmax: float | None) -> Normalize:
    """Build the matplotlib norm a named colour ``scale`` asks for, over an optional ``vmin``/``vmax``.

    The ends come from the layer's ``limits=`` (recorded as ``vmin``/``vmax``); ``None`` on either leaves that
    end for matplotlib to autoscale from the data. A ``"log"`` scale needs strictly-positive data, which
    matplotlib enforces when it draws.

    Args:
        scale: One of :data:`_COLOUR_SCALES` — ``"log"`` or ``"symlog"``.
        vmin: The lower colour limit, or ``None`` to autoscale it.
        vmax: The upper colour limit, or ``None`` to autoscale it.

    Returns:
        A ``LogNorm`` for ``"log"`` or a ``SymLogNorm`` for ``"symlog"``, carrying the given ends.

    Raises:
        ValueError: for a scale that is not in :data:`_COLOUR_SCALES` (guarded earlier at the builder, so
            this is the belt to that braces).

    Examples:
        - A log scale carries the limits it was built with:
            ```python
            >>> from digitalearth.static.builders.raster import _scale_norm
            >>> norm = _scale_norm("log", 1.0, 1000.0)
            >>> type(norm).__name__, norm.vmin, norm.vmax
            ('LogNorm', 1.0, 1000.0)

            ```
        - A symlog scale autoscales an end left as ``None``:
            ```python
            >>> from digitalearth.static.builders.raster import _scale_norm
            >>> norm = _scale_norm("symlog", None, None)
            >>> type(norm).__name__, norm.vmin, norm.vmax
            ('SymLogNorm', None, None)

            ```
    """
    if scale == "log":
        return LogNorm(vmin=vmin, vmax=vmax)
    if scale == "symlog":
        # `linthresh` is the half-width of the linear region around zero; 1.0 is matplotlib's own default and
        # the only value a scale with no further parameters can mean.
        return SymLogNorm(linthresh=1.0, vmin=vmin, vmax=vmax)
    raise ValueError(f"scale={scale!r} is not one of {sorted(_COLOUR_SCALES)}")


#: cleopatra's render kind -> the registered layer kind that render *is* (#303). The two vocabularies are not
#: the same word for the same thing: ``"contour"`` names a matplotlib call, ``"contours"`` names iso-value
#: lines traced from a band, and ``block`` draws a ``pcolormesh`` while being its own entry point. The figure
#: records the second, so a description written here is readable by a tier that has never heard of cleopatra.
FIELD_KINDS = {
    "imshow": "raster",
    "pcolormesh": "mesh",
    "contour": "contours",
    "contourf": "filled_contours",
}

#: Render kinds that draw contour lines/bands, i.e. the ones a resolved ``levels`` describes. ``auto_style``
#: contributes canonical contour levels for the operational fields it recognises (ECMWF Magics), and those
#: belong to a contour render — applying them to ``imshow``/``pcolormesh`` would quietly band a continuous
#: field the caller asked to see continuously.
_CONTOUR_KINDS = frozenset({"contour", "contourf"})

#: The public method each render kind is reached through, for a message that has to name something a caller
#: can call. The kinds are matplotlib's own spellings and two of them share one method, so a skip reported
#: under its kind would name ``imshow`` at a tier whose method is ``field``.
_FIELD_METHODS = {
    "imshow": "field",
    "pcolormesh": "pcolormesh",
    "contour": "contours",
    "contourf": "contours",
}

#: How much larger than the canvas a band must be before a field render decimates it instead of decoding it
#: whole — measured on a side, so this squared is the ratio in cells. Below it the decimated read and the full
#: read differ by less than one output pixel of detail, so the resample would cost more than the saving is
#: worth; above it most of the decoded cells are thrown away by matplotlib's own downsampling.
_DECIMATE_ABOVE = 2.0

#: Device pixels assumed when a scene's figure cannot be measured — matplotlib's own default figure at its
#: default resolution. A budget is needed either way; guessing this one only ever decides *whether* to
#: decimate, never where the data is.
_FALLBACK_CANVAS = (640, 480)


def _canvas_pixels(scene: Any) -> tuple[int, int]:
    """Return the device pixels a scene's figure will be drawn at.

    Device pixels, not inches: a figure saved at 200 dpi draws four times the pixels of the same figure at
    100, and a budget measured in inches would ask for a ten-thousandth of what is actually drawn.

    Args:
        scene: The map being drawn on.

    Returns:
        ``(width, height)`` in pixels, at least one each; :data:`_FALLBACK_CANVAS` for a scene whose figure
        cannot be measured.
    """
    figure = getattr(scene, "fig", None)
    if figure is None:
        return _FALLBACK_CANVAS
    try:
        width, height = figure.get_size_inches()
        dpi = float(figure.dpi)
    except (AttributeError, TypeError, ValueError):  # pragma: no cover - defensive
        return _FALLBACK_CANVAS
    return max(int(float(width) * dpi), 1), max(int(float(height) * dpi), 1)


def _worth_decimating(data: Any, target: RenderTarget) -> bool:
    """Whether a band is far enough past the canvas to be read at a lower resolution.

    Args:
        data: The raster the read would go through.
        target: Where the figure is going, which carries the canvas.

    Returns:
        ``True`` only when the raster reports an integer grid, exposes pyramids' windowed read
        (``read_part``), and holds more than :data:`_DECIMATE_ABOVE` times the canvas on a side. Each of the
        three is a reason *not* to decimate on its own: an unmeasurable grid is not one to decide a read on, a
        source with no window has nothing to read, and a raster near the canvas gains nothing.
    """
    rows, columns = getattr(data, "rows", None), getattr(data, "columns", None)
    if not isinstance(rows, int) or not isinstance(columns, int):
        return False
    if not supports(data, "read_part"):
        return False
    canvas = (target.width or 0) * (target.height or 0)
    return rows * columns > canvas * _DECIMATE_ABOVE**2


def _windowable(scene: Any, data: Any) -> Any:
    """Return the raster to read windows from, warped lazily when the display CRS asks for it.

    Args:
        scene: The map being drawn on, for its display CRS.
        data: The raster the caller gave.

    Returns:
        The raster itself when it is already in the display CRS; pyramids' lazily warped view of it
        (``Dataset.spatial.to_crs(..., multithread=True)``) otherwise, so each window warps only itself. This
        mirrors the interactive tier's ``_windowable``, which faces the same choice.

    Raises:
        Exception: whatever pyramids raises for a warp it cannot set up — a raster wholly behind a clipped
            projection's limb reports ``RuntimeError: Too many points ... failed to transform``. It is raised
            rather than answered, because only ``GeoLayerBase._reproject`` knows that report means "nothing to
            draw here" and turns it into an :class:`~digitalearth.base.crs.OffLimbError`; see
            :func:`_windowed_field`, which hands the decision back to it.
    """
    if not scene._needs_reproject(data):
        return data
    # `to_crs(multithread=True)` (default `maintain_alignment=False`) returns the same lazy, read-only warped
    # VRT the deprecated `warped_view` did (pyramids #1727) — nothing is resampled until a window is read.
    spatial = getattr(data, "spatial", None)
    return None if spatial is None else spatial.to_crs(scene.crs, multithread=True)


def _windowed_field(scene: Any, data: Any, band: int, target: RenderTarget) -> Any:
    """Read one band at the canvas, or answer ``None`` when this raster cannot be read that way.

    Args:
        scene: The map being drawn on, which carries the display CRS.
        data: The raster the layer draws.
        band: The 1-based band.
        target: Where the figure is going, which carries the canvas and the budget.

    Returns:
        A :class:`~digitalearth.base.sources.view.SourceView` of the band at the canvas, or ``None`` when the
        windowed read is not available for it — pyramids cannot warp it lazily, or the read itself failed.

        ``None`` rather than an exception, because the full read is not merely a fallback: it is the path that
        *owns* the off-limb decision. A raster wholly behind a clipped projection's limb makes the lazy warp
        report a failed transform, which only ``GeoLayerBase._prepare`` reads as "nothing to draw" — so a read
        that cannot be done here is handed back to it rather than reinterpreted here. Nothing is hidden:
        whatever is really wrong surfaces from that read, in the tier's own words.
    """
    try:
        windowable = _windowable(scene, data)
        if windowable is None:
            return None
        from digitalearth.base.sources.view import SourceView
        from digitalearth.base.spec import Selection, Viewport

        # No `ref=`: this view is never re-read. A still is drawn at one canvas, so the read that answers the
        # request is the only one — a moving region is `SourceView.reread`'s job, and the tier that has one
        # (interactive) registers its dataset once per layer and drives the re-reads per frame. Registering
        # here instead would mint a `DataRef` per *draw* and pin the warped view in the process-global object
        # table for good, so an animation of a hundred frames would hold a hundred of them alive.
        return SourceView.of(
            windowable,
            selection=Selection.of(band),
            # An unframed viewport names no region, so the request windows the source's own extent at the
            # canvas — which is what a still wants.
            request=target.view_request(Viewport(scene.crs)),
        )
    except Exception as error:  # noqa: BLE001 - the full read decides what it means; see Returns
        logger.debug(
            "field: reading band %s at the canvas failed (%s), falling back to the full read",
            band,
            error,
        )
        return None


def _band_identity(data: Any, band: int) -> tuple[str, str | None]:
    """Return a band's name and units, read from the raster's metadata rather than from its values.

    A windowed read answers with a bare array, which carries neither — pyramids' own docstring says *"pixel
    values only"* — so a decimated field would lose the variable :func:`~digitalearth.base.autostyle.auto_style`
    matches on and the units a colorbar labels itself with. Both are attributes of the raster, so they cost no
    read. The interactive tier makes the same trade for the same reason
    (``InteractiveMap._auto_cmap_for_band``), for the colormap alone.

    Args:
        data: The raster.
        band: The 1-based band.

    Returns:
        ``(variable, units)``; an empty variable and ``None`` units for a band that names neither, which is
        exactly what the full read answers for one.
    """
    names = list(getattr(data, "band_names", None) or [])
    units = list(getattr(getattr(data, "bands", None), "band_units", None) or [])
    variable = names[band - 1] if 1 <= band <= len(names) else ""
    unit = units[band - 1] if 1 <= band <= len(units) else None
    return str(variable or ""), str(unit) if unit else None


def _field_source(
    scene: Any, data: Any, band: int, *, exact: bool = False
) -> tuple[Any, Any]:
    """Read one band for a field render, at the resolution the figure will draw it (ST-5).

    Args:
        scene: The map being drawn on, which carries the display CRS and the canvas.
        data: The raster the layer draws.
        band: The 1-based band.
        exact: Read every cell, however far past the canvas the raster is. A decimated read *combines*
            neighbouring cells, which is right for a magnitude and wrong for nominal class codes — averaging
            codes ``1`` and ``9`` invents a ``5`` that no cell holds — so a categorical field asks for this,
            whether ``scheme="categorical"`` was passed or a categorical colour scale was recorded. ``False``
            (default) decimates a raster far past the canvas, as every other field is read.

    Returns:
        ``(values, identity)`` — the source the render reads its cells and coordinates from, and the source the
        style lookup reads the band's identity from. They are the same object for a full read; for a decimated
        one the identity is restored from the raster's own metadata, because a windowed read answers with a
        bare array (see :func:`_band_identity`).

    Raises:
        OffLimbError: when the data lies outside what the display CRS can show, from
            ``GeoLayerBase._prepare`` on the full-read path.
    """
    target = RenderTarget("image", *_canvas_pixels(scene))
    # Measured on the raster the caller gave, before anything is warped: a raster near the canvas must not pay
    # for a lazy warp it will not use, and the full read below is the path that owns the off-limb decision.
    view = (
        _windowed_field(scene, data, band, target)
        if not exact and _worth_decimating(data, target)
        else None
    )
    if view is None:
        whole = scene._prepare(data, band)
        return whole, whole
    variable, units = _band_identity(data, band)
    identity = Source(
        view.z,
        view.x,
        view.y,
        view.crs,
        {"kind": "raster", "band": band, "variable": variable},
        units,
    )
    return view, identity


def _described_cmap(cmap: Any) -> tuple[Any, Any]:
    """Split a colormap argument into the name a description records and the object held beside the layer.

    Args:
        cmap: What the caller asked for — a name, a ``Colormap``, or ``None`` to resolve one from the data.

    Returns:
        ``(recorded, held)``. A registered colormap is recorded by **name**: the name resolves to the same
        colours wherever the figure is read, and a `Colormap` object has no JSON form. One the caller built
        themselves resolves nowhere, so it is recorded as ``None`` — a figure read back elsewhere draws with
        the variable's own colormap — and held beside the layer, which is what colours this drawing.
    """
    if cmap is None or isinstance(cmap, str):
        return cmap, None
    name = getattr(cmap, "name", None)
    registered = (
        colormaps[name] if isinstance(name, str) and name in colormaps else None
    )
    if registered is not None and registered == cmap:
        return name, None
    return None, cmap


def _described_limits(limits: ChannelLimits | None) -> Any:
    """Return stretch limits in the spelling a description carries: an unmeasurable bound as ``None``.

    :func:`~digitalearth.base.stretch.channel_limits` documents ``(nan, nan)`` for a channel it could not
    measure, and JSON has no spelling for ``nan`` — so a composite frozen on such a stack could not be
    written at all. ``None`` says the same thing in a form the description carries.

    Args:
        limits: The caller's per-channel ``(lo, hi)`` pairs, or ``None`` for a per-call scan.

    Returns:
        The pairs with every non-finite bound as ``None``, or ``None``.
    """
    if limits is None:
        return None
    return tuple(
        tuple(
            None if value is None or not isfinite(float(value)) else float(value)
            for value in pair
        )
        for pair in limits
    )


def _drawing_limits(limits: Any) -> Any:
    """Return recorded limits in the spelling ``stretch_to_unit`` reads, ``None`` back as ``nan``.

    Args:
        limits: The recorded pairs, or ``None``.

    Returns:
        The pairs as floats, a recorded ``None`` bound back as ``nan`` — which is what tells the stretch to
        fall back to this frame's own percentile for that channel.
    """
    if limits is None:
        return None
    return [
        tuple(float("nan") if value is None else float(value) for value in pair)
        for pair in limits
    ]


def _class_plan(layer: LayerSpec, kind: str, scheme: Any) -> tuple[Scale | None, bool]:
    """Decide, before the band is read, how a field layer is classified.

    Args:
        layer: The layer's description, for the colour scale it records.
        kind: The render kind (``via``) — a contour is never drawn class by class from a recorded scale.
        scheme: The ``scheme`` the drawing options carry, or ``None``.

    Returns:
        ``(recorded, codes)``: the recorded colour scale a scheme-less field is drawn by (``None`` for a contour,
        which interpolates), and whether the band holds codes — which must then be read in full, since a
        decimated read averages neighbouring codes into ones no cell holds.

    Raises:
        ValueError: for ``scheme="categorical"`` on a contour kind. Codes are labels, not a surface: filling
            between codes 1 and 5 would paint bands of 2 and 3 where no cell holds them.

    Examples:
        - A contour refuses codes before anything is read:
            ```python
            >>> from digitalearth.base.spec import LayerSpec
            >>> from digitalearth.static.builders.raster import _class_plan
            >>> _class_plan(LayerSpec("a", kind="contours"), "contour", "categorical")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: scheme='categorical' draws one class per cell, and a contour interpolates between codes; ...

            ```
        - An image asked for codes reads them in full; one with no scheme and no recorded scale does not:
            ```python
            >>> from digitalearth.base.spec import LayerSpec
            >>> from digitalearth.static.builders.raster import _class_plan
            >>> _class_plan(LayerSpec("a", kind="raster"), "imshow", "categorical")
            (None, True)
            >>> _class_plan(LayerSpec("a", kind="raster"), "imshow", None)
            (None, False)

            ```
    """
    contour = kind in _CONTOUR_KINDS
    if asks_categorical(scheme) and contour:
        raise ValueError(
            "scheme='categorical' draws one class per cell, and a contour interpolates between codes; draw "
            "a categorical raster with field, pcolormesh or block instead"
        )
    described = getattr(dict(layer.symbology.encodings).get("color"), "scale", None)
    recorded = None if contour else described
    from_record = scheme is None and recorded is not None and recorded.is_categorical
    return recorded, asks_categorical(scheme) or from_record


@dataclass(frozen=True)
class FieldColors:
    """The colour decisions a field render makes that its colormap cannot carry on its own.

    The tier used to state **one** of them, in one place, as a literal:
    ``artist.set_cmap(artist.get_cmap().with_extremes(bad=MISSING_COLOR))`` on a classified vector layer.
    A field stated none, so a nodata cell took matplotlib's transparent default and a clipped value took the
    ramp's own end colour — a field clipped at ``vmax`` drew exactly like one that peaks there.

    They travel as one value rather than as three keywords because they are **one decision** asked at two
    points of the same draw: the keywords have to leave the drawing options before the glyph is built (a
    cleopatra glyph refuses a keyword outside its own list), while the colours can only be applied once the
    artist and its limits exist. A value read at the first point and asked at the second is what keeps those
    two from drifting apart, and what stops the drawer carrying a loose dict between them.

    The divergence centre is the same kind of decision and sits here for the same reason. cleopatra
    symmetrises the limits around a ``center`` **and** swaps in its own diverging colormap when the caller
    named none — but this tier resolves a colormap on every field render, through
    :func:`~digitalearth.base.display.auto_cmap`, so from the glyph's point of view ``cmap`` is always
    explicit and that swap never fires. The result was symmetric limits drawn through a *sequential* ramp:
    the neutral centre the symmetry exists for was not there to land on.

    Attributes:
        missing: Colour for a cell with no value, or ``None`` to leave the colormap's own treatment alone.
        over: Colour for a value above the upper limit, likewise.
        under: Colour for a value below the lower limit, likewise.
        center: The value a diverging scale is built around, or ``None`` when the call asked for none.
        from_center: Whether that centre was stated as ``center=`` rather than through
            ``color_scale="midpoint", midpoint=``. The two spellings differ in one consequence only:
            ``center=`` widens the colour limits (cleopatra symmetrises on it), while a midpoint scale
            keeps the data's own limits. So an off-band ``center=`` moves the limits whatever colormap the
            caller named — which is why that case is announced regardless of the colormap, where a midpoint
            one the caller styled themselves is left silent.

    Examples:
        - Read off a drawing-options dict, which is also how the keywords leave it:
            ```python
            >>> from digitalearth.static.builders.raster import FieldColors
            >>> opts = {"missing": "#cccccc", "cmap": "viridis"}
            >>> colors = FieldColors.stated_on(opts)
            >>> colors.missing, opts
            ('#cccccc', {'cmap': 'viridis'})

            ```
        - A call that states nothing says so, which is the signal to leave the colormap untouched:
            ```python
            >>> from digitalearth.static.builders.raster import FieldColors
            >>> FieldColors.stated_on({"cmap": "viridis"}).states_extremes
            False

            ```
        - Both spellings of a divergence centre are read, and the centre stays in the options because
          cleopatra is the one that symmetrises the limits with it:
            ```python
            >>> from digitalearth.static.builders.raster import FieldColors
            >>> FieldColors.stated_on({"center": 0.0}).center
            0.0
            >>> FieldColors.stated_on({"color_scale": "midpoint", "midpoint": 2.5}).center
            2.5

            ```
    """

    missing: str | None = None
    over: str | None = None
    under: str | None = None
    center: float | None = None
    from_center: bool = False

    @classmethod
    def stated_on(cls, opts: dict[str, Any]) -> "FieldColors":
        """Read this tier's own colour decisions off a drawing-options dict.

        The :data:`~digitalearth.static.render.compat.EXTREME_KEYS` never reach a cleopatra glyph: a glyph
        carries its extremes on the **colormap** it is handed, not as keywords, and refuses by name anything
        outside its own keyword list. Removing them here is what makes them the tier's. The centre is
        *read and left in place* — it is cleopatra's keyword, and symmetrising the limits with it is
        cleopatra's job; only the diverging ramp is this tier's to supply.

        Args:
            opts: The drawing options. The extreme-colour keys are removed from it; the centre is not.

        Returns:
            The decisions the call stated, with ``None`` for each one it did not.

        Raises:
            ValueError: when ``color_scale=`` names no colour scale — raised by
                :func:`~digitalearth.static.render.style_fold.coerce_color_scale`, the same refusal the colour fold
                gives a few lines later, with the same message.
        """
        return cls(
            center=cls._center_on(opts),
            # `center=` is this tier's own keyword and the one that widens the limits; the midpoint spelling
            # does not. Recording which was used is what lets the off-band warning fire on a named colormap
            # for `center=` alone (ST-3, issue #390).
            from_center=opts.get(CENTER_KEY) is not None,
            **{key: opts.pop(key) for key in EXTREME_KEYS if key in opts},
        )

    @staticmethod
    def _center_on(opts: dict[str, Any]) -> float | None:
        """Return the value a diverging scale was asked to be built around, or ``None``.

        Two keywords state one thing, and both are cleopatra's rather than this tier's:

        * ``center=`` symmetrises the colour limits on it — cleopatra's ``_center_limits`` takes the larger
          of ``|vmin - center|`` and ``|vmax - center|`` as the half-range, so the result is
          ``center ± that`` — and the ramp's middle then lands on the centre, one unit of departure being
          one step of colour on either side. Measured: a band running ``-3`` to ``8`` with ``center=0``
          draws through limits ``(-8.0, 8.0)``, and so does the same band with ``vmin=-3, vmax=8`` given
          explicitly, because the symmetrisation is of the *limits* and not of the data;
        * ``color_scale="midpoint", midpoint=`` keeps the data's own asymmetric limits and moves the
          *colour* centre instead, through cleopatra's ``MidpointNormalize``.

        They are different requests and neither is turned into the other. What they share is that both want
        a **diverging ramp**, which is the one part of the request this tier has to supply itself.

        Args:
            opts: The drawing options, read and not mutated. ``midpoint`` counts only together with
                ``color_scale="midpoint"``: on its own it is a field of the colour group that nothing reads,
                so treating it as a request would diverge a plainly-scaled layer.

        Returns:
            The centre as a float, or ``None`` when neither keyword states one.
        """
        center = opts.get(CENTER_KEY)
        if center is not None:
            return float(center)
        midpoint, scale = opts.get("midpoint"), opts.get("color_scale")
        if midpoint is None or scale is None:
            return None
        if coerce_color_scale(scale) is not ColorScale.MIDPOINT:
            return None
        return float(midpoint)

    def centered_limits(self, vmin: float, vmax: float) -> tuple[float, float]:
        """Symmetrise ``(vmin, vmax)`` around the stated centre, reusing cleopatra's own rule.

        Delegates to cleopatra's :meth:`ArrayGlyph._center_limits`, so the numbers match what the
        ``center=`` keyword computes at draw time to the bit — the ``center ± max|limit − center|`` formula
        is cleopatra's and is not restated here. The animation path bakes these in once over the stack so a
        frame drawn with no ``center=`` keyword still spans the symmetric domain cleopatra would have widened
        to (ST-3, issue #390).

        Args:
            vmin: Lower colour limit before symmetrisation.
            vmax: Upper colour limit before symmetrisation.

        Returns:
            The symmetric ``(vmin, vmax)``, or the inputs unchanged when no centre is stated.

        Examples:
            - A band running ``-3`` to ``8`` centred on ``100`` widens to ``(-3, 203)``:
                ```python
                >>> from digitalearth.static.builders.raster import FieldColors
                >>> FieldColors(center=100.0).centered_limits(-3.0, 8.0)
                (-3.0, 203.0)

                ```
        """
        if self.center is None:
            return float(vmin), float(vmax)
        return cast(
            tuple[float, float],
            ArrayGlyph._center_limits(float(vmin), float(vmax), self.center),
        )

    def ramp_over(self, cmap: Any, values: Any, requested: Any) -> Any:
        """Return the colormap this field should draw with, diverging it when the data warrants that.

        Opt-in on both counts. The ramp is replaced only when the call stated a centre *and* the caller named
        no colormap of their own — the two notebooks that already draw a midpoint scale pass
        ``cmap='RdBu_r'``, and restyling them would be a change they did not ask for.

        The detection is :meth:`~digitalearth.base.spec.scale.Scale.straddles` over the band's own domain: a
        ramp centred outside the data draws every value in one arm, which is worse than the sequential ramp
        it would replace. That case keeps the resolved ramp and says so at ``WARNING``, because a silent
        decline reads as the option not working. cleopatra still symmetrises the limits — that is its
        keyword, not this decision — so the decline is of the *ramp* only, and the warning says that too: an
        off-band centre still widens the colour domain to reach the centre. Measured, a band running ``12``
        to ``88`` with ``center=0`` draws through ``(-88.0, 88.0)`` on the sequential ramp that was kept.

        The warning is wider than the ramp swap: an off-band ``center=`` widens the limits *whatever*
        colormap is drawn, so it is announced even when the caller named one (``from_center``) — the gap
        issue #390 closed. A ``color_scale="midpoint"`` centre leaves the limits alone, so a caller who
        styled one themselves is left silent. An animation drives its one per-clip warning through this
        method too, from :meth:`AnimationMixin._freeze_animation_ramp`, which then bakes the symmetric limits
        and drops the ``center=`` keyword so the per-frame draws reach this method with no centre and stay
        quiet — the reason a frame is not a second announcement.

        Measuring the domain costs one pass over the band, which is why it is behind the centre check rather
        than done for every field.

        Args:
            cmap: The colormap this layer resolved to — a registered name or a ``Colormap``.
            values: The band being drawn, as the array the glyph will receive.
            requested: The colormap the caller asked for, or ``None`` when the tier resolved one itself.

        Returns:
            A diverging colormap built from `cmap`'s two end colours, or `cmap` itself — the very object
            that was passed in, so a declined call is a no-op rather than a rebuild.

        Examples:
            - A centre the band straddles replaces the ramp with a diverging one built from its ends:
                ```python
                >>> import numpy as np
                >>> from digitalearth.static.builders.raster import FieldColors
                >>> anomaly = np.array([-3.0, 0.0, 4.0, 8.0])
                >>> FieldColors(center=0.0).ramp_over("viridis", anomaly, None).name
                'viridis-diverging'

                ```
            - It declines three ways, each giving the resolved ramp straight back: no centre was stated,
              the caller named their own colormap, or the band does not straddle the centre:
                ```python
                >>> import numpy as np
                >>> from digitalearth.static.builders.raster import FieldColors
                >>> anomaly = np.array([-3.0, 0.0, 4.0, 8.0])
                >>> rainfall = np.array([12.0, 40.0, 88.0])
                >>> FieldColors().ramp_over("viridis", anomaly, None)
                'viridis'
                >>> FieldColors(center=0.0).ramp_over("viridis", anomaly, "RdBu_r")
                'viridis'
                >>> FieldColors(center=0.0).ramp_over("viridis", rainfall, None)
                'viridis'

                ```
            - An off-band ``center=`` keeps the named colormap and announces the widening (the warning goes
              to the log, so only the kept colormap is shown here):
                ```python
                >>> import numpy as np
                >>> from digitalearth.static.builders.raster import FieldColors
                >>> rainfall = np.array([12.0, 40.0, 88.0])
                >>> FieldColors(center=100.0, from_center=True).ramp_over("RdBu_r", rainfall, "RdBu_r")
                'RdBu_r'

                ```
        """
        if self.center is None:
            return cmap
        scale = Scale.from_values(values)
        straddles = scale.straddles(self.center)
        if not straddles and (requested is None or self.from_center):
            low, high = scale.as_limits()
            logger.warning(
                "field(): the diverging ramp a centre of %s asks for is not drawn — the band runs %s to "
                "%s, so one arm of the ramp would hold every value; the colormap is kept. Only "
                "the ramp is declined: `center=` is cleopatra's keyword and still symmetrises the colour "
                "limits on it, so an off-band centre widens the colour domain to reach the centre (a "
                '`color_scale="midpoint"` scale leaves the limits alone). Centre it inside the data, or '
                "drop the centre.",
                self.center,
                low,
                high,
            )
        if requested is not None or not straddles:
            return cmap
        # The two ends of the resolved ramp become the two arms, which keeps a variable's own auto-styled
        # colours meaningful instead of overriding them with one hard-coded pair. `make_diverging` builds the
        # arms in Lab, equalises their lightness and puts a light neutral between them, so the centre is the
        # lightest colour in the ramp — the property a diverging map is read by.
        ramp = colormaps[cmap] if isinstance(cmap, str) else cmap
        return make_diverging(
            to_hex(ramp(0.0)),
            to_hex(ramp(1.0)),
            name=f"{getattr(ramp, 'name', 'ramp')}-diverging",
        )

    @property
    def states_extremes(self) -> bool:
        """Whether the caller stated any extreme colour at all.

        Returns:
            ``False`` when none was stated, which is the signal to leave the resolved colormap exactly as it
            is — the reason this capability changes nothing for a figure that does not ask for it.

        Examples:
            - One stated colour is enough, and a divergence centre is not one of the three:
                ```python
                >>> from digitalearth.static.builders.raster import FieldColors
                >>> FieldColors(under="#0000ff").states_extremes
                True
                >>> FieldColors(center=0.0).states_extremes
                False

                ```
        """
        return any((self.missing, self.over, self.under))

    def applied_to(self, drawn: DrawnLayer) -> DrawnLayer:
        """Return a drawn layer with the stated colours on its colormap *and* on the scale it publishes.

        The route is through :class:`~digitalearth.base.spec.scale.Scale` rather than straight onto the
        colormap, because the scale is what the layer publishes: the colours end up in the figure's
        description, so a tier that reads that description back can colour the same values the same way.
        No other tier reads them yet: ``STATIC_STYLE_SCHEMA`` declares ``missing``/``over``/``under`` and
        ``INTERACTIVE_STYLE_SCHEMA`` declares none of the three, so the round trip that works today is this
        tier reading back its own figure.

        An extreme that was not stated is passed as ``None``, which is how
        ``matplotlib.colors.Colormap.with_extremes`` says "keep this one" — so a colormap the caller built
        themselves keeps the extremes it already carried, and only the stated ones are restated.

        Args:
            drawn: What the glyph produced. Returned unchanged when it has no artist, when its artist
                colours through no colormap, or when the artist's norm has no limits a scale could be
                published over.

        Returns:
            The layer, with its artist's colormap recoloured and the stated colours on its published scale.

        Examples:
            - The two halves of what it does, read back off a drawn field: the colours are on the drawn
              colormap, and on the scale the figure's colour encoding carries — which is what a tier
              reading the figure back would have to colour from:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from matplotlib.colors import to_hex
                >>> from digitalearth.static import Map
                >>> m = Map(globe=False)
                >>> _ = m.field(
                ...     np.arange(12.0).reshape(3, 4), name="g", over="#ff0000", missing="#cccccc"
                ... )
                >>> cmap = m.artist("g").get_cmap()
                >>> to_hex(cmap.get_over()), to_hex(cmap.get_bad())
                ('#ff0000', '#cccccc')
                >>> described = m.figure_spec.layers.get("g").symbology.encodings["color"].scale
                >>> described.extremes()
                {'missing': '#cccccc', 'over': '#ff0000'}
                >>> m.close()

                ```
        """
        artist = drawn.artist
        if artist is None or not hasattr(artist, "set_cmap"):
            return drawn
        # A categorical field already states its scale — its codes are the one scale a norm cannot express —
        # so the colours are added to *that* rather than to a second reading of the same artist.
        stated = drawn.scale if drawn.scale is not None else drawn_scale(artist)
        if stated is None:
            return drawn
        scale = stated.with_extremes(
            missing=self.missing, over=self.over, under=self.under
        )
        artist.set_cmap(
            artist.get_cmap().with_extremes(
                bad=scale.missing, over=scale.over, under=scale.under
            )
        )
        # `cast` because `dataclasses.replace` is declared to hand back a bare `DataclassInstance`:
        # the object is the `DrawnLayer` that went in, and this method's callers and its own
        # annotation both say so (python:S5886).
        return cast(DrawnLayer, replace(drawn, scale=scale))


def _resolve_field_levels(
    props: Mapping[str, Any], kind: str, z_values: Any, style: Mapping[str, Any]
) -> Any:
    """Return the contour levels a field render draws, or ``None`` for a non-contour kind.

    A caller's recorded ``levels`` wins; otherwise, for a contour kind, an ``interval`` ("one level every N")
    is resolved against the band's own range — a fact about the data, which only the drawer reads — and failing
    that the variable's canonical levels (``style["levels"]``) are used. A non-contour kind takes no levels.

    Args:
        props: The layer's symbology props (``levels``/``interval`` read here).
        kind: cleopatra's render kind (``imshow``/``pcolormesh``/``contour``/``contourf``).
        z_values: The band's cell values, for an ``interval``-derived level set.
        style: The variable's resolved style, carrying its canonical ``levels``.

    Returns:
        The levels to pass to the glyph, or ``None`` when the kind draws none.
    """
    levels = props.get("levels")
    if levels is None and kind in _CONTOUR_KINDS:
        interval = props.get("interval")
        levels = (
            levels_every(z_values, interval)
            if interval is not None
            else style.get("levels")
        )
    return levels


def _apply_scale_norm(opts: dict[str, Any], props: Mapping[str, Any]) -> None:
    """Set ``opts["norm"]`` from a recorded ``scale=`` colour scale (SMF-3), in place.

    A named colour scale builds its own matplotlib norm from the recorded limits, so ``vmin``/``vmax`` feed the
    norm rather than reaching cleopatra as a separate clim — matplotlib refuses a norm and ``vmin``/``vmax``
    together. Rebuilt from the plain ``scale`` string, so a stored figure redrawn on another scene gets the same
    normalisation without a ``Normalize`` object ever having to travel. A layer with no ``scale`` is left alone.

    Args:
        opts: The glyph options, mutated in place: ``vmin``/``vmax`` are popped into the norm and ``norm`` set.
        props: The layer's symbology props, read for ``scale``.
    """
    scale_name = props.get("scale")
    if scale_name:
        opts["norm"] = _scale_norm(
            scale_name, opts.pop("vmin", None), opts.pop("vmax", None)
        )


def draw_field(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Render the raster field a described layer asks for, through ``cleopatra.ArrayGlyph``.

    The one drawer behind ``imshow``/``pcolormesh``/``contour``/``contourf`` — four registered kinds drawn
    by one recipe, told apart by the ``via`` the builder recorded, which is cleopatra's own render kind.

    Args:
        scene: The map being drawn on.
        data: The pyramids ``Dataset`` the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the glyph's mappable.

    Raises:
        OffLimbError: when the data lies entirely outside what the display CRS shows. The builder answers
            it by skipping the layer (or, under ``strict``, letting it out).
    """
    # Thawed whole rather than key by key: a spec freezes every list to a tuple so it still hashes, and
    # `levels` was the one key this drawer knew to thaw back. Nothing held is in `props` on this tier —
    # the scene holds the caller's own objects, and `drawing_style` lays them over the description — so
    # every container here is a described list, and thawing is the exact inverse of the freeze.
    props = thawed_value(dict(layer.symbology.props))
    kind = props["via"]
    opts = drawing_style(scene, layer)
    # The tier's own keywords, taken out before anything cleopatra sees: a glyph carries its extremes on the
    # colormap, not as keywords, so these are folded there once the artist exists and its limits are known.
    colors = FieldColors.stated_on(opts)
    recorded, codes = _class_plan(layer, kind, opts.get("scheme"))
    # Read at the size the figure will draw it: a band far past the canvas comes back decimated through
    # pyramids' windowed read, and `identity` carries the band's name and units a bare windowed array lacks
    # (ST-5). For everything smaller the two are one object and the read is the one this always did.
    src, identity = _field_source(scene, data, props["band"], exact=codes)
    z_values, x_values, y_values = src.z.values, src.x.values, src.y.values
    if opts.pop(
        "cyclic", False
    ):  # close the antimeridian seam for global fields (T5.2)
        z_values, x_values = add_cyclic_column(z_values, x_values)
    # Per-variable defaults (T6.2): the colormap, the canonical contour levels, and the units that label a
    # colorbar the caller did not label itself.
    style = auto_style(identity)
    # A colormap the caller built themselves has no name a description can carry, so it is held beside the
    # layer; a named one was recorded. Either way the caller's choice wins over the variable's own.
    # `.get` rather than `[]` on the style props the builder records: a figure another tier described (drawn
    # here through `to_backend`/`Map.from_figure`) carries the kind, source and portable encoding but not this
    # tier's resolved `cmap`/`default_cmap`/`levels`, so each falls back to the variable's own style (via
    # `auto_cmap`'s lookup) or the tier default. A same-tier figure always carries them, so this changes nothing
    # for it.
    requested = opts.pop("cmap", props.get("cmap"))
    resolved = auto_cmap(
        src,
        requested,
        # `auto_cmap`'s fallback, reached only if the lookup answers no cmap. `auto_style` always answers one,
        # so this is belt-and-suspenders — it just keeps the fallback a real name rather than the `None` a
        # foreign figure's absent `default_cmap` would otherwise pass.
        props.get("default_cmap") or DEFAULT_FIELD_CMAP,
        lookup=lambda _: style,
    )
    # A stated centre asks for a *diverging* ramp as well as symmetric limits, and the resolution above is
    # exactly what stops cleopatra supplying one — so the colour decisions supply it, and only when the band
    # straddles the centre (ST-3).
    opts["cmap"] = colors.ramp_over(resolved, z_values, requested)
    levels = _resolve_field_levels(props, kind, z_values, style)
    if levels is not None:
        opts["levels"] = levels
    _apply_scale_norm(opts, props)
    # Geo-reference the data. cleopatra honours `extent` only for imshow (bbox order
    # [xmin, ymin, xmax, ymax]); contour/contourf/pcolormesh plot in array-index space unless given
    # `coords=(x, y)`. The two are mutually exclusive, so pick by kind — otherwise the field lands at the
    # wrong location/zoom.
    if kind == "imshow":
        placement = {"extent": scene._extent_of(x_values, y_values)}
    else:
        placement = {"coords": (x_values, y_values)}
    classes = _classified(opts, z_values, requested, recorded)
    # cleopatra's glyph constructors reject the regrouped styling keys (levels/style/color_scale/…);
    # relocate them onto the plot() call, where `_render_glyph` folds them into their group objects.
    plot_style = relocate_flat_style(opts)
    glyph = ArrayGlyph(
        z_values,
        exclude_value=[float("nan")],
        ax=scene.ax,
        fig=scene.fig,
        **placement,
        **opts,
    )
    drawn: DrawnLayer = scene._render_glyph(
        glyph,
        kind=kind,
        # `.get` so a figure another tier described draws here: it carries no static `add_colorbar`/`zorder`.
        # `add_colorbar=False` is the ordinary path on this tier — the `Scene` (not the glyph) owns the
        # colorbar and adds it from the layer's colour key — so a cross-tier field is drawn the same way a
        # same-tier one is; it does not mean no colorbar appears.
        add_colorbar=props.get("add_colorbar", False),
        label=style.get("units"),  # the Scene's colorbar labels itself with it (T6.2)
        **plot_style,
    )
    zorder = props.get("zorder")
    if zorder is not None and drawn.artist is not None:
        # Recorded rather than set by the builder afterwards: a backdrop drawn again from its
        # description has to land behind the data again, and the builder is not there the second time.
        drawn.artist.set_zorder(zorder)
    if classes is not None and classes.is_categorical:
        # A categorical scale is the one a norm cannot state — its edges look like any graduated cut — so the
        # drawer says it outright; a graduated one is read off the norm as it always was.
        drawn = cast(DrawnLayer, replace(drawn, scale=classes.scale))
    if colors.states_extremes:
        drawn = colors.applied_to(drawn)
    if props.get("rasterized") and drawn.artist is not None:
        # Recorded, so a redraw/rollback/figure-read-back rasterises the heavy layer again: the point of
        # `rasterized=` is a compact vector (PDF/SVG) export, and the builder is not there the second time.
        drawn.artist.set_rasterized(True)
    # The band's own name, which only the drawer can answer: the builder records a band *number* and never
    # opens the source. It is the same `identity` `auto_style` matched the colormap and the units on.
    return drawn.colored_by(source_field(identity, props["band"]))


def _clip_window(opts: dict[str, Any]) -> tuple[float | None, float | None] | None:
    """Pull a classified layer's ``vmin``/``vmax`` out of the glyph options as a clip window (#378).

    Args:
        opts: The glyph options; ``vmin``/``vmax`` are removed when present, so they drive the classify
            instead of reaching the glyph as a continuous ``clim``.

    Returns:
        A ``(vmin, vmax)`` pair when either limit was given, else ``None``. Each side is ``None`` when that
        limit was not set, so a one-sided window — only a floor, or only a ceiling — is preserved.

    Examples:
        - Both limits become the window and leave ``opts``:
            ```python
            >>> from digitalearth.static.builders.raster import _clip_window
            >>> opts = {"vmin": -100, "vmax": 100, "cmap": "viridis"}
            >>> _clip_window(opts), opts
            ((-100, 100), {'cmap': 'viridis'})

            ```
        - No limits means no window:
            ```python
            >>> from digitalearth.static.builders.raster import _clip_window
            >>> _clip_window({"cmap": "viridis"}) is None
            True

            ```
    """
    vmin = opts.pop("vmin", None)
    vmax = opts.pop("vmax", None)
    if vmin is None and vmax is None:
        return None
    return (vmin, vmax)


def _classified(
    opts: dict[str, Any],
    values: Any,
    requested: Any,
    described: Scale | None = None,
) -> BandClasses | None:
    """Turn a classified raster into what cleopatra draws, and return its classes.

    The classes come from :mod:`digitalearth.base.raster_classes`, the one classifier the three 2-D tiers
    share, so a band classed here is classed — and coloured — exactly as the interactive and web tiers class
    it. cleopatra is then handed what its ``ArrayGlyph`` already supports: explicit class edges, and a
    colormap that puts each class's colour on the slot its edges land on (:func:`_class_lookup`). That second
    half is what makes a class colour the *shared* one: left to cleopatra, a graduated scheme took its colours
    from a 256-slot spread of the colormap, which for a short qualitative map such as ``Set2`` painted every
    class after the first in the map's last colour. ``opts`` is rewritten in place.

    A categorical band is one cleopatra refuses outright — to it a raster value is a magnitude — so drawing it
    as explicit edges, one code per class, is the only way it is drawn at all.

    Args:
        opts: The drawing options; read for ``scheme``, ``k`` and the resolved ``cmap``, and given the edges
            and the class colormap in their place.
        values: The band's cell values.
        requested: The caller's ``cmap``, or ``None`` — for codes, ``None`` takes the shared default
            categorical palette rather than the variable's continuous colormap.
        described: The colour scale the layer's description already carries, if any. With no ``scheme`` a
            categorical or classified one is drawn as recorded: a figure another tier described records its
            classes there, not in ``scheme``. With ``scheme="categorical"`` and no ``cmap`` its colours are
            reused when its categories are exactly this band's codes — a replay of a stored figure has lost a
            caller's unregistered ``Colormap`` (only a name can be written down), but the encoding still holds
            the colours that were drawn.

    Returns:
        The :class:`~digitalearth.base.raster_classes.BandClasses`, or ``None`` when the band is drawn along a
        continuous ramp and ``opts`` is left alone.

    Raises:
        ValueError: from :meth:`BandClasses.planned <digitalearth.base.raster_classes.BandClasses.planned>` — a
            band that is not nominal under `"categorical"`, or an unknown scheme or `k` below one.

    Examples:
        - A graduated scheme is swapped for its edges and a class colormap, and ``k`` is consumed:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.builders.raster import _classified
            >>> opts = {"scheme": "equal_interval", "k": 3, "cmap": "viridis"}
            >>> classes = _classified(opts, np.arange(10.0), None)
            >>> opts["scheme"], "k" in opts, opts["cmap"].N
            ([0.0, 3.0, 6.0, 9.0], False, 256)
            >>> classes.colors
            ('#440154', '#21918c', '#fde725')

            ```
        - Codes take the categorical palette when no ``cmap`` was asked for, not the resolved ramp:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.builders.raster import _classified
            >>> opts = {"scheme": "categorical", "cmap": "viridis"}
            >>> classes = _classified(opts, np.array([1.0, 2.0, 2.0]), None)
            >>> opts["scheme"], classes.colors
            ([0.5, 1.5, 2.5], ('#1f77b4', '#ff7f0e'))

            ```
        - With no ``scheme`` and nothing recorded the band stays a ramp, and ``opts`` is untouched:
            ```python
            >>> import numpy as np
            >>> from digitalearth.static.builders.raster import _classified
            >>> opts = {"cmap": "viridis"}
            >>> _classified(opts, np.arange(10.0), None), opts
            (None, {'cmap': 'viridis'})

            ```
    """
    scheme = opts.get("scheme")
    # `categories` (pooled class codes from a shared scale, e.g. facet) is this tier's own keyword — never a
    # glyph option — so take it out before cleopatra sees anything; it only directs the categorical classify.
    categories = opts.pop("categories", None)
    # `vmin`/`vmax` under a *graduated* scheme are the value window the classes are pinned to (#378): the
    # classes span the window exactly and out-of-range cells clamp into the end classes. They are taken out
    # here so they drive the classify and do not also reach the glyph as a continuous `clim` the classified
    # render would ignore. A categorical or explicit-edge scheme has no window to pin, so they are left in
    # `opts` (which is why a `facet` pooling edges or codes can pass them without conflict); with no scheme
    # they stay in `opts` as the continuous ramp's `clim`.
    graduated = isinstance(scheme, str) and not asks_categorical(scheme)
    clip = _clip_window(opts) if graduated else None
    classes: BandClasses | None
    if scheme is None:
        classes = classes_of(described, opts.get("cmap"))
    else:
        classes = BandClasses.planned(
            values,
            scheme=scheme,
            k=opts.get("k"),
            cmap=requested,
            resolved_cmap=opts.get("cmap"),
            limits=clip,
            categories=categories,
        )
        reusable = (
            asks_categorical(scheme)
            and requested is None
            and described is not None
            and described.is_categorical
            and list(described.categories) == list(classes.scale.categories)
        )
        if reusable:
            # `classes_of` reads the colours off the recorded scale — the ones the figure was drawn in.
            classes = classes_of(described, None)
    if classes is None:
        return None
    edges = list(classes.edges)
    opts["scheme"] = edges
    opts.pop("k", None)
    middles = [(low + high) / 2 for low, high in zip(edges[:-1], edges[1:])]
    opts["cmap"] = _class_lookup(classes.colors, edges, middles)
    return classes


#: How many slots cleopatra's classifying ``BoundaryNorm`` spreads the classes over (``ncolors=256``).
_CLASS_SLOTS = 256


def _class_lookup(
    colors: Sequence[str], edges: Sequence[float], members: Sequence[float]
) -> ListedColormap:
    """Return a colormap that paints each class in that class's colour.

    cleopatra classifies through ``BoundaryNorm(edges, ncolors=256)``, which spreads ``n`` classes over 256
    colour slots rather than onto slots ``0..n-1`` — so a plain ``n``-colour map paints only the first and last
    classes in their own colours, and every class between them in whatever colour its slot lands on (for four
    codes, all the last one). This builds a 256-slot map and puts each colour on the slot a member of its
    class lands in, read off that same norm rather than re-derived, filling forward so every slot is a class
    colour.

    Args:
        colors: One colour per class, in class order.
        edges: The ascending class edges.
        members: One value inside each class, in class order — a code, or a class's midpoint.

    Returns:
        A ``ListedColormap`` of :data:`_CLASS_SLOTS` entries; its "bad" colour stays transparent, so nodata
        cells are left blank.

    Examples:
        - Three codes land on the first, middle and last slots, each in its own colour:
            ```python
            >>> from matplotlib.colors import to_hex
            >>> from digitalearth.static.builders.raster import _class_lookup
            >>> lookup = _class_lookup(["#ff0000", "#00ff00", "#0000ff"], [0.5, 1.5, 2.5, 3.5], [1, 2, 3])
            >>> lookup.N, [to_hex(lookup(slot)) for slot in (0, 127, 255)]
            (256, ['#ff0000', '#00ff00', '#0000ff'])

            ```
    """
    slots = np.asarray(
        BoundaryNorm(edges, ncolors=_CLASS_SLOTS)(np.asarray(members, dtype=float))
    )
    lookup = [colors[0]] * _CLASS_SLOTS
    for slot, color in zip(slots, colors):
        lookup[int(slot) :] = [color] * (_CLASS_SLOTS - int(slot))
    return ListedColormap(lookup)


def _composite_bands(scene: Any, data: Any, props: dict[str, Any]) -> tuple:
    """Return the reprojected dataset and its three stretched channels, band-last.

    The half ``rgb_composite`` and ``hsv_composite`` share: reproject once, read the three bands the
    description names, and stretch them onto ``0-1`` with whatever limits it froze.

    Args:
        scene: The map being drawn on.
        data: The multiband pyramids ``Dataset``.
        props: The layer's recorded properties, holding ``bands``, ``mask_nodata`` and ``limits``.

    Returns:
        ``(dataset, stretched)`` — the display-CRS dataset and a ``(rows, cols, 3)`` float array in ``0-1``.

    Raises:
        OffLimbError: when the data lies entirely outside what the display CRS shows.
    """
    bands = list(props["bands"])
    ds = scene._reproject(data)
    # (rows, cols, n); nodata -> NaN unless mask_nodata=False
    stack = get_stack(ds, bands, mask=props["mask_nodata"])
    return ds, stretch_to_unit(stack, _drawing_limits(props["limits"]))


def _composite_glyph(scene: Any, ds: Any, band_first: Any, opts: dict[str, Any]) -> Any:
    """Build the ``ArrayGlyph`` that draws a three-channel composite as one image.

    Args:
        scene: The map being drawn on.
        ds: The display-CRS dataset, whose cells place the image.
        band_first: The channels as ``(3, rows, cols)`` — cleopatra's ``RgbBands`` path transposes them
            back to band-last for ``imshow``.
        opts: The constructor keywords, already stripped of the regrouped styling keys.

    Returns:
        The glyph, ready to plot.
    """
    return ArrayGlyph(
        band_first,
        rgb_bands=RgbBands(list(range(band_first.shape[0]))),
        extent=scene._extent(ds),
        ax=scene.ax,
        fig=scene.fig,
        **opts,
    )


def draw_rgb_composite(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Compose the three bands a described true/false-colour layer asks for into one image.

    Args:
        scene: The map being drawn on.
        data: The multiband pyramids ``Dataset`` the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the image mappable.

    Raises:
        OffLimbError: when the data lies entirely outside what the display CRS shows.
    """
    props = thawed_value(dict(layer.symbology.props))
    opts = drawing_style(scene, layer)
    ds, stretched = _composite_bands(scene, data, props)
    # cleopatra's RgbBands path is band-FIRST: it does array[indices].transpose(1, 2, 0), so feed
    # (n, rows, cols) and let it transpose back to (rows, cols, n) for imshow.
    band_first = np.moveaxis(stretched, -1, 0)
    plot_style = relocate_flat_style(opts)
    drawn: DrawnLayer = scene._render_glyph(
        _composite_glyph(scene, ds, band_first, opts), **plot_style
    )
    return drawn


def draw_hsv_composite(scene: Any, data: Any, layer: LayerSpec) -> DrawnLayer:
    """Read the three bands a described HSV layer asks for as hue/saturation/value and draw the RGB.

    Args:
        scene: The map being drawn on.
        data: The multiband pyramids ``Dataset`` the layer draws.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.static.render.renderer.DrawnLayer` holding the image mappable.

    Raises:
        OffLimbError: when the data lies entirely outside what the display CRS shows.
    """
    from matplotlib.colors import hsv_to_rgb

    props = thawed_value(dict(layer.symbology.props))
    opts = drawing_style(scene, layer)
    ds, stretched = _composite_bands(scene, data, props)
    rgb = hsv_to_rgb(stretched)  # (rows, cols, 3) RGB
    # band-FIRST for cleopatra's RgbBands path (see draw_rgb_composite); it transposes back to band-last.
    band_first = np.moveaxis(rgb, -1, 0)
    plot_style = relocate_flat_style(opts)
    drawn: DrawnLayer = scene._render_glyph(
        _composite_glyph(scene, ds, band_first, opts), **plot_style
    )
    return drawn


class RasterMixin(_MixinBase):
    """Raster field renders and composites for :class:`~digitalearth.static.map.Map`.

    Every builder here takes the caller's styling as ``**kwargs``/``**opts`` and passes it on to the
    cleopatra glyph untouched. Those keywords **go two ways**
    (see :attr:`~digitalearth.static.core.scene.LayerRecord.opts`). The plain ones — a string, a boolean, a
    finite number, ``None`` — are written into the layer's description as well, so the same figure drawn
    on another scene comes back with the ``vmin``, ``alpha`` or ``title`` the caller asked for. Everything
    else is held on the scene and nowhere else: a ``Normalize``, a per-pixel ``alpha`` array or a dash
    tuple is either unwritable or comes back as something matplotlib refuses, and a figure read elsewhere
    draws those with the engine's defaults. What the description records besides them is the call the
    caller made — the band, the colormap name, the levels, the draw order.
    """

    def _field(
        self,
        dataset: Any,
        *,
        kind: str,
        band: int = DEFAULT_BAND,
        cmap: str | None = None,
        levels: Any = None,
        interval: float | None = None,
        add_colorbar: bool = False,
        default_cmap: str = DEFAULT_FIELD_CMAP,
        draw_band: str | None = None,
        zorder: float | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Any:
        """Render a raster ``dataset`` on the shared axes via ``cleopatra.ArrayGlyph`` (the canonical recipe).

        The colour treatment is resolved here rather than defaulted in a signature: with ``cmap=None`` the
        field's own metadata decides it, through :func:`~digitalearth.base.autostyle.auto_style`, and
        ``default_cmap`` is what answers when that lookup has no opinion. The same lookup supplies the
        contour ``levels`` and the colorbar label (``units``) a caller did not pass — a caller-supplied
        value always wins.

        Args:
            dataset: A pyramids ``Dataset``, or a path or URL to one (reprojected to :attr:`crs`
                first). It is recorded as the layer's source as given, so only a path-backed layer can
                be written down.
            kind: ArrayGlyph render kind (``auto``/``imshow``/``pcolormesh``/``contour``/``contourf``).
            band: 1-based band index.
            cmap: Colormap name, or ``None`` (default) to resolve one from the variable via ``auto_style``.
            levels: Discrete levels (int or sequence of edges), or ``None`` to take the canonical levels
                ``auto_style`` resolved for the variable — on a contour render only.
            interval: Spacing between contour levels — "one level every N" — resolved against the band's own
                range by the drawer, which is the only place the data is read. Give at most one of this or
                ``levels``; ``None`` (default) leaves the levels to ``levels``/``auto_style``.
            add_colorbar: When ``False`` (default) the Scene owns the colorbar, not the glyph.
            default_cmap: Colormap used when ``cmap`` is ``None`` *and* ``auto_style`` resolves none.
            draw_band: Where the layer is drawn in the figure's description, overriding the band its kind
                declares — ``"underlay"`` for a backdrop, which is what
                :meth:`~digitalearth.static.builders.decoration.DecorationMixin.stock_img` draws. ``None``
                (default) takes the kind's own band.
            zorder: The matplotlib draw order to give the render, or ``None`` (default) for whichever
                one the glyph leaves it with. The companion of `draw_band` on the engine's side, and
                recorded for the same reason: a backdrop drawn again from its description — a redraw, a
                rollback, a figure read back — has to come back *behind* the data rather than at the
                default 0.
            scale: A named non-linear colour scale (``"log"``/``"symlog"``) built into a matplotlib norm by
                the drawer, or ``None`` for a linear one. Recorded as a plain string so it round-trips.
                Refused with ``color_scale=``/``norm=`` or a classification ``scheme=``.
            rasterized: When ``True`` the drawn artist is rasterised (``set_rasterized``), so a vector export
                embeds it as an image. Recorded, so a redraw rasterises it again. Defaults to ``False``.
            name: The caller's own name for the layer, used as its id and its label. ``None`` (default)
                generates one from the kind. A name already on the figure is suffixed ``-2``, ``-3``, …
                (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it hidden,
                so a switcher reading the figure agrees with what is on the axes (#327).
            **opts: The caller's own engine keywords, handed to ``ArrayGlyph`` as passed. The plain ones
                are described as well as held; the rest are held beside the layer alone (see the class
                docstring), so a figure drawn on a scene that does not hold them draws those with the
                engine's defaults. ``ArrayGlyph`` refuses a name it does not know rather than dropping it.

        Returns:
            The glyph's mappable (also registered as a Scene layer), or ``None`` when the data lies
            entirely outside what the display CRS shows — an off-limb frame draws nothing rather than
            raising, so a rotation past the far side of a globe still renders.

        Raises:
            TypeError: when `dataset` is something no field render can read — see
                :func:`~digitalearth.base.sources.require_drawable`, which names this call, the type it was
                handed and what it takes. It used to leak ``AttributeError: ... has no attribute 'to_crs'``
                from inside the reprojection instead (#343).
            ValueError: when `dataset` is a bare numpy array and this map is drawn on a globe frame; or from
                ``ArrayGlyph`` for a keyword in ``**opts`` it does not accept, naming the ones it does. The
                layer is dropped from the description again before it propagates, so a refused call leaves
                the scene exactly as it found it.
        """
        require_drawable(
            dataset,
            caller=f"Map.{_FIELD_METHODS[kind]}()",
            accepts=("raster", "array"),
        )
        # Read off `opts` rather than taken as formal parameters: both are recorded as symbology props below,
        # and `field()` forwards them, so keeping them out of this helper's signature holds its parameter count
        # down (the field family already threads a long list through here) without changing the public surface.
        scale = opts.pop("scale", None)
        rasterized = opts.pop("rasterized", False)
        if isinstance(dataset, np.ndarray) and self.globe:
            # A globe frame is a clipped projection with a limb, measured in the display CRS's own units —
            # metres, for every projection this tier draws a globe in. An array is placed at its indices, so
            # a 3 x 4 grid is a speck at the centre of a disc 12,000 km across, and a larger one is a square
            # swallowing the globe. Neither is a picture, and neither raises on its own.
            raise ValueError(
                f"Map.{_FIELD_METHODS[kind]}() cannot draw a bare numpy array on a globe frame: the frame is "
                "a projection limb in the display CRS's units and an array is placed at its own indices, so "
                "nothing relates the two. Wrap the array in a pyramids Dataset to place it, or build the Map "
                "with globe=False"
            )
        if scale is not None:
            if scale not in _COLOUR_SCALES:
                raise ValueError(
                    f"Map.{_FIELD_METHODS[kind]}() scale={scale!r} is not a colour scale; use one of "
                    f"{sorted(_COLOUR_SCALES)}"
                )
            if "color_scale" in opts or "norm" in opts:
                raise ValueError(
                    f"Map.{_FIELD_METHODS[kind]}() takes scale= or color_scale=/norm=, not both: scale= builds "
                    "the colour normalisation itself and would override them"
                )
            if opts.get("scheme") is not None:
                raise ValueError(
                    f"Map.{_FIELD_METHODS[kind]}() takes scale= or scheme=, not both: scale= is a continuous "
                    "colour normalisation and a classification scheme replaces it with discrete classes"
                )
        recorded_cmap, held_cmap = _described_cmap(cmap)
        if held_cmap is not None:
            opts["cmap"] = held_cmap
        record = LayerRecord(
            FIELD_KINDS[kind],
            source=dataset,
            name=name,
            band=draw_band,
            visible=visible,
            symbology=Symbology(
                props={
                    "via": kind,
                    "band": band,
                    "cmap": recorded_cmap,
                    "levels": levels,
                    "interval": interval,
                    "add_colorbar": add_colorbar,
                    "default_cmap": default_cmap,
                    "zorder": zorder,
                    "scale": scale,
                    "rasterized": rasterized,
                }
            ),
            # What the figure records is the call the caller made, not the call cleopatra receives:
            # `draw_field` resolves the colormap and the levels from it and hands cleopatra the result. The
            # caller's own engine keywords travel beside the description, exactly as passed.
            opts=opts,
        )
        try:
            return self._draw(record)
        except OffLimbError:
            self._skipped_off_limb(_FIELD_METHODS[kind])
            return None

    def _limits_pair(self, limits: Any) -> tuple[Any, Any]:
        """Return a caller's `limits=` as its two ends, refusing a value that is not a pair.

        The ends are handed on exactly as given. Either may be `None`, which leaves that end to autoscale,
        and a number is not converted, so the figure records `0` where the caller wrote `0`. What is
        checked is only that there *are* two ends and that neither is text, because those are the two
        mistakes unpacking cannot see: a two-character string unpacks into two one-character "ends" as
        happily as a pair does, and fails later inside numpy in words about a ufunc.

        Whether the two numbers make a usable domain is not decided here. A reversed pair, an equal
        pair and a non-finite end go on to the colour scale as they always did.

        Args:
            limits: What the caller passed as `limits=`, already known not to be `None`.

        Returns:
            The `(vmin, vmax)` ends, as the objects the caller gave.

        Raises:
            ValueError: naming `limits`, when it is text, is not iterable, does not hold exactly two
                values, or holds an end that is text.

        Examples:
            - A pair comes back as its two ends, each the object that was given, `None` included:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> with Map() as m:
                ...     m._limits_pair((0, 1000))
                ...     m._limits_pair([None, 500.0])
                (0, 1000)
                (None, 500.0)

                ```
            - Text is refused although two characters would unpack as two ends:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> with Map() as m:
                ...     m._limits_pair("ab")  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: Map.field limits must be a (vmin, vmax) pair ...; got 'ab'

                ```
            - A value that holds the wrong number of ends is refused with the count:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> with Map() as m:
                ...     m._limits_pair((1,))  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: Map.field limits must be a (vmin, vmax) pair ...; got 1 value: (1,)

                ```
        """
        wanted = (
            f"{type(self).__name__}.field limits must be a (vmin, vmax) pair of numbers, either of which "
            "may be None"
        )
        if isinstance(limits, (str, bytes)):
            raise ValueError(f"{wanted}; got {limits!r}")
        try:
            # Read once into a tuple: an iterator is a pair too, and counting it uses it up.
            ends = tuple(limits)
        except TypeError:
            raise ValueError(f"{wanted}; got {limits!r}") from None
        if len(ends) != 2:
            count = "1 value" if len(ends) == 1 else f"{len(ends)} values"
            raise ValueError(f"{wanted}; got {count}: {ends!r}")
        if any(isinstance(end, (str, bytes)) for end in ends):
            raise ValueError(f"{wanted}; got {ends!r}")
        return ends[0], ends[1]

    def field(
        self,
        data: Any,
        *,
        band: int = DEFAULT_BAND,
        cmap: str | None = None,
        limits: tuple[float, float] | None = None,
        opacity: float | None = None,
        scale: str | None = None,
        rasterized: bool = False,
        name: str | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Render a raster band as a coloured field — a pixel grid (`ArrayGlyph` `kind="imshow"`).

        **A bare 2-D numpy array is drawn too** — the "just show me this grid" case, which was
        `StaticGlyph.plot(arr)` until that class was deleted and which nothing took over (#343). Such a
        layer is **not georeferenced**, and that is not a detail:

        * its coordinates are its **own indices** — the column index on x, the row index on y, cell centres
          on the integers and the image covering `[-0.5, cols - 0.5] x [-0.5, rows - 0.5]`, with the first
          row drawn at the **top** as matplotlib draws every array;
        * **nothing is reprojected.** An array declares no CRS, so :attr:`crs` says nothing about where it
          is and no warp is attempted — :meth:`~digitalearth.static.builders.base.GeoLayerBase._reproject` hands
          it straight back and the layer's `Source` carries `crs=None`;
        * **no georeferenced layer may share the figure.** A basemap, a coastline, a graticule and a
          reprojected raster are all placed in the display CRS, so mixing one in is refused by
          :meth:`~digitalearth.static.core.scene.Scene._require_one_placement` rather than drawn with the array
          as an invisible speck beside it;
        * **a globe frame is refused** for the same reason, at this call;
        * :meth:`~digitalearth.static.builders.projection.ProjectionMixin.set_bounds` still frames the figure,
          and its `bounds` are read in the display CRS — which for such a figure means *array indices*.
          `set_bounds(None)` fits the array, and `set_bounds((0, 0, 4, 3))` frames columns 0-4 and rows
          0-3. Geographic bounds would frame empty axes, and there is nothing to tell them apart by.

        **Nodata in a bare array is a masked array.** There is no sidecar to carry a `no_data_value`, so
        `np.ma.masked_equal(grid, -9999)` (or `NaN` in the values) is how a cell says it has none, and
        those cells are left blank.

        Args:
            data: A pyramids `Dataset`, a bare 2-D numpy array, or a path or URL to a raster
                (reprojected to :attr:`crs` first, except for the array — see above). Only a path-backed
                layer can be written down.
            band: 1-based band index to draw — the Core keyword, named here rather than reached through
                `**kwargs` so it is written down (#324, #332).
            cmap: Colormap name, or `None` (default) to resolve one from the variable via `auto_style`.
                The Core keyword, named here rather than reached through `**kwargs` (#324, #332).
            limits: The colour domain as `(vmin, vmax)`; `None` (default) auto-scales, and so does
                either end given as `None` — `(None, 500)` fixes the top of the ramp and leaves the
                bottom to the data. The spelling :data:`~digitalearth.base.spec.encoding.CHANNELS` and the
                Core contract use, so the same channel is written the same way on every tier (#332); it
                reaches `ArrayGlyph` as its own `vmin`/`vmax`.
            opacity: How opaque the field is, in `[0, 1]`. The Core spelling; `None` (default) sets no
                opacity at all, which is not the same as `1.0`. matplotlib's own `alpha` is what it
                arrives as (#332).
            scale: A named non-linear colour scale — `"log"` or `"symlog"` — or `None` (default) for a
                linear one. It builds the matplotlib norm itself (a `LogNorm` / `SymLogNorm` over
                `limits` when given, else autoscaled) and is recorded as a plain string, so it survives a
                figure round trip where a `Normalize` object could not. `"log"` needs strictly-positive
                data. Refused together with `color_scale=`/`norm=` (it would override them) or
                `scheme=` (a classification replaces the continuous scale).
            rasterized: When `True` the field is drawn as a rasterised artist, so a vector export (PDF / SVG
                / EPS) embeds it as an image rather than as per-cell geometry — a far smaller, faster file for
                a dense raster, while axes, text and furniture stay vector. Recorded, so a redrawn figure
                rasterises it again. Defaults to `False`.
            name: The caller's own name for the layer, used as its id and its label; `None`
                (default) generates one from the kind, and a name already on the figure is suffixed
                `-2`, `-3`, … (#321).
            visible: Whether the layer is drawn. `False` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: Forwarded to :meth:`_field`, which documents the named ones (`levels`,
                `add_colorbar`, `default_cmap`, `draw_band`, `zorder`). Anything
                left over is the caller's own engine styling, split between the layer's description and
                the scene (see the class docstring). `scheme` and `k` classify the band into discrete
                classes, as on the vector layers: a named scheme (`"quantiles"`, `"equal_interval"`,
                `"fisher_jenks"`, …) cut into `k` classes, or a list of explicit class edges. The
                classes are drawn as steps, published as :attr:`last_breaks` and on the layer's colour
                encoding, and keyed by :meth:`colorbar` (ticks on the edges) or :meth:`legend` (one swatch
                per class). Cut points that coincide — tied values under `"quantiles"` — merge, so fewer
                than `k` classes can be drawn; nodata cells fall in no class and stay blank. Explicit edges
                narrower than the data leave cells outside them, and those are painted the colormap's end
                colours — the first and last classes' colours when there are two or more classes — while
                the key lists only the given ranges, so span the data's range when that matters. Without
                `scheme` the field is a continuous ramp, and `k` alone is ignored — it counts the classes
                a named scheme cuts, so it does nothing without one. `scheme="categorical"` is for a band of
                integer class codes (land cover, zone ids): each distinct code becomes its own class,
                coloured from the same categorical palette the vector layers use (`cmap` picks the
                palette), keyed by :meth:`legend` with one swatch per code and published as the layer's
                categories rather than class edges — so :attr:`last_breaks` stays `None` and a
                colorbar is refused in favour of the legend.

                Five more of those keywords decide the **colour domain** and what falls outside it, and
                they are declared in `STATIC_STYLE_SCHEMA` (ST-3, ST-10) rather than named in this
                signature. Measured, `STATIC_STYLE_SCHEMA` carries all five while
                `INTERACTIVE_STYLE_SCHEMA` carries none of them:

                * `robust=True` takes the limits from the band's 2nd and 98th percentile instead of its
                  min and max, so one outlier stops flattening the rest of the field — xarray's spelling,
                  honoured by cleopatra. How much it helps depends on how large a share of the band the
                  outliers are, so the figure it reaches is grid-dependent: measured on a **10x10** grid
                  of zeros with two cells at 1000, the upper limit comes out at about `20` rather than
                  `1000`, while on a 5x5 grid the same two cells are 8% of the band — past the 2% tail
                  — and the limits stay `(0.0, 1000.0)`. An explicit `vmin`/`vmax` wins over it.
                * `center=` is the value a diverging scale is built around. cleopatra symmetrises the
                  limits on it, and this tier supplies the diverging **ramp** — built from the resolved
                  colormap's own two ends — but only when the caller named no `cmap` of their own and
                  the band straddles the centre. A centre outside the band keeps the sequential ramp and
                  says so at `WARNING`, because one arm would otherwise hold every value — the *ramp* is
                  what is declined there, not the centre: cleopatra symmetrises the limits either way, so an
                  off-band centre also widens the domain to reach it (measured: a band running `12` to
                  `88` with `center=0` draws through `(-88.0, 88.0)`).
                * `missing=`, `over=` and `under=` colour what the ramp cannot place: a nodata cell,
                  a value above the upper limit and one below the lower. They are this tier's own keywords
                  (:class:`FieldColors`), folded onto the drawn colormap *and* onto the scale the layer
                  publishes, so they survive into the figure's description and come back on a re-read.
                  This tier is the only one that reads them back so far.
                  Unstated, each leaves the colormap's own treatment alone — which is matplotlib's
                  transparent "bad" and the ramp's end colours.

        Returns:
            This map, so a figure reads as one expression — measured:
            `type(m.field(ds).set_title("Flow").colorbar()).__name__` is `'Map'` (ST-20). **This is the
            canonical note the other builders point at.**

            **The decoration methods chain too**, as of round 1's L6: `coastlines`, `borders`, `land`,
            `ocean`, `lakes`, `rivers`, `text`, `annotate`, `nightshade`, `tissot` and `basemap` are all
            annotated `-> Self`, so `m.field(ds).coastlines().set_title("Flow")` is a `Map` the whole way
            (measured). **The deliberate `-> Any` carve-outs are enumerated here**, and a new one belongs
            in this list rather than beside its own method: `stock_img` hands back its backdrop artist, and
            :meth:`~digitalearth.static.builders.vector.VectorMixin.quiverkey` hands back matplotlib's
            `QuiverKey`. For both, the return *is* the point of the call. `quiverkey` is the further case:
            it draws onto the axes while registering **no layer**, so — measured on a map carrying one
            `quiver` layer — `layer_ids` is `['vectors-1']` either side of it and
            `m.artist("quiverkey")` raises `KeyError`, the reference arrow being furniture that explains a
            layer rather than a layer of its own.

            It returned the `AxesImage` until ST-20, and that was a silent divergence from this
            package's own contract: `Method` (in `digitalearth.base.contract`) declares
            `returns = "self"` as its *default*, so every builder the Core names has always been
            declared chainable — and this tier handed back the engine's object instead. That contract,
            not the other tiers, is what the change answers to: the web and interactive builders do
            answer that way (`field`, `points`, `choropleth` and `lines` are annotated
            `-> Self` on both), but the **3-D tier does not** — measured by an AST scan of
            `src/digitalearth/three_d/`, all **seven** of its data builders are annotated `-> Any`:
            `terrain`, `volume`, `isosurface`, `point_cloud`, `vectors`, `extruded_polygons` and `globe`.
            Each hands back the `pyvista.Actor` its drawer produced, or `None` when the drawer declined
            the layer. So this tier was not the only one returning the engine's object, and the 3-D row is
            still open.
            `tests/test_contract_names.py` holds the tiers to the Core's keywords and call shape and
            does not measure return values, which is why the divergence went unnoticed: the same line
            chained on two tiers and raised `AttributeError` on this one. The `-> Self` promise is
            checked by `tests/test_mixin_contract.py` instead, which requires both halves — the
            annotation, and a body that really hands back `self`.

            **The artist is still reachable**, through
            :meth:`~digitalearth.static.core.scene.Scene.artist`: `m.artist()` hands back what this call used
            to return — the layer drawn last — and `m.artist(layer_id)` names one, so `name=` is the way
            to keep a stable handle on a layer's artist in a figure of several.

            **An off-limb layer is now read from the figure rather than from a `None`.** A layer whose
            data lies entirely outside what the display CRS shows draws nothing and is **absent from**
            :attr:`~digitalearth.static.core.scene.Scene.layer_ids`, so
            :meth:`~digitalearth.static.core.scene.Scene.artist` refuses it by name — the same answer every other
            tier gives, and testable without a return value. An off-limb draw still renders an empty frame
            rather than raising.

        Raises:
            TypeError: when `data` is neither a raster, an array nor a reference to one — refused by name
                (see :meth:`_field`).
            ValueError: when `data` is an array and the map is drawn on a globe frame, or when it is an
                array of any rank but two; or from `ArrayGlyph` for a styling keyword it does not accept;
                or for a `scheme` that cannot classify the band — an unknown
                name, `k` below one, or, under `scheme="categorical"`, a band holding non-integer values,
                more than :data:`~digitalearth.base.raster_classes.MAX_RASTER_CATEGORIES` distinct codes, or
                no valid cell; or when `limits` is not a pair — text, a single number, any count of
                values but two, or a pair with a text end. That one is raised at the call, before a layer
                is described, and names `limits`.

        Examples:
            - Limits that are not a pair are refused by name, before anything is drawn:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from digitalearth.static import Map
                >>> with Map() as m:
                ...     m.field(np.arange(12.0).reshape(3, 4), limits=(0, 1, 2))  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: Map.field limits must be a (vmin, vmax) pair ...; got 3 values: (0, 1, 2)

                ```
            - Either end of the limits may be `None`, which leaves that end of the ramp to the data:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from digitalearth.static import Map
                >>> with Map() as m:
                ...     _ = m.field(np.arange(12.0).reshape(3, 4), name="grid", limits=(None, 5))
                ...     tuple(float(end) for end in m.artist("grid").get_clim())
                (0.0, 5.0)

                ```
            - Draw a bare grid, and read back where its image was placed:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from digitalearth.static import Map
                >>> with Map() as canvas:
                ...     _ = canvas.field(np.arange(12.0).reshape(3, 4), name="grid")
                ...     canvas.artist("grid").get_extent()
                [-0.5, 3.5, -0.5, 2.5]

                ```
            - A diverging field: the centre asks for symmetric limits *and* a diverging ramp, and the
              extreme colours say what a clipped value and a nodata cell are drawn as:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from matplotlib.colors import to_hex
                >>> from digitalearth.static import Map
                >>> anomaly = np.array([[-3.0, 0.0], [4.0, 8.0]])
                >>> with Map() as m:
                ...     _ = m.field(anomaly, name="anom", center=0.0, over="#ff0000", missing="#cccccc")
                ...     m.artist("anom").get_clim()
                ...     m.artist("anom").get_cmap().name
                ...     to_hex(m.artist("anom").get_cmap().get_over())
                (-8.0, 8.0)
                'viridis-diverging'
                '#ff0000'

                ```
            - A centre the band does not straddle keeps the sequential ramp rather than drawing one arm
              of a diverging one, and says so in the log:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from digitalearth.static import Map
                >>> rainfall = np.array([[12.0, 40.0], [50.0, 88.0]])
                >>> with Map() as m:
                ...     _ = m.field(rainfall, name="rain", center=0.0)
                ...     m.artist("rain").get_cmap().name
                'viridis'

                ```
            - Classify a raster into four equal-interval classes, and read back the edges it was cut at:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from pyramids.dataset import Dataset
                >>> from digitalearth.static import Map
                >>> ds = Dataset.read_file("examples/data/acc4000.tif")
                >>> with Map(crs=ds.epsg) as m:
                ...     _ = m.field(ds, scheme="equal_interval", k=4)
                ...     m.last_breaks
                [0.0, 22.0, 44.0, 66.0, 88.0]

                ```
            - Draw a band of class codes as categories, and read the key's labels — one per code:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from digitalearth.static import Map
                >>> landcover = np.array([[1.0, 1.0, 2.0], [3.0, 3.0, 2.0]])
                >>> with Map() as m:
                ...     _ = m.field(landcover, scheme="categorical")
                ...     _ = m.legend()
                ...     [label.get_text() for label in m.ax.get_legend().get_texts()]
                ['1', '2', '3']

                ```
            - A band of fractional values is a magnitude, so the categorical scheme refuses it:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from digitalearth.static import Map
                >>> with Map() as m:
                ...     m.field(np.array([[0.5, 1.0]]), scheme="categorical")  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: scheme='categorical' needs integer class codes ...

                ```
        """
        if limits is not None:
            # The Core channel is `limits`; ArrayGlyph reads its two ends as `vmin`/`vmax`, so it travels
            # on under the engine's own spelling — exactly where a caller's `vmin=`/`vmax=` always went.
            kwargs["vmin"], kwargs["vmax"] = self._limits_pair(limits)
        if opacity is not None:
            # Named `opacity` here and `alpha` where it reaches matplotlib, as on the vector builders.
            kwargs["alpha"] = opacity
        self._field(
            data,
            kind="imshow",
            band=band,
            cmap=cmap,
            scale=scale,
            rasterized=rasterized,
            name=name,
            visible=visible,
            **kwargs,
        )
        return self

    def contours(
        self,
        dataset: Any,
        *,
        levels: Any = None,
        interval: float | None = None,
        filled: bool = False,
        hatches: Sequence[str | None] | None = None,
        hatch_color: str | None = None,
        name: str | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Trace iso-value lines through a raster band, or fill between them.

        One method for both renders, which is what the Tier-2 contract declares and what the web and
        interactive tiers offer. This tier had two — ``contour`` and ``contourf`` — so ``filled=`` meant
        nothing here and a script moving between tiers had to know which of the two to write. Neither
        spelling survives: ``filled=`` is the argument that picks the render.

        Args:
            dataset: A pyramids ``Dataset``, or a path or URL to one (reprojected to :attr:`crs`
                first). Only a path-backed layer can be written down.
            levels: The iso-values to trace — an int (a count) or a sequence of values. ``None``
                (default) takes the variable's canonical levels from ``auto_style``, and leaves the choice
                to matplotlib when it carries none. Give at most one of this or ``interval``.
            interval: Spacing between levels — one level every N, in the band's own units. Resolved
                against the band's range when it is drawn, so only the multiples *inside* the data are
                traced. Give at most one of this or ``levels``.
            filled: ``False`` (default) draws the levels as lines; ``True`` fills the bands between them.
                The two are different matplotlib renders, so this is the argument that picks one.
            hatches: A hatch pattern per band between ``levels`` — ``["///", ""]`` marks the first band and
                leaves the second plain; matplotlib cycles a short list. Bands only exist on a filled
                render, so this needs ``filled=True``. Pass ``fill=False`` as well to leave the bands
                uncoloured and draw only the hatching: the overlay form for a significance or uncertainty
                mask over another field. :meth:`legend` on a hatched layer keys its bands by pattern.
            hatch_color: The colour of the hatch strokes. ``None`` (default) leaves matplotlib's. It needs
                ``hatches`` too — there is nothing to colour without them.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: Forwarded to :meth:`_field`, which documents the named ones. Anything left over is
                the caller's own engine styling, split between the layer's description and the scene
                (see the class docstring).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See :meth:`field` for why
            the return value is the map rather than the artist.

        Raises:
            ValueError: when ``hatches``, ``hatch_color`` or ``fill`` is given without ``filled=True`` —
                line contours have no bands to hatch, and cleopatra would only warn and draw them plain;
                when ``hatch_color`` or ``fill=False`` is given without ``hatches`` — the first colours
                strokes that do not exist, the second leaves a layer that marks the map with nothing, and
                cleopatra warns and draws both anyway; when
                both ``levels`` and ``interval`` are given — two ways of asking for one
                thing, so neither can be silently preferred; when ``interval`` is not a positive finite
                spacing or crosses no level inside the band; for ``scheme="categorical"``, because a contour
                interpolates between class codes (draw categories with :meth:`field`, :meth:`pcolormesh` or
                :meth:`block`); or from ``ArrayGlyph`` for a styling keyword it does not accept.

        Examples:
            - A significance overlay: hatch where p < 0.05, leave the rest of the map as it is, and key it.
              ``labels=`` carries one label per band ``levels=`` declares — two here — while the key draws
              only the bands the map actually marks and the data reaches, which is the first. The count
              therefore comes from the call and not from the raster, so a recorded ``labels=`` keeps
              working when the data stops reaching a band:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalearth import Map
                >>> p = Dataset.from_array(
                ...     arr=np.array([[0.01, 0.3], [0.02, 0.6]]),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ...     no_data_value=-9999.0,
                ... )
                >>> m = Map(crs=4326)
                >>> _ = m.contours(
                ...     p, levels=[0, 0.05, 1], filled=True, hatches=["///", ""], fill=False, name="sig"
                ... )
                >>> list(m.artist("sig").hatches)
                ['///', '']
                >>> legend = m.legend(
                ...     "sig", labels=["p < 0.05", "p >= 0.05"]
                ... ).ax.get_legend()
                >>> [t.get_text() for t in legend.get_texts()], legend.legend_handles[0].get_hatch()
                (['p < 0.05'], '///')
                >>> m.close()

                ```
            - Each of the three band keywords is refused where it would have no effect, by name — a line
              render has no bands to hatch, and the other two have nothing to hatch *with*:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalearth import Map
                >>> p = Dataset.from_array(
                ...     arr=np.array([[0.01, 0.3], [0.02, 0.6]]),
                ...     geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
                ...     no_data_value=-9999.0,
                ... )
                >>> m = Map(crs=4326)
                >>> for bands in ({"hatches": ["///", ""]}, {"filled": True, "hatch_color": "black"}):
                ...     try:
                ...         m.contours(p, levels=[0, 0.05, 1], **bands)
                ...     except ValueError as error:
                ...         print(str(error)[:67])
                contours() hatches the bands between levels, which only a filled re
                contours(hatch_color=) colours the hatch strokes and there are none
                >>> m.close()

                ```
        """
        if levels is not None and interval is not None:
            raise ValueError(
                "contours() takes at most one of interval= or levels=; "
                f"got interval={interval!r} and levels={levels!r}"
            )
        # The three band keywords are guarded together, on both axes. Each one cleopatra answers with a
        # warning and then a render that drops the encoding, which is the silent drop this builder exists
        # to refuse — and until now only two of the three were refused, and only on the `filled=` axis
        # (review M8).
        fill = kwargs.get("fill")
        if not filled and (
            hatches is not None or hatch_color is not None or fill is not None
        ):
            raise ValueError(
                "contours() hatches the bands between levels, which only a filled render has; "
                "pass filled=True (and fill=False to draw the hatching alone)"
            )
        if hatches is None and hatch_color is not None:
            raise ValueError(
                "contours(hatch_color=) colours the hatch strokes and there are none to colour; "
                f"pass hatches=[...] as well, or drop hatch_color={hatch_color!r}"
            )
        if hatches is None and fill is False:
            raise ValueError(
                "contours(fill=False) leaves every band uncoloured, so with no hatches= the layer marks "
                "the map with nothing at all; pass hatches=[...] to draw the overlay, or drop fill=False"
            )
        if hatches is not None:
            kwargs["hatches"] = list(hatches)
        if hatch_color is not None:
            kwargs["hatch_color"] = hatch_color
        self._field(
            dataset,
            kind="contourf" if filled else "contour",
            levels=levels,
            interval=interval,
            name=name,
            visible=visible,
            **kwargs,
        )
        return self

    def pcolormesh(
        self,
        dataset: Any,
        *,
        name: str | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Render a raster as a quadrilateral mesh (``ArrayGlyph`` ``kind="pcolormesh"``).

        Args:
            dataset: A pyramids ``Dataset``, or a path or URL to one (reprojected to :attr:`crs`
                first). Only a path-backed layer can be written down.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: Forwarded to :meth:`_field`, which documents the named ones. Anything left over is
                the caller's own engine styling, split between the layer's description and the scene
                (see the class docstring).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See :meth:`field` for why
            the return value is the map rather than the artist.

        Raises:
            ValueError: from ``ArrayGlyph`` for a styling keyword it does not accept.
        """
        self._field(dataset, kind="pcolormesh", name=name, visible=visible, **kwargs)
        return self

    def block(
        self,
        dataset: Any,
        *,
        name: str | None = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Render a raster as a filled cell mesh — currently an alias of :meth:`pcolormesh`.

        ``block`` is meant for *discrete* per-cell rectangles aligned to cell **edges**. cleopatra's
        ``pcolormesh`` path accepts cell-**centre** coordinates only (it rejects edge arrays of length
        ``n + 1``), so true edge-aligned blocks need an upstream cleopatra option; until that lands ``block``
        draws the same filled mesh as :meth:`pcolormesh`. It is kept as a distinct, stable entry point so
        callers and examples can switch to true blocks transparently once cleopatra supports them.

        Args:
            dataset: A pyramids ``Dataset``, or a path or URL to one (reprojected to :attr:`crs`
                first). Only a path-backed layer can be written down.
            name: The caller's own name for the layer, used as its id and its label; ``None``
                (default) generates one from the kind, and a name already on the figure is suffixed
                ``-2``, ``-3``, … (#321).
            visible: Whether the layer is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the drawing (#327).
            **kwargs: Forwarded to :meth:`_field`, which documents the named ones. Anything left over is
                the caller's own engine styling, split between the layer's description and the scene
                (see the class docstring).

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See :meth:`field` for why
            the return value is the map rather than the artist.

        Raises:
            ValueError: from ``ArrayGlyph`` for a styling keyword it does not accept.
        """
        self._field(dataset, kind="pcolormesh", name=name, visible=visible, **kwargs)
        return self

    @staticmethod
    def _extent_of(x: Any, y: Any) -> list[float]:
        """Return the bbox-order extent of the cells 1-D x/y centres describe, as cleopatra takes it.

        The coordinates name the middle of each cell, and the extent is the rectangle those cells *cover* —
        half the outermost spacing further out on every side (:meth:`Bounds.cell_edges`). Taken from the
        smallest and largest centre instead, the image would be drawn one cell narrower and one shorter than
        the data, with every pixel at ``(n - 1) / n`` of its size (#301).

        Args:
            x: X coordinates, already in the display CRS.
            y: Y coordinates, already in the display CRS.

        Returns:
            ``[xmin, ymin, xmax, ymax]``. The ordering comes from
            :meth:`~digitalearth.base.spec.bounds.Bounds.as_bbox` rather than a list written out here, so it
            cannot drift from the ordering the axes path uses. The `Bounds` is built only to name that
            ordering and is unwrapped immediately, so it carries no CRS: the caller's coordinates are already
            in the display one, and a CRS that changes nothing is a parameter every caller must think about
            for no benefit.
        """
        return Bounds.cell_edges(x, y, crs=None).as_bbox()

    def _extent(self, ds: Any) -> list[float]:
        """Return the bbox-order extent of the cells a dataset's coordinates describe, as cleopatra takes it.

        Args:
            ds: The display-CRS source whose ``x``/``y`` cell centres bound the image.

        Returns:
            ``[xmin, ymin, xmax, ymax]`` — the rectangle the cells cover, as :meth:`_extent_of` places it.
        """
        return self._extent_of(ds.x, ds.y)

    def rgb_composite(
        self,
        dataset: Any,
        bands: Sequence[int] = DEFAULT_COMPOSITE_BANDS,
        *,
        mask_nodata: bool = True,
        limits: ChannelLimits | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Render three raster bands as a true/false-colour RGB image (``ArrayGlyph`` RGB path).

        Args:
            dataset: A multiband pyramids ``Dataset``, or a path or URL to one (reprojected to the
                display CRS first). Only a path-backed layer can be written down.
            bands: Three 1-based band indices mapped to R, G, B. Defaults to ``(1, 2, 3)``.
            mask_nodata: When ``True`` (default) each band's nodata cells are excluded from the 2-98
                percentile stretch (and render transparent). Pass ``False`` for the raw values (the
                pre-mask behaviour, where the nodata sentinel participates in the stretch).
            limits: Optional frozen ``(lo, hi)`` stretch bounds, one pair per channel — skips the per-call
                percentile scan. :meth:`~digitalearth.static.builders.animation.AnimationMixin.animate` fills
                these from the whole stack so a composite animation holds one stretch across its frames.
            **opts: Styling kwargs, filtered to ``ArrayGlyph``'s accepted options.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See :meth:`field` for why
            the return value is the map rather than the artist.

        Raises:
            ValueError: when ``bands`` does not hold exactly three indices, or ``limits`` is given without
                one ``(lo, hi)`` pair per channel.

        Examples:
            - Composite three bands of a multiband raster into one RGB image:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalearth.static import Map
                >>> ds = Dataset.read_file("examples/data/acc4000.tif")
                >>> base = np.nan_to_num(ds.io.read_array(band=0).astype("float32"))
                >>> rgb = Dataset.from_array(arr=np.stack([base, base, base]),
                ...                          geo_ref=GeoReference(geo=ds.geotransform, epsg=ds.epsg))
                >>> m = Map(crs=rgb.epsg)
                >>> _ = m.rgb_composite(rgb)
                >>> len(m.ax.images)
                1
                >>> m.close()

                ```
            - Frozen ``limits`` replace the per-call stretch: a white point far above the data renders it
                black, which is what holds a sequence of frames on one scale:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalearth.static import Map
                >>> ds = Dataset.read_file("examples/data/acc4000.tif")
                >>> base = np.nan_to_num(ds.io.read_array(band=0).astype("float32"))
                >>> rgb = Dataset.from_array(arr=np.stack([base, base, base]),
                ...                          geo_ref=GeoReference(geo=ds.geotransform, epsg=ds.epsg))
                >>> m = Map(crs=rgb.epsg)
                >>> _ = m.rgb_composite(rgb, limits=[(0.0, 1e6)] * 3)
                >>> round(float(np.nanmax(m.ax.images[-1].get_array())), 3)
                0.0
                >>> m.close()

                ```

        See Also:
            hsv_composite: The same three bands read as hue/saturation/value instead.
            digitalearth.base.stretch.channel_limits: Derives the ``limits`` this accepts.
        """
        require_three_bands("rgb_composite", bands)
        self._composite(
            "rgb_composite",
            dataset,
            bands,
            mask_nodata,
            limits,
            opts,
            name=name,
            visible=visible,
        )
        return self

    def _composite(
        self,
        via: str,
        dataset: Any,
        bands: Sequence[int],
        mask_nodata: bool,
        limits: ChannelLimits | None,
        opts: dict,
        name: str | None = None,
        visible: bool = True,
    ) -> Any:
        """Record a three-band composite and draw it, answering an off-limb warp with a skipped layer.

        The half :meth:`rgb_composite` and :meth:`hsv_composite` share once the band count is validated —
        they differ only in the recipe they record, which is what picks the drawer.

        Args:
            via: The recipe the figure records, ``"rgb_composite"`` or ``"hsv_composite"``.
            dataset: The multiband pyramids ``Dataset``, or a path or URL to one. It is recorded as the
                layer's source as given, so only a path-backed layer can be written down.
            bands: The three 1-based band indices.
            mask_nodata: Whether each band's nodata cells are excluded from the stretch.
            limits: Frozen per-channel ``(lo, hi)`` stretch bounds, or ``None`` for a per-call scan.
            opts: The caller's styling keywords, as they were written — described where
                :func:`~digitalearth.base.spec._serial.travels_in_a_figure` accepts them, held beside the layer
                otherwise.
            name: The caller's own name for the layer, used as its id and its label; ``None`` generates
                one from the kind (#321).
            visible: Whether the layer is drawn — ``False`` builds it hidden and describes it hidden
                (#327).

        Returns:
            The image mappable, or ``None`` when the data lies outside what the display CRS shows.

        Raises:
            TypeError: when `dataset` is not a multiband raster or a reference to one. A bare numpy array is
                refused here where :meth:`field` takes one: a composite reads three *bands*, and an array is
                one grid with no band dimension for :func:`~digitalearth.base.sources.get_stack` to index.
        """
        require_drawable(dataset, caller=f"Map.{via}()", accepts=("raster",))
        record = LayerRecord(
            "rgb",
            source=dataset,
            name=name,
            visible=visible,
            symbology=Symbology(
                props={
                    "via": via,
                    "bands": tuple(bands),
                    "mask_nodata": mask_nodata,
                    "limits": _described_limits(limits),
                }
            ),
            opts=opts,
        )
        try:
            return self._draw(record)
        except OffLimbError:
            self._skipped_off_limb(via)
            return None

    def hsv_composite(
        self,
        dataset: Any,
        bands: Sequence[int] = DEFAULT_COMPOSITE_BANDS,
        *,
        mask_nodata: bool = True,
        limits: ChannelLimits | None = None,
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Self:
        """Render three raster bands as an HSV composite (hue/sat/value → RGB → image).

        Args:
            dataset: A multiband pyramids ``Dataset``, or a path or URL to one (reprojected to the
                display CRS first). Only a path-backed layer can be written down.
            bands: Three 1-based band indices mapped to H, S, V. Defaults to ``(1, 2, 3)``.
            mask_nodata: When ``True`` (default) each band's nodata cells are excluded from the 2-98
                percentile stretch (and render transparent). Pass ``False`` for the raw pre-mask behaviour.
            limits: Optional frozen ``(lo, hi)`` stretch bounds, one pair per channel (H, S, V) — skips the
                per-call percentile scan, so an animation can hold one stretch across its frames.
            **opts: Styling kwargs, filtered to ``ArrayGlyph``'s accepted options.

        Returns:
            This map (chainable). The drawn artist is reached with
            :meth:`~digitalearth.static.core.scene.Scene.artist` — ``map.artist()`` for the layer just
            drawn, or ``map.artist(layer_id)`` by name — and a layer the display CRS could not place
            drew nothing, so it is absent from the figure and refused there. See :meth:`field` for why
            the return value is the map rather than the artist.

        Raises:
            ValueError: when ``bands`` does not hold exactly three indices, or ``limits`` is given without
                one ``(lo, hi)`` pair per channel.

        Examples:
            - Read three bands as hue/saturation/value and render the resulting RGB image:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalearth.static import Map
                >>> ds = Dataset.read_file("examples/data/acc4000.tif")
                >>> base = np.nan_to_num(ds.io.read_array(band=0).astype("float32"))
                >>> hsv = Dataset.from_array(arr=np.stack([base, base * 0.5, base * 0.25]),
                ...                          geo_ref=GeoReference(geo=ds.geotransform, epsg=ds.epsg))
                >>> m = Map(crs=hsv.epsg)
                >>> _ = m.hsv_composite(hsv)
                >>> len(m.ax.images)
                1
                >>> m.close()

                ```
            - The rendered image is band-last RGB, one value per channel per cell:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalearth.static import Map
                >>> ds = Dataset.read_file("examples/data/acc4000.tif")
                >>> base = np.nan_to_num(ds.io.read_array(band=0).astype("float32"))
                >>> hsv = Dataset.from_array(arr=np.stack([base, base * 0.5, base * 0.25]),
                ...                          geo_ref=GeoReference(geo=ds.geotransform, epsg=ds.epsg))
                >>> m = Map(crs=hsv.epsg)
                >>> _ = m.hsv_composite(hsv)
                >>> m.ax.images[-1].get_array().shape[-1]
                3
                >>> m.close()

                ```

        See Also:
            rgb_composite: The same three bands mapped straight to red/green/blue.
            digitalearth.base.stretch.channel_limits: Derives the ``limits`` this accepts.
        """
        require_three_bands("hsv_composite", bands)
        self._composite(
            "hsv_composite",
            dataset,
            bands,
            mask_nodata,
            limits,
            opts,
            name=name,
            visible=visible,
        )
        return self

    def spaghetti(
        self,
        collection: Any,
        band: int = DEFAULT_BAND,
        *,
        name: str | None = None,
        visible: bool = True,
        **opts,
    ) -> Self:
        """Overlay each member of a ``DatasetCollection`` as line contours on one axes (ensemble spaghetti).

        Args:
            collection: A pyramids ``DatasetCollection`` whose members share a grid. Unlike the
                single-raster builders this takes no path: a collection is a set of rasters rather
                than one file.
            band: 1-based band read from each member.
            name: The caller's own name for the layers, used as their ids and labels; ``None``
                (default) generates one per member. One call draws **one layer per member**, so a
                single name is shared and the second and later take ``-2``, ``-3``, … (#321).
            visible: Whether the members are drawn. ``False`` builds them hidden **and** describes
                them hidden (#327).
            **opts: Styling kwargs forwarded to the per-member contour call.

        Returns:
            This map (chainable). It returned the list of per-member contour mappables until ST-20; the
            members are now read one at a time, by id — ``map.artist(layer_id)`` for any of the ids
            :attr:`~digitalearth.static.core.scene.Scene.layer_ids` lists, and ``map.artist()`` for the last
            member drawn.

            A member lying outside what the display CRS shows draws nothing and is absent from that
            record, exactly as it was absent from the list — so the record is still one entry per
            *drawn* member and cannot be zipped against ``collection.datasets`` when some are skipped.
            Pair by drawing members individually if a per-member legend needs to know which is which.
        """
        for member in collection.datasets:
            self._field(
                member,
                kind="contour",
                band=band,
                add_colorbar=False,
                name=name,
                visible=visible,
                **opts,
            )
        return self
