"""Cut a raster band into colour classes once, for every tier that draws it.

A raster drawn with ``scheme=`` is coloured class by class rather than along a continuous ramp. Two things
decide what a viewer sees, and both are decided here so that no tier can answer them differently:

- **the classes** — the class edges of a graduated scheme (``"quantiles"``, ``"equal_interval"``, an explicit
  list of edges, …), cut by :meth:`~digitalearth.base.spec.scale.Scale.breaks_of`, the classifier the
  graduated vector layers already share; or, for ``scheme="categorical"``, one class per integer code;
- **the colour of each class** — the shared categorical palette for codes, the same one a categorical vector
  column takes, and :func:`~digitalearth.base.symbology.sample_cmap` for graduated classes, the sampler every
  tier's graduated vector layer uses.

The result is a :class:`BandClasses`: the layer's colour :class:`~digitalearth.base.spec.scale.Scale` (what a
figure records and a legend is derived from), the edges each cell is binned by, and one colour per class.
:func:`classes_of` turns a *recorded* scale back into the same thing, which is how a figure one tier
described draws on another: the classes travel in the layer's colour encoding, so the drawing tier does not
classify the band a second time.

Engine-neutral: numpy and :mod:`digitalearth.base` only — no renderer is imported, so the static, interactive
and web tiers can all build on it.
"""

import numbers
from collections.abc import Sequence, Sized
from dataclasses import dataclass
from typing import Any

import numpy as np

from digitalearth.base.landcover import LandCover, land_cover
from digitalearth.base.spec.scale import DEFAULT_CLASS_COUNT, Scale
from digitalearth.base.symbology import (
    categorical_colors,
    resolve_categorical_cmap,
    sample_cmap,
)

__all__ = [
    "MAX_RASTER_CATEGORIES",
    "DEFAULT_CLASS_CMAP",
    "BandClasses",
    "asks_categorical",
    "check_color_count",
    "class_index",
    "classes_of",
    "classify_band",
    "code_edges",
    "codes_of",
    "is_categorical",
    "recorded_scheme",
    "raster_categories",
]

#: The most distinct codes a ``scheme="categorical"`` raster is drawn with. A key of more swatches than this
#: stops being readable, and a band with that many distinct values is almost always a magnitude rather than a
#: set of classes — so it is refused, pointing at a graduated scheme.
MAX_RASTER_CATEGORIES = 24

#: The colormap graduated classes are sampled from when none is given — every tier's default field colormap.
DEFAULT_CLASS_CMAP = "viridis"

#: The magnitude a class code must stay below: past ``2**52`` a float no longer resolves the half step the class
#: edges sit on (see :func:`code_edges`).
_EXACT_CODE_LIMIT = 2.0**52


@dataclass(frozen=True)
class BandClasses:
    """How a classified raster band is coloured: its scale, the edges its cells are binned by, and the colours.

    Attributes:
        scale: The layer's colour scale — categorical (the codes and their colours) or graduated (the class
            edges as its breaks). It is what a figure records in the layer's colour encoding, and what every
            tier's legend is derived from.
        edges: The class edges each cell is binned by, ascending: one more than there are classes. For codes,
            half a step either side of each code and midway between neighbours (:func:`code_edges`).
        colors: One ``#rrggbb`` colour per class, in class order.
        labels: What each class is called, when ``scheme`` named a land-cover map; empty otherwise.

    Examples:
        - Three equal-interval classes of a ramp, coloured from viridis:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import classify_band
            >>> classes = classify_band(np.arange(10.0), "equal_interval", 3, "viridis")
            >>> classes.edges
            (0.0, 3.0, 6.0, 9.0)
            >>> classes.colors
            ('#440154', '#21918c', '#fde725')

            ```
        - A band of codes gets one class per code, and its scale records the codes as categories:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import classify_band
            >>> classes = classify_band(np.array([[1, 3], [3, 1]]), "categorical", None, None)
            >>> classes.scale.categories, classes.edges, classes.colors
            ((1, 3), (0.5, 2.0, 3.5), ('#1f77b4', '#ff7f0e'))

            ```
    """

    scale: Scale
    edges: tuple[float, ...]
    colors: tuple[str, ...]
    labels: tuple[str, ...] = ()

    @property
    def is_categorical(self) -> bool:
        """Whether each class is one integer code rather than a range of values.

        Returns:
            ``True`` for a ``scheme="categorical"`` band.

        Examples:
            - Codes are categorical; a graduated scheme is not:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.raster_classes import classify_band
                >>> classify_band(np.array([1, 2, 2]), "categorical", None, None).is_categorical
                True
                >>> classify_band(np.arange(4.0), "quantiles", 2, "viridis").is_categorical
                False

                ```
        """
        return self.scale.is_categorical

    @classmethod
    def planned(
        cls,
        values: Any,
        *,
        scheme: Any,
        k: Any,
        cmap: Any,
        resolved_cmap: Any = None,
        limits: tuple[float | None, float | None] | None = None,
        categories: Any = None,
    ) -> "BandClasses":
        """Classify a band for a builder, which knows both the colormap asked for and the one its tier resolved.

        It is :func:`classify_band`, with the choice of palette made: class codes are coloured from `cmap` alone, so
        that `None` takes the categorical palette, or a land-cover map's own colours, rather than a ramp. Graduated
        classes are coloured from `resolved_cmap`, the one a continuous drawing of the band would use.

        Args:
            values: The band's cell values; `NaN` and masked cells are nodata.
            scheme: `"categorical"`, the name of a land-cover map, a named graduated scheme, or the class edges. Not
                `None`: a band with no scheme has no classes.
            k: How many classes a named graduated scheme cuts; `None` takes the default.
            cmap: The colormap the caller asked for, or `None`.
            resolved_cmap: The colormap the tier resolved for the band. Only graduated classes read it, and `None`
                gives them :data:`DEFAULT_CLASS_CMAP`.
            limits: The `(vmin, vmax)` window a named graduated scheme is pinned to, either end of which may be
                `None`; or `None` for no window. The pair is passed on as it is given, so `(None, None)` is a window
                open at both ends. It cuts the classes no window cuts, except in a band of one value, which
                `"equal_interval"` classifies with it and refuses without it.
            categories: The codes to give a class to, instead of the ones in this band. Only class codes read them.

        Returns:
            The band's classes.

        Raises:
            ValueError: as :func:`classify_band` does.

        Examples:
            - Codes ignore the resolved ramp; graduated classes are sampled from it:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.raster_classes import BandClasses
                >>> band = np.array([1.0, 2.0, 4.0])
                >>> asked = {"k": 2, "cmap": None, "resolved_cmap": "viridis"}
                >>> BandClasses.planned(band, scheme="categorical", **asked).colors
                ('#1f77b4', '#ff7f0e', '#2ca02c')
                >>> BandClasses.planned(band, scheme="equal_interval", **asked).colors
                ('#440154', '#fde725')

                ```
            - The limits pin a named graduated scheme, and leave explicit edges alone:
                ```python
                >>> import numpy as np
                >>> from digitalearth.base.raster_classes import BandClasses
                >>> band = np.arange(10.0)
                >>> asked = {"k": 2, "cmap": "viridis", "resolved_cmap": "viridis", "limits": (0, 20)}
                >>> BandClasses.planned(band, scheme="equal_interval", **asked).edges
                (0.0, 10.0, 20.0)
                >>> BandClasses.planned(band, scheme=[0, 5, 9], **asked).edges
                (0.0, 5.0, 9.0)

                ```
        """
        palette = cmap if asks_categorical(scheme) else resolved_cmap
        return classify_band(
            values, scheme, k, palette, categories=categories, clip=limits
        )


def is_categorical(scheme: Any) -> bool:
    """Whether a `scheme` is `"categorical"`: one colour for each distinct value of a column.

    Only the word itself is, in any case. The name of a land-cover map is not: a raster accepts one too, and asks
    :func:`asks_categorical` instead.

    Args:
        scheme: The caller's `scheme`: a name, a list of edges, or `None`.

    Returns:
        `True` for `"categorical"` in any case; `False` for every other name, an edge list and `None`.

    Examples:
        - The spelling is case-insensitive, and nothing but the word is categorical:
            ```python
            >>> from digitalearth.base.raster_classes import is_categorical
            >>> [is_categorical(scheme) for scheme in ("Categorical", "quantiles", [0, 1], None)]
            [True, False, False, False]

            ```
        - A land-cover map's name gives a raster one class per code, and is not the categorical scheme:
            ```python
            >>> from digitalearth.base.raster_classes import asks_categorical, is_categorical
            >>> is_categorical("corine"), asks_categorical("corine")
            (False, True)

            ```
    """
    return isinstance(scheme, str) and scheme.lower() == "categorical"


def asks_categorical(scheme: Any) -> bool:
    """Whether a raster's `scheme` asks for one class per code: `"categorical"`, or the name of a land-cover map.

    Args:
        scheme: The caller's `scheme` — a name, a list of edges, or `None`.

    Returns:
        `True` for `"categorical"` and for every name in
        :func:`~digitalearth.base.landcover.land_cover_names`, in any case; `False` for every other scheme, an edge
        list and `None`.

    Examples:
        - The spelling is case-insensitive, and an edge list is never categorical:
            ```python
            >>> from digitalearth.base.raster_classes import asks_categorical
            >>> asks_categorical("Categorical"), asks_categorical("quantiles"), asks_categorical([0, 1])
            (True, False, False)

            ```
    """
    return is_categorical(scheme) or land_cover(scheme) is not None


def recorded_scheme(scheme: Any) -> str | list[Any] | None:
    """Return a caller's `scheme` in the spelling a figure writes down.

    Args:
        scheme: The caller's `scheme`: a name, an iterable of class edges, or `None`.

    Returns:
        A name as it was given, its case included, and `None` as `None`; anything else as a new list. The edges are
        not sorted, and each keeps its own type.

    Raises:
        TypeError: when `scheme` is none of the three.

    Examples:
        - A name stays a name, and edges become a list whatever held them:
            ```python
            >>> from digitalearth.base.raster_classes import recorded_scheme
            >>> recorded_scheme("Quantiles"), recorded_scheme((0, 10, 25)), recorded_scheme(None)
            ('Quantiles', [0, 10, 25], None)

            ```
    """
    return scheme if scheme is None or isinstance(scheme, str) else list(scheme)


def raster_categories(values: Any, *, most: int = MAX_RASTER_CATEGORIES) -> list[int]:
    """Return a raster band's distinct integer class codes, refusing a band that is not nominal.

    Args:
        values: The band's cell values; ``NaN`` and masked cells are nodata and fall in no class.
        most: The most distinct codes to accept.

    Returns:
        The distinct codes, ascending, as ``int``.

    Raises:
        ValueError: when every cell is nodata, when a value is not a whole number (a magnitude, not a code),
            when there are more than `most` distinct codes, or when a code reaches
            ``2**52`` in magnitude, past which a float cannot place a class edge half a step from it.

    Examples:
        - Codes come back sorted and distinct; a NaN cell is no code:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import raster_categories
            >>> raster_categories(np.array([[3.0, 1.0], [np.nan, 3.0]]))
            [1, 3]

            ```
        - A fractional value is a magnitude, so the band is refused:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import raster_categories
            >>> raster_categories(np.array([0.5, 1.0]))  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: scheme='categorical' needs integer class codes ... such as 0.5; ...

            ```
        - A band of more distinct codes than a key can show is refused, pointing at a graduated scheme:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import raster_categories
            >>> raster_categories(np.arange(30))  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: scheme='categorical' draws one swatch per distinct code, and this band has 30 (at most 24); ...

            ```
    """
    valid = np.ma.compressed(np.ma.masked_invalid(np.ma.asarray(values, dtype=float)))
    if valid.size == 0:
        raise ValueError(
            "scheme='categorical' found no valid cells to classify: every cell is nodata"
        )
    codes = np.unique(valid)
    fractional = codes[codes != np.round(codes)]
    if fractional.size:
        raise ValueError(
            "scheme='categorical' needs integer class codes (land cover, zone ids), but this band holds "
            f"non-integer values such as {fractional[0]:g}; classify a continuous magnitude with a graduated "
            "scheme ('quantiles', 'equal_interval', ...) instead"
        )
    if codes.size > most:
        raise ValueError(
            f"scheme='categorical' draws one swatch per distinct code, and this band has {codes.size} "
            f"(at most {most}); classify it with a graduated scheme instead"
        )
    # Each class is bounded half a step either side of its code, in floats. From 2**52 on a float cannot hold
    # that half step (and from 2**53 not even adjacent codes), so edges would merge classes; refused instead.
    if np.abs(codes).max() >= _EXACT_CODE_LIMIT:
        raise ValueError(
            "scheme='categorical' bounds each class half a step either side of its code, which a float holds "
            f"only below 2**52 in magnitude; this band has a code of {codes[np.abs(codes).argmax()]:.0f}"
        )
    return [int(code) for code in codes]


def code_edges(codes: Sequence[int]) -> list[float]:
    """Return class edges that put each integer code in a class of its own.

    Half a step below the first code, midway between each pair of neighbours, and half a step above the last
    — so a gap in the codes (``1, 2, 5``) widens a class without letting it swallow a code.

    Args:
        codes: The distinct codes, ascending.

    Returns:
        ``len(codes) + 1`` ascending edges.

    Examples:
        - A gap widens the class beside it, and every code stays inside its own:
            ```python
            >>> from digitalearth.base.raster_classes import code_edges
            >>> code_edges([1, 2, 5])
            [0.5, 1.5, 3.5, 5.5]

            ```
        - A single code gets one class, a step wide:
            ```python
            >>> from digitalearth.base.raster_classes import code_edges
            >>> code_edges([7])
            [6.5, 7.5]

            ```
    """
    middles = [(low + high) / 2 for low, high in zip(codes[:-1], codes[1:])]
    return [codes[0] - 0.5, *middles, codes[-1] + 0.5]


def _is_code(category: Any) -> bool:
    """Whether a recorded category can be a raster cell's class code — a whole number, not a ``bool``.

    Args:
        category: One category of a recorded categorical scale.

    Returns:
        ``True`` for an integer, or a float holding a whole number; ``False`` for a name, a fraction or a
        ``bool`` (which Python counts as an integer, and which no raster band holds as a code).

    Examples:
        - Numbers that are whole are codes; names and fractions are not:
            ```python
            >>> from digitalearth.base.raster_classes import _is_code
            >>> [_is_code(value) for value in (3, 4.0, 2.5, "forest", True)]
            [True, True, False, False, False]

            ```
    """
    if isinstance(category, bool) or not isinstance(category, numbers.Real):
        return False
    return float(category).is_integer()


def codes_of(values: Any, scheme: Any) -> list[int]:
    """Return the class codes a band is keyed on, under a scheme that gives each code a class.

    Args:
        values: The band's cell values.
        scheme: `"categorical"`, or the name of a land-cover map. A map may have more codes than nameless ones may,
            because its key is one its readers know.

    Returns:
        The distinct codes, ascending.

    Raises:
        ValueError: as :func:`raster_categories` does.

    Examples:
        - A band with all 44 classes of a map is keyed by its name, and is too much for nameless codes:
            ```python
            >>> from digitalearth.base.landcover import land_cover
            >>> from digitalearth.base.raster_classes import codes_of
            >>> band = list(land_cover("corine").classes)
            >>> len(codes_of(band, "corine"))
            44
            >>> codes_of(band, "categorical")  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: ...

            ```
    """
    cover = land_cover(scheme)
    known = 0 if cover is None else len(cover.classes)
    return raster_categories(values, most=max(MAX_RASTER_CATEGORIES, known))


def _code_classes(codes: list[int], cover: LandCover | None, cmap: Any) -> BandClasses:
    """Colour one class per code.

    Args:
        codes: The codes, ascending.
        cover: The land-cover map the codes are from, which gives them their colours and names, or `None`.
        cmap: The caller's palette, which wins over the map's colours, or `None`.

    Returns:
        The classes.
    """
    if cover is not None and cmap is None:
        classes, colors = codes, list(cover.colors_of(codes))
    else:
        classes, colors = categorical_colors(codes, resolve_categorical_cmap(cmap))
    return BandClasses(
        Scale.categorical(classes, colors),
        tuple(code_edges(codes)),
        tuple(colors),
        () if cover is None else cover.labels_of(codes),
    )


def classify_band(
    values: Any,
    scheme: Any,
    k: Any,
    cmap: Any,
    categories: Any = None,
    *,
    clip: tuple[float | None, float | None] | None = None,
) -> BandClasses:
    """Cut a band into the classes ``scheme`` asks for, and colour each one.

    Args:
        values: The band's cell values; ``NaN`` and masked cells are nodata and are not classified.
        scheme: ``"categorical"`` for one class per integer code, the name of a land-cover map for its codes in its
            own colours (:func:`~digitalearth.base.landcover.land_cover_names`), a named graduated scheme
            (``"quantiles"``, ``"equal_interval"``, ``"fisher_jenks"``, …), or an explicit sequence of class
            edges, which is sorted and de-duplicated.
        k: The number of classes a named graduated scheme cuts; ignored by ``"categorical"`` and by explicit
            edges. ``None`` takes
            :data:`~digitalearth.base.spec.scale.DEFAULT_CLASS_COUNT`.
        cmap: The colours: a palette for codes (`None` takes the shared categorical default, and a land-cover map's
            own colours), or the
            colormap graduated classes are sampled from — a name, a ``Colormap`` or a list of colours
            (``None`` takes :data:`DEFAULT_CLASS_CMAP`).
        categories: Only for codes (``"categorical"`` or a land-cover map) — the class codes to key on,
            given outright instead of read from this band. A caller colouring several bands by one shared
            scale (a ``facet``) pools the codes over the stack and passes them here, so every band records
            the same categorical scale and the gap-filling codes get the same colour on each; ``None``
            (default) reads the codes from ``values`` (a single band classes itself).
        clip: An optional ``(vmin, vmax)`` window a **graduated** scheme is pinned to (#378): the classes
            span exactly the window, a cell outside it lands in an end class instead of stretching the
            classes, and the recorded scale's domain is the window — so two bands given the same window share
            one comparable scale. It applies only to a named graduated scheme — for ``"categorical"`` (codes,
            not a range) and for explicit edges (the list already is the domain) there is no window to pin, so
            it is left off and ``vmin``/``vmax`` act as the colour domain alone.

    Returns:
        The band's :class:`BandClasses`.

    Raises:
        ValueError: from :func:`raster_categories` for a band that is not nominal, or from
            :meth:`~digitalearth.base.spec.scale.Scale.breaks_of` for an unknown scheme, ``k < 1`` or a band
            with no valid cell.

    Examples:
        - A land-cover map's codes, in the colours it is published in:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import classify_band
            >>> classes = classify_band(np.array([[10, 80], [10, 50]]), "worldcover", None, None)
            >>> classes.labels, classes.colors
            (('Tree cover', 'Built-up', 'Permanent water bodies'), ('#006400', '#fa0000', '#0064c8'))

            ```
        - One class per code, coloured from the shared categorical palette:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import classify_band
            >>> classes = classify_band(np.array([[1, 5], [2, 1]]), "categorical", None, None)
            >>> list(classes.scale.categories), classes.edges
            ([1, 2, 5], (0.5, 1.5, 3.5, 5.5))

            ```
        - Explicit edges are sorted and de-duplicated:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import classify_band
            >>> classify_band(np.arange(25.0), [10, 0, 20, 10], None, "viridis").edges
            (0.0, 10.0, 20.0)

            ```
        - ``k=None`` cuts the default five classes, each sampled from the colormap:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import classify_band
            >>> classes = classify_band(np.arange(11.0), "equal_interval", None, "viridis")
            >>> classes.edges, len(classes.colors)
            ((0.0, 2.0, 4.0, 6.0, 8.0, 10.0), 5)

            ```
        - A class count below one is refused:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import classify_band
            >>> classify_band(np.arange(10.0), "quantiles", 0, "viridis")
            Traceback (most recent call last):
                ...
            ValueError: scheme='quantiles' with k=0 cannot classify this data: `k` must be >= 1, got 0.

            ```
    """
    if asks_categorical(scheme):
        codes = codes_of(values, scheme) if categories is None else list(categories)
        return _code_classes(codes, land_cover(scheme), cmap)
    # The clip window pins a *graduated* scheme's classes to span it exactly. An explicit edge list already
    # fixes the domain, so the window has nothing to pin and is left off — `vmin`/`vmax` there are the colour
    # domain, not a window, which is why a `facet` pooling edges passes them without conflict.
    window = clip if isinstance(scheme, str) else None
    count = DEFAULT_CLASS_COUNT if k is None else k
    if window is None:
        # `breaks_of` does not drop non-finite cells (the clip path does), so compact here for the plain path.
        valid = np.ma.compressed(
            np.ma.masked_invalid(np.ma.asarray(values, dtype=float))
        )
        edges = Scale.breaks_of(valid, scheme, count)
    else:
        # `breaks_of(clip=...)` compacts and clamps in one pass, so hand it the raw values — compacting here
        # too would be a second full pass over the band for no gain.
        edges = Scale.breaks_of(values, scheme, count, clip=window)
    scale = Scale(edges[0], edges[-1], scheme=edges, breaks=edges)
    colors = sample_cmap(DEFAULT_CLASS_CMAP if cmap is None else cmap, len(edges) - 1)
    return BandClasses(scale, edges, tuple(colors))


def classes_of(scale: Scale | None, cmap: Any) -> BandClasses | None:
    """Recover a band's classes from the colour scale a figure recorded, without reading the band again.

    This is how a classified raster one tier described draws on another: the classes travel in the layer's
    colour encoding, and each tier colours them the same way :func:`classify_band` would.

    Args:
        scale: The layer's recorded colour scale, or ``None``.
        cmap: The colormap graduated classes are sampled from; unused for a categorical scale, which carries
            its own colours.

    Returns:
        The :class:`BandClasses`, or ``None`` for a continuous scale or none at all — the band is then drawn
        along a ramp, as it always was.

    Examples:
        - A recorded categorical scale gives back its codes' classes and colours:
            ```python
            >>> from digitalearth.base.raster_classes import classes_of
            >>> from digitalearth.base.spec import Scale
            >>> classes = classes_of(Scale.categorical([1, 4], ["#111111", "#222222"]), None)
            >>> classes.edges, classes.colors
            ((0.5, 2.5, 4.5), ('#111111', '#222222'))

            ```
        - A continuous scale has no classes:
            ```python
            >>> from digitalearth.base.raster_classes import classes_of
            >>> from digitalearth.base.spec import Scale
            >>> classes_of(Scale.from_limits(0.0, 1.0), "viridis") is None
            True

            ```
        - A recorded graduated scale gives back its edges, recoloured from `cmap` as the classifier did:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import classes_of, classify_band
            >>> recorded = classify_band(np.arange(10.0), "equal_interval", 3, "viridis").scale
            >>> classes = classes_of(recorded, "viridis")
            >>> classes.edges, classes.colors
            ((0.0, 3.0, 6.0, 9.0), ('#440154', '#21918c', '#fde725'))

            ```
        - Categories named by text are no cell's code, so they give no classes:
            ```python
            >>> from digitalearth.base.raster_classes import classes_of
            >>> from digitalearth.base.spec import Scale
            >>> classes_of(Scale.categorical(["forest", "water"], ["#111111", "#222222"]), None) is None
            True

            ```
    """
    if scale is None:
        return None
    if scale.is_categorical:
        if not all(_is_code(category) for category in scale.categories):
            # A raster cell holds a number, so categories named by anything else — "forest", "water" — have
            # no cells to colour; the band is drawn along its ramp, as a scale it cannot classify by.
            return None
        pairs = sorted(
            (int(code), str(scale.color_for(code))) for code in scale.categories
        )
        codes = [code for code, _ in pairs]
        return BandClasses(
            scale, tuple(code_edges(codes)), tuple(color for _, color in pairs)
        )
    if scale.is_classified:
        edges = tuple(float(edge) for edge in scale.breaks)
        colors = sample_cmap(
            DEFAULT_CLASS_CMAP if cmap is None else cmap, len(edges) - 1
        )
        return BandClasses(scale, edges, tuple(colors))
    return None


def check_color_count(colors: Sized, classes: int, *, prefix: str) -> None:
    """Refuse a list of colours that does not hold exactly one for each class.

    :func:`~digitalearth.base.symbology.sample_cmap` samples a colormap's name to fit, and returns a list as it is,
    whatever its length. A list that is too short would leave several classes in one colour.

    Args:
        colors: The colours the classes are painted with, in class order.
        classes: How many classes there are.
        prefix: What the message opens with, before the colon: what could not be classified, in the caller's words.

    Raises:
        ValueError: when the two counts differ.

    Examples:
        - One colour per class passes, and the check returns nothing:
            ```python
            >>> from digitalearth.base.raster_classes import check_color_count
            >>> check_color_count(["#ff0000", "#00ff00"], 2, prefix="cannot classify column 'pop'")

            ```
        - Two colours for three classes are refused, in the caller's words:
            ```python
            >>> from digitalearth.base.raster_classes import check_color_count
            >>> try:
            ...     check_color_count(["#ff0000", "#00ff00"], 3, prefix="cannot classify column 'pop'")
            ... except ValueError as error:
            ...     print(str(error).split(";")[0])
            cannot classify column 'pop': cmap has 2 colours for 3 classes

            ```
    """
    if len(colors) != classes:
        raise ValueError(
            f"{prefix}: cmap has {len(colors)} colours for {classes} classes; pass one colour per class, or a "
            "colormap name to sample"
        )


def class_index(values: Any, edges: Sequence[float]) -> np.ndarray:
    """Return the class each cell falls in, ``-1`` for a cell with no value.

    A cell below the first edge takes the first class and one above the last takes the last — the end
    colours, as matplotlib's ``BoundaryNorm`` gives the static tier — so the tiers agree on cells an explicit
    list of edges does not reach.

    Args:
        values: The band's cell values; ``NaN`` and masked cells are nodata.
        edges: The ascending class edges.

    Returns:
        An ``int`` array shaped like `values`.

    Examples:
        - Each cell lands in its class; out-of-range cells take the end classes, and NaN none:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import class_index
            >>> class_index(np.array([-5.0, 0.5, 1.5, 9.0, np.nan]), [0.0, 1.0, 2.0])
            array([ 0,  0,  1,  1, -1])

            ```
        - A masked cell is nodata too, whatever value sits under the mask:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.raster_classes import class_index
            >>> class_index(np.ma.masked_array([1.0, 2.0], mask=[True, False]), [0.0, 1.5, 3.0])
            array([-1,  1])

            ```
    """
    array = np.ma.masked_invalid(np.ma.asarray(values, dtype=float))
    data = array.filled(np.nan)
    classes = len(edges) - 1
    index = np.clip(
        np.searchsorted(np.asarray(edges[1:-1]), data, side="right"), 0, classes - 1
    )
    return np.where(np.isfinite(data), index, -1)
