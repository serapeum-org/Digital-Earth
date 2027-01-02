"""ProjectionMixin — extent/domain, the globe projection frame, and render/save/show hooks.

Sets the axes extent from a bbox or named domain, builds and caches the projection boundary/graticule for a
globe map, draws that graticule (with its degree labels) on a flat map, and overrides ``save``/``show`` to
apply the frame before output.
"""

import os
import warnings
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from dataclasses import replace as with_fields
from math import isfinite
from pathlib import Path
from typing import (
    TYPE_CHECKING,
    Any,
    NamedTuple,
    Optional,
    Self,
    Union,
)

import numpy as np
from cleopatra.basemap.projection import apply_projection_frame
from cleopatra.styling.graticule import LonLatFormatter
from matplotlib.collections import LineCollection
from matplotlib.image import AxesImage
from matplotlib.text import Text
from matplotlib.transforms import Bbox
from pyramids.base.crs import reproject_coordinates

from digitalearth.base.crs import clamp_bounds_to_web_mercator, is_web_mercator
from digitalearth.base.domains import DomainLike, resolve_domain
from digitalearth.base.spec import Bounds, LayerSpec, Symbology, Viewport
from digitalearth.base.spec.bounds import same_crs
from digitalearth.static.core.scene import LayerRecord, drawing_style
from digitalearth.static.render.renderer import DrawnLayer, artists_added
from digitalearth.static.view import projections

#: The meridian and parallel spacing a graticule is drawn at when the caller names neither, in degrees —
#: the same default the interactive and web tiers take (#263). The two arguments default to ``None`` rather
#: than to this so that a step the caller wrote can be told from one they did not, which is what lets
#: :meth:`ProjectionMixin.graticule` say when ``spacing=`` has just discarded one (review R2-L3).
DEFAULT_GRATICULE_STEP: float = 30.0

#: The most gridlines a graticule may draw along one axis. The count is ``~span/step`` —
#: :func:`digitalearth.static.view.projections.graticule` cuts its lines to the view's ``window`` since #393, so
#: ``span`` is the degrees that window covers: the whole world (``360`` of longitude, ``180`` of latitude)
#: for an unframed or global view, and the framed region otherwise. A vanishing step draws millions of lines
#: and the call never returns rather than drawing or refusing (the R2-L4 follow-up: a step that is finite,
#: positive and so clears every other guard, yet ``spacing=1e-4`` builds ~5.4M lines across the world and
#: ran past two minutes). Each line is a 200-point pyramids reprojection at ~0.6 ms, so this ceiling holds
#: the build near a second where the unbounded one hung. It is far above any readable grid — a 30° world
#: grid is 13 meridians, and even a 1° one is 361 — so no step a caller would actually want comes near it.
#:
#: Because the count now depends on the view, a step cheap on a small view is ruinous once the view is
#: enlarged, so the ceiling is enforced wherever the lines are generated — :meth:`_Graticule.__init__`, which
#: every draw passes through — and not only at the :meth:`ProjectionMixin.graticule` entry (review H1). The
#: clipping that makes a fine step cheap on a small view lives in
#: :func:`~digitalearth.static.view.projections.graticule` (and pyramids beneath it); the refusal that bounds it
#: is :func:`_checked_step`.
MAX_GRATICULE_LINES: int = 2000

#: How a flat map's grid looks when the caller asks for nothing else, in the **plural** keys a
#: ``LineCollection`` takes. Deliberately quiet: a graticule is a reference the reader consults, not a layer
#: they look at, and cleopatra's ``apply_projection_frame`` draws the globe's own grid in the same register.
_GRATICULE_STYLE: dict[str, Any] = {
    "colors": "gray",
    "linewidths": 0.5,
    "linestyles": ":",
}

#: How a degree label looks. Small and grey for the same reason the lines are.
_GRATICULE_LABEL_STYLE: dict[str, Any] = {"fontsize": 8, "color": "gray"}

#: The lon/lat window degree labels are placed in when nothing has framed the axes — the span the lines
#: themselves cover (:func:`digitalearth.static.view.projections.graticule` runs its meridians from -89.5 to
#: 89.5), so a label sits at the end of its own line rather than past it.
_LABEL_WORLD_WINDOW: tuple[float, float, float, float] = (-180.0, -89.5, 180.0, 89.5)

#: How far into the window a label sits, as a fraction of the window's own span, measured from the lower
#: edge for a meridian and the left edge for a parallel. Non-zero so the text is inside the axes rather
#: than straddling its edge, and small enough to read as "at the edge".
_LABEL_INSET: float = 0.02

#: Samples per side of the grid the view's own lon/lat window is read from. A 5x5 grid over the *interior*
#: rather than the border, because an oblique projection can place the extreme longitude of a rectangle
#: inside it rather than on an edge.
_WINDOW_SAMPLES: int = 5

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.static.builders.base import GeoLayerBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


def _padded(box: Bounds, fraction: float) -> Bounds:
    """Return `box` grown by `fraction` of its own span, or `box` itself for no padding.

    One line, and a named one, because every spelling of :meth:`ProjectionMixin.set_bounds` has to pad the
    same way and a ``0.0`` must be a no-op rather than a rebuild.

    Args:
        box: The rectangle to grow.
        fraction: How much to grow it by, as a proportion of its width and height.

    Returns:
        The padded rectangle.

    Raises:
        ValueError: from :meth:`~digitalearth.base.spec.bounds.Bounds.padded`, for a fraction below ``-0.5``.
    """
    return box if not fraction else box.padded(fraction)


def _from_image(artist: Any, _axes: Any) -> tuple[float, float, float, float]:
    """Return an image artist's extent, as ``(xmin, ymin, xmax, ymax)``.

    Args:
        artist: An ``AxesImage`` or anything else answering ``get_extent()``.
        _axes: Unused — an image states its extent in data coordinates already.

    Returns:
        The rectangle it covers. ``get_extent`` answers in matplotlib's ``(left, right, bottom, top)``, which
        runs backwards for a flipped image, so the pairs are ordered here.
    """
    left, right, bottom, top = artist.get_extent()
    return min(left, right), min(bottom, top), max(left, right), max(bottom, top)


def _from_collection(artist: Any, axes: Any) -> tuple[float, float, float, float]:
    """Return a collection's data limits, as ``(xmin, ymin, xmax, ymax)``.

    Args:
        artist: A ``Collection`` — a scatter's paths, a mesh, a set of polygons.
        axes: The axes whose ``transData`` the limits are wanted in.

    Returns:
        The rectangle it covers. A collection with no paths answers a null box, whose edges are infinite and
        which :func:`_artist_extent` therefore drops.
    """
    xmin, ymin, xmax, ymax = artist.get_datalim(axes.transData).extents
    return float(xmin), float(ymin), float(xmax), float(ymax)


def _from_line(artist: Any, _axes: Any) -> tuple[float, float, float, float] | None:
    """Return a line artist's vertex extent, as ``(xmin, ymin, xmax, ymax)``.

    Args:
        artist: A ``Line2D`` or anything else answering ``get_xydata()``.
        _axes: Unused — the vertices are in data coordinates.

    Returns:
        The rectangle its vertices span, or ``None`` for a line with no vertices.
    """
    data = artist.get_xydata()
    if data is None or len(data) == 0:
        return None
    xs, ys = data[:, 0], data[:, 1]
    return float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())


def _from_point(artist: Any, _axes: Any) -> tuple[float, float, float, float]:
    """Return a positioned artist's location as a zero-size rectangle.

    Args:
        artist: A ``Text`` or anything else answering ``get_position()``.
        _axes: Unused — the position is in data coordinates.

    Returns:
        ``(x, y, x, y)``. A label covers a point rather than an area, and a union with one still moves the
        frame to include it.
    """
    x, y = artist.get_position()
    return float(x), float(y), float(x), float(y)


#: How to read a data extent off an artist, in the order the readers are tried: the first whose method the
#: artist answers to wins. Written as a table rather than as a chain of ``isinstance`` checks because what
#: matters is the *question the artist answers*, not which matplotlib class it is — a third-party artist a
#: ``custom:matplotlib`` layer holds answers the same questions without inheriting from any of them.
_EXTENT_READERS: tuple[tuple[str, Any], ...] = (
    ("get_extent", _from_image),
    ("get_datalim", _from_collection),
    ("get_xydata", _from_line),
    ("get_position", _from_point),
)


def _artist_extent(artist: Any, axes: Any) -> tuple[float, float, float, float] | None:
    """Return the region one artist covers, as ``(xmin, ymin, xmax, ymax)`` in data coordinates.

    Args:
        artist: The matplotlib artist to measure.
        axes: The axes it was drawn on, for the readers that need its ``transData``.

    Returns:
        The rectangle, or ``None`` for an artist that states no extent and for one whose extent is not finite
        — an empty collection answers an infinite null box, and a frame cannot be set from that.
    """
    for name, read in _EXTENT_READERS:
        if not callable(getattr(artist, name, None)):
            continue
        covered = read(artist, axes)
        if covered is None or not all(isfinite(edge) for edge in covered):
            return None
        return covered
    return None


def _drawn_extent(
    artists: Sequence[Any], axes: Any
) -> tuple[float, float, float, float] | None:
    """Return the region one layer's artists cover together.

    Args:
        artists: Every artist the layer owns.
        axes: The axes they were drawn on.

    Returns:
        The enclosing rectangle as ``(xmin, ymin, xmax, ymax)``, or ``None`` when none of them stated one —
        which is one layer having no extent to give rather than an error.
    """
    boxes = [
        covered
        for covered in (_artist_extent(artist, axes) for artist in artists)
        if covered is not None
    ]
    if not boxes:
        return None
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


class _Frame(NamedTuple):
    """The rectangle one :meth:`ProjectionMixin.set_bounds` call settles on, and which way its axes run.

    Three spellings arrive at that method — a `Bounds` in any CRS, a bare ``(west, south, east, north)``
    sequence, and the ``None`` that fits the data — and exactly two things are done with whichever one came:
    the axes limits are set from it, and the rectangle the axes is then left holding is recorded as the region
    the view reports. A rectangle alone cannot carry both, because the sequence form may legitimately run
    backwards to invert an axis and a `Bounds` refuses corners the wrong way round. So the direction travels
    beside the rectangle rather than inside it.

    Attributes:
        box: The region, always corners-in-order, in the display CRS.
        flip_x: Whether the x axis runs from high to low.
        flip_y: Whether the y axis runs from high to low.
    """

    box: Bounds
    flip_x: bool = False
    flip_y: bool = False

    def limits(self) -> tuple[float, float, float, float]:
        """Return the axes limits this frame sets, in matplotlib's own order.

        Returns:
            ``(xmin, xmax, ymin, ymax)``, with either pair swapped for an inverted axis.
        """
        xmin, xmax, ymin, ymax = self.box.as_mpl()
        if self.flip_x:
            xmin, xmax = xmax, xmin
        if self.flip_y:
            ymin, ymax = ymax, ymin
        return xmin, xmax, ymin, ymax


#: The axes limits matplotlib starts an unused axes at, read here as "nothing has framed this view yet".
#: :data:`digitalearth.static.builders.decoration._UNFRAMED_LIMITS` is the same pair for the same reason — a
#: replayed basemap meets the same unframed axes — and the two are spelled where they are read because
#: neither mixin imports the other.
_UNFRAMED_LIMITS: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 1.0)


@dataclass(frozen=True)
class _DegreeAxis:
    """One of the two directions a graticule runs in: the meridians, or the parallels.

    The pair of them (:data:`_MERIDIANS` and :data:`_PARALLELS`) is everything that differs between
    labelling a meridian and labelling a parallel — how far from zero its lines exist, the two hemisphere
    letters, where a label hangs, and which half of a lon/lat pair its degree is. Holding that as a value
    with its own behaviour is what keeps :class:`_Graticule` from asking "is this a meridian?" twice in
    every method.

    Attributes:
        limit: How far from zero this axis has lines at all, in degrees — ``180`` for meridians, ``90`` for
            parallels.
        positive: Hemisphere letter for the positive side (``"E"`` / ``"N"``).
        negative: Hemisphere letter for the negative side (``"W"`` / ``"S"``).
        ha: Horizontal alignment of a label on one of its lines.
        va: Vertical alignment of one.
        along_longitude: Whether this axis's own degree is the **longitude** of a label's anchor, which is
            true of a meridian (it runs along one longitude) and false of a parallel.

    Examples:
        - The two directions differ in how far they reach, which letters they use and where a label hangs
          — everything :class:`_Graticule` would otherwise ask "is this a meridian?" to find out:
            ```python
            >>> from digitalearth.static.builders.projection import _MERIDIANS, _PARALLELS
            >>> (_MERIDIANS.limit, _MERIDIANS.positive, _MERIDIANS.negative, _MERIDIANS.va)
            (180.0, 'E', 'W', 'bottom')
            >>> (_PARALLELS.limit, _PARALLELS.positive, _PARALLELS.negative, _PARALLELS.ha)
            (90.0, 'N', 'S', 'left')

            ```
        - So the same degree is read as a longitude on one and a latitude on the other:
            ```python
            >>> from digitalearth.static.builders.projection import _MERIDIANS, _PARALLELS
            >>> [line.text for line in _MERIDIANS.lines_within(45.0, -50.0, 50.0)]
            ['45°W', '0°', '45°E']
            >>> [line.text for line in _PARALLELS.lines_within(45.0, -50.0, 50.0)]
            ['45°S', '0°', '45°N']

            ```
    """

    limit: float
    positive: str
    negative: str
    ha: str
    va: str
    along_longitude: bool

    def lines_within(self, step: float, low: float, high: float) -> list["_GridLine"]:
        """Return this axis's lines inside ``[low, high]``, in ascending order.

        Anchored on zero rather than on ``low``, so the equator and the prime meridian are always among
        the lines — stepping up from an arbitrary edge misses them at any spacing that does not divide it.

        Args:
            step: Spacing between lines, in degrees; positive.
            low: Lower edge of the window to keep, in degrees.
            high: Upper edge of the window to keep.

        Returns:
            One :class:`_GridLine` per line the window holds; empty when it holds none.

        Examples:
            - A window 5 degrees clear of the next line either way holds three meridians:
                ```python
                >>> from digitalearth.static.builders.projection import _MERIDIANS
                >>> [line.text for line in _MERIDIANS.lines_within(30.0, -35.0, 35.0)]
                ['30°W', '0°', '30°E']

                ```
            - Nothing past ``limit`` is ever a line, however wide the window:
                ```python
                >>> from digitalearth.static.builders.projection import _PARALLELS
                >>> [line.value for line in _PARALLELS.lines_within(60.0, -400.0, 400.0)]
                [-60.0, 0.0, 60.0]

                ```
        """
        reach = int(self.limit // step)
        return [
            _GridLine(index, index * step, self)
            for index in range(-reach, reach + 1)
            if low <= index * step <= high
        ]

    def anchor(self, value: float, across: float) -> tuple[float, float]:
        """Return the ``(lon, lat)`` a label sits at, from the line's degree and the across-line one.

        Args:
            value: The line's own degree.
            across: Where along the line the label goes, in the other coordinate.

        Returns:
            The anchor as a lon/lat pair, the right way round for this axis.

        Examples:
            - A meridian's degree is the longitude of its anchor, and a parallel's the latitude:
                ```python
                >>> from digitalearth.static.builders.projection import _MERIDIANS, _PARALLELS
                >>> (_MERIDIANS.anchor(30.0, -80.0), _PARALLELS.anchor(30.0, -80.0))
                ((30.0, -80.0), (-80.0, 30.0))

                ```
        """
        return (value, across) if self.along_longitude else (across, value)


#: The meridians of a graticule. A label on one hangs centred under it, so it reads as that meridian's
#: degree rather than as the nearest parallel's.
_MERIDIANS = _DegreeAxis(180.0, "E", "W", "center", "bottom", True)

#: The parallels. A label on one hangs to the right of its anchor, centred on the line.
_PARALLELS = _DegreeAxis(90.0, "N", "S", "left", "center", False)


class _GridLine(NamedTuple):
    """One meridian or parallel, named by the step index it sits at rather than by its degree.

    The index is carried beside the value because every question asked of a line — which hemisphere is it
    in, is it the zero line — is a question about *which* line it is, and asking that of a float would be
    an equality test on a computed product.

    Attributes:
        steps: Step count from the equator / prime meridian; its sign is the hemisphere. Named ``steps``
            and not ``index`` because a :class:`~typing.NamedTuple` already answers to ``index`` —
            ``tuple.index`` — and a field of that name shadows the method.
        value: The line's degree.
        axis: Which direction it runs in.
    """

    steps: int
    value: float
    axis: _DegreeAxis

    @property
    def hemisphere(self) -> str:
        """The hemisphere letter this line is in, or ``""`` for one that is in neither.

        Returns:
            The letter, empty for the zero line — the equator and the prime meridian belong to no
            hemisphere — and empty for the antimeridian, which is the same line from either side.

        Examples:
            - East, nowhere, and west:
                ```python
                >>> from digitalearth.static.builders.projection import _MERIDIANS, _GridLine
                >>> [
                ...     _GridLine(steps, steps * 30.0, _MERIDIANS).hemisphere
                ...     for steps in (2, 0, -2, -6)
                ... ]
                ['E', '', 'W', '']

                ```
        """
        if self.steps == 0 or abs(self.value) >= self.axis.limit:
            return ""
        return self.axis.positive if self.steps > 0 else self.axis.negative

    @property
    def text(self) -> str:
        """The degree label this line carries, e.g. ``"30°E"``.

        The format is the web tier's own (``digitalearth.web.decoration.decoration._graticule_line``), to the
        character: both build the label as `f"{abs(value):g}°{suffix}"`, so the same degree reads the same
        way on both tiers — with one exception, which is the *suffix* rather than the format. This tier
        empties the hemisphere at the antimeridian as well as at zero (the same line from either side), so
        a 30-degree grid labels it `'180°'`; the web tier draws only the western copy of that meridian and
        letters it from its step index, so the same grid labels it `'180°W'` there (measured on both).

        Returns:
            The degree with no trailing zeros, a degree sign, and the hemisphere letter where there is one.

        Examples:
            - A whole degree, a fractional one, and the prime meridian:
                ```python
                >>> from digitalearth.static.builders.projection import _MERIDIANS, _PARALLELS, _GridLine
                >>> (
                ...     _GridLine(1, 30.0, _MERIDIANS).text,
                ...     _GridLine(-1, -7.5, _PARALLELS).text,
                ...     _GridLine(0, 0.0, _MERIDIANS).text,
                ... )
                ('30°E', '7.5°S', '0°')

                ```
        """
        return f"{abs(self.value):g}°{self.hemisphere}"


class _DegreeLabel(NamedTuple):
    """One degree label, placed: where it goes in the display CRS, what it reads, and how it hangs.

    Placed before anything reaches the axes and drawn afterwards, because placing a label can *fail* — a
    projection need not have a finite image of the point one is anchored at — and a drawer that has already
    added artists when it finds that out is a drawer that has to take them off again.

    Attributes:
        x: Position in the display CRS.
        y: Position in the display CRS.
        line: The meridian or parallel it labels, which is what it reads and how it hangs.
        style: `"decimal"` for the tier's own `30°E` spelling, or `"dms"` for degrees/minutes/seconds
            through cleopatra's :class:`~cleopatra.styling.graticule.LonLatFormatter`.
        rotate: Degrees to rotate the label text, or `None` to leave it horizontal.
    """

    x: float
    y: float
    line: _GridLine
    style: str = "decimal"
    rotate: float | None = None

    def _text(self) -> str:
        """The label string in the requested style.

        Returns:
            The degree in `"decimal"` (the tier's own `f"{abs(value):g}°{suffix}"`, matching the web
            tier) or, for `"dms"`, degrees/minutes/seconds with a hemisphere suffix from cleopatra's
            :class:`~cleopatra.styling.graticule.LonLatFormatter`.
        """
        if self.style == "dms":
            axis = "lon" if self.line.axis.along_longitude else "lat"
            return LonLatFormatter(axis, style="dms")(self.line.value)
        return self.line.text

    def draw(self, axes: Any) -> Text:
        """Put this label on an axes.

        Args:
            axes: The axes to draw on.

        Returns:
            The :class:`~matplotlib.text.Text` it added, which the layer then owns — so hiding or removing
            the graticule reaches its degrees as well as its lines.
        """
        extra = {} if self.rotate is None else {"rotation": self.rotate}
        return axes.text(
            self.x,
            self.y,
            self._text(),
            ha=self.line.axis.ha,
            va=self.line.axis.va,
            **extra,
            **_GRATICULE_LABEL_STYLE,
        )


class _Graticule:
    """The grid one described graticule layer asks for, and how it goes on the axes.

    Built per draw from the scene and the layer's description and thrown away after, so it holds no state
    the map carries between draws — the one thing that outlives it is the projected lines, which the map
    keeps because a globe's projection frame draws them later.

    Two frames, two ways of putting the one grid on the axes:

    - a **globe** is clipped at its limb, and cleopatra's `apply_projection_frame` draws its grid after
      every data layer — so :meth:`draw` hands the lines over and leaves the axes alone;
    - a **flat** map has no such pass, so :meth:`draw` puts the grid on now, as one `LineCollection`
      plus one :class:`~matplotlib.text.Text` per labelled line — and a labelled one is built again by
      :meth:`ProjectionMixin.set_bounds`, the framing funnel, because :meth:`labels` places a degree in
      the view it is read off and a flat map would otherwise keep the degrees of a view it has left
      (review R2-M2).

    Until #221 the flat map had no pass at all: the lines were computed, stored, and nothing ever read
    them, so `Map(crs=4326).graticule()` — the default frame — registered a layer and drew nothing while
    the figure described the layer as drawn.

    Examples:
        - The grid a framed flat map asks for: since #393 the lines are cut to the view (nine here, not the
          world's eighteen), and the labels are the degrees the *view* holds:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static import Map
            >>> from digitalearth.static.builders.projection import _Graticule
            >>> m = Map(crs=4326)
            >>> _ = m.set_bounds([-35.0, -5.0, 35.0, 65.0])
            >>> grid = _Graticule(m, {"lon_step": 30.0, "lat_step": 30.0, "labels": True})
            >>> len(grid.lines), tuple(round(v, 1) for v in grid.window())
            (9, (-35.0, -5.0, 35.0, 65.0))
            >>> [label.line.text for label in grid.labels()]
            ['30°W', '0°', '30°E', '0°', '30°N', '60°N']
            >>> m.close()

            ```
        - On a globe the same spacing gives the same lines, and the window falls back to the span the
          lines themselves cover, because nothing has framed the axes:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> from digitalearth.static import Map
            >>> from digitalearth.static.builders.projection import _Graticule
            >>> globe = Map(crs=4326, globe=True)
            >>> grid = _Graticule(globe, {"lon_step": 30.0, "lat_step": 30.0, "labels": False})
            >>> len(grid.lines), grid.window()
            (18, (-180.0, -89.5, 180.0, 89.5))
            >>> globe.close()

            ```
    """

    def __init__(self, scene: Any, props: Mapping[str, Any]) -> None:
        """Compute the grid a description asks for.

        Args:
            scene: The map being drawn on.
            props: The layer's symbology props, as :meth:`_GraticuleSteps.symbology` wrote them —
                ``lon_step``, ``lat_step`` and ``labels``. A figure stored before the labels existed
                carries no ``labels`` key and is read as asking for them, which is this tier's default.

        Raises:
            ValueError: from :func:`_checked_step`, when the stored step would draw more than
                :data:`MAX_GRATICULE_LINES` lines across the span the view covers (review H1). This is the
                budget the ``graticule()`` entry applies, applied again here because #393 made the count
                view-dependent: a step legal on a small view is ruinous once a later framing call enlarges
                the view, and this choke point is the one place every re-cut passes through. Raised before a
                line is projected, so a refused reframe leaves the grid the map is still drawing untouched.
            ZeroDivisionError: from the projection, for a step of zero. Raised here, before anything is
                drawn or recorded, which is what lets a refused *replacement* leave the grid the map is
                still drawing exactly as it was (round 2, M1). Not reachable through
                :meth:`ProjectionMixin.graticule` any more: :func:`_checked_step` refuses such a step by
                the keyword that carried it before the layer is described (review R2-L4), so this is what
                a caller building the grid by hand still gets.
        """
        self._scene = scene
        self._lon_step = props["lon_step"]
        self._lat_step = props["lat_step"]
        self._labelled = bool(props.get("labels", True))
        # A figure stored before these existed carries neither key and reads as the tier's own decimal,
        # un-rotated labels — the behaviour before PAR-D1.
        self._label_style = props.get("label_style", "decimal")
        self._rotate = props.get("rotate")
        window = None if scene.globe else self.window()
        # The line-count budget is enforced **here**, at the one place every draw of a graticule generates
        # its lines — the `graticule()` entry, a reframe's re-cut (`_relabel_graticule`), an animation frame,
        # a figure drawn by hand. #393 made the count view-dependent, so a step legal on a small view
        # (`spacing=0.1` draws ~20 lines on a 2-degree view) regenerates thousands once the view is enlarged;
        # checking only at the entry point let a later `set_global()`/`set_domain()` re-cut the stored step
        # against the whole world with no ceiling, rebuilding the unbounded grid the R2-L4 budget exists to
        # refuse and hanging the process (review H1). `_checked_step` refuses by the keyword that carried the
        # step, against the span the lines will actually cover — the world for a globe or an unframed view,
        # the framed region otherwise. The stored steps are always finite and positive (they passed this on
        # the way in), so only the budget can trip here, and it trips before a single line is projected.
        lon_span, lat_span = _window_spans(window)
        _checked_step("lon_step", self._lon_step, span=lon_span)
        _checked_step("lat_step", self._lat_step, span=lat_span)
        #: The projected polylines, meridians then parallels, split at the projection limb — cut to the view
        #: the axes holds (a globe draws its whole grid and clips at the limb instead, so it is unframed
        #: here). ``window()`` is ``None`` only when the display CRS can place no sample of the view, where
        #: the whole-world grid is the honest fallback; an unframed axes windows to the whole world anyway.
        self.lines: list[Any] = projections.graticule(
            scene.crs,
            lon_step=self._lon_step,
            lat_step=self._lat_step,
            window=window,
        )

    def draw(self, layer: LayerSpec) -> DrawnLayer:
        """Put this grid where its frame draws it, and say what it left behind.

        Args:
            layer: The layer being drawn, for its style and for the id its previous drawing is under.

        Returns:
            A :class:`~digitalearth.static.render.renderer.DrawnLayer` whose ``artist`` is the projected lines —
            this builder's own value, the same on both frames — and whose ``artists`` are what is on the
            axes to hide and remove: the collection and its labels on a flat map, and **nothing yet** on a
            globe, where :meth:`ProjectionMixin._apply_frame` attaches them when the frame goes on.

        Warns:
            UserWarning: from :meth:`labels`, naming any degree this frame cannot place.
        """
        if self._scene.globe:
            self._scene._graticule_lines = self.lines
            return DrawnLayer(artist=self.lines)
        # Everything that can raise or warn runs before the first artist reaches the axes: the style the
        # description carries, and the label placement, which refuses rather than drawing half a grid.
        style = {**_GRATICULE_STYLE, **drawing_style(self._scene, layer)}
        labels = self.labels() if self._labelled else ()
        self._scene._graticule_lines = self.lines
        return self._on_flat_axes(layer, style, labels)

    def labels(self) -> tuple[_DegreeLabel, ...]:
        """Place a degree label on every line the view holds.

        **Where they go, and why there.** Each label sits on its own line, just inside the lower edge of
        the view for a meridian and just inside the left edge for a parallel (:data:`_LABEL_INSET` of the
        window's span). That is one anchor per line rather than a tick on an axis, which is what lets the
        same rule serve a projected frame: the anchor is a lon/lat point, projected through pyramids like
        everything else here, so on a curved graticule the label follows its own line instead of sitting
        where a straight axis would have put it. The whole set is projected in **one** call, because a
        per-label call costs more in PROJ overhead than the projection itself.

        Returns:
            One :class:`_DegreeLabel` per line that could be placed, meridians first — and so a count that
            moves with the view, which is why :meth:`ProjectionMixin.set_bounds` runs this again rather
            than leaving a grid labelled for a view the figure has left (review R2-M2).

        Warns:
            UserWarning: naming every degree the display CRS or the view would not take. A graticule that
                quietly came back with fewer labels than lines is the defect this row exists to end, so
                the one case left — a line the frame genuinely cannot label — states itself.
        """
        window = self.window()
        if window is None:
            warnings.warn(
                f"graticule() drew no degree labels: no sample of this view has a longitude/latitude in "
                f"{self._scene.crs!r}, so there is no window to place them in.",
                UserWarning,
            )
            return ()
        lon_min, lat_min, lon_max, lat_max = window
        across = {
            _MERIDIANS: lat_min + _LABEL_INSET * (lat_max - lat_min),
            _PARALLELS: lon_min + _LABEL_INSET * (lon_max - lon_min),
        }
        asked = _MERIDIANS.lines_within(
            self._lon_step, lon_min, lon_max
        ) + _PARALLELS.lines_within(self._lat_step, lat_min, lat_max)
        if not asked:
            return ()
        anchors = [line.axis.anchor(line.value, across[line.axis]) for line in asked]
        x, y = reproject_coordinates(
            [lon for lon, _ in anchors],
            [lat for _, lat in anchors],
            from_crs=4326,
            to_crs=self._scene.crs,
        )
        return self._placed(asked, np.asarray(x, float), np.asarray(y, float))

    def window(self) -> tuple[float, float, float, float] | None:
        """Return the lon/lat window the view covers (see :func:`_view_window`).

        What the labels are placed in, and — since #393 — what the lines are cut to: the degrees worth
        drawing are the ones the *view* holds. Delegates to the module-level :func:`_view_window`, which
        :meth:`ProjectionMixin.graticule` also reads to budget a step against the framed span rather than
        the world.

        Returns:
            ``(lon_min, lat_min, lon_max, lat_max)`` clipped to the span the lines cover;
            :data:`_LABEL_WORLD_WINDOW` when nothing has framed the axes yet; or ``None`` when no sample of
            the view has a lon/lat at all.
        """
        return _view_window(self._scene)

    def _placed(
        self, asked: list[_GridLine], x: np.ndarray, y: np.ndarray
    ) -> tuple[_DegreeLabel, ...]:
        """Keep the labels whose projected anchor the view can show, and name the ones it cannot.

        Split from :meth:`labels` because the two answer different questions: that one is *which degrees,
        and where in lon/lat*, this one is *which of them the display CRS and the axes will take*.

        Args:
            asked: The lines a label was placed for, in order.
            x: The projected x of each anchor, parallel to ``asked``; non-finite where the projection has
                no image of it.
            y: The projected y of each anchor.

        Returns:
            The labels that can be drawn, in the order they were asked for.

        Warns:
            UserWarning: naming the degrees that were dropped.
        """
        xmin, xmax = sorted(float(value) for value in self._scene.ax.get_xlim())
        ymin, ymax = sorted(float(value) for value in self._scene.ax.get_ylim())
        # An unframed axes is about to be autoscaled to the grid itself, so its limits say nothing about
        # what will be visible and a label is not dropped for falling outside the unit square.
        framed = (xmin, xmax, ymin, ymax) != _UNFRAMED_LIMITS
        placed: list[_DegreeLabel] = []
        dropped: list[str] = []
        for line, px, py in zip(asked, x, y):
            outside = framed and not (xmin <= px <= xmax and ymin <= py <= ymax)
            if not (isfinite(px) and isfinite(py)) or outside:
                dropped.append(line.text)
            else:
                placed.append(
                    _DegreeLabel(
                        float(px), float(py), line, self._label_style, self._rotate
                    )
                )
        if dropped:
            warnings.warn(
                f"graticule() could not place {len(dropped)} degree label(s): {', '.join(dropped)}. The "
                f"display CRS {self._scene.crs!r} gives their anchor no position inside the view the "
                "figure is framed on; frame the map on a region that holds them, or pass labels=False.",
                UserWarning,
            )
        return tuple(placed)

    def _on_flat_axes(
        self,
        layer: LayerSpec,
        style: dict[str, Any],
        labels: tuple[_DegreeLabel, ...],
    ) -> DrawnLayer:
        """Put the grid on a flat axes, replacing whatever this layer drew before.

        A flat map **replaces** its own previous drawing rather than adding a second one beside it:
        ``graticule()`` describes one layer however often it is called, and ``Renderer.draw_layer`` does
        not take a previous drawing off. The collection is reused where it can be — it is then still the
        artist the previous record names, so a draw refused further downstream (a key this tier cannot
        draw) rolls that record back onto an artist the axes is still holding — and rebuilt when it cannot,
        which is any drawing an ``ax.clear()`` between animation frames has already detached.

        Args:
            layer: The layer being drawn, for the id its previous drawing is recorded under.
            style: The collection's keywords.
            labels: The labels, already placed.

        Returns:
            The record of what is now on the axes.

        Note:
            The view is held across the draw (``_preserve_view``) because the grid spans the world whatever
            the map is looking at — the same guard every global decoration here takes. On an axes nothing
            has framed yet the block is free to set the extent, so a bare ``Map().graticule()`` ends up
            looking at the world the grid covers.
        """
        held = self._previous_artists(layer)
        reused = next(
            (artist for artist in held if isinstance(artist, LineCollection)), None
        )
        for artist in held:
            if isinstance(artist, Text):
                artist.remove()
        with self._scene._preserve_view():
            if reused is None:
                collection = LineCollection(self.lines, **style)
                self._scene.ax.add_collection(collection)
            else:
                collection = reused
                collection.set_segments(self.lines)
                collection.update(style)
            drawn = tuple(label.draw(self._scene.ax) for label in labels)
        return DrawnLayer(artist=self.lines, artists=(collection, *drawn))

    def _previous_artists(self, layer: LayerSpec) -> tuple[Any, ...]:
        """Return the artists this layer's previous drawing still has on *this* axes.

        Args:
            layer: The layer being drawn.

        Returns:
            Its previously drawn artists, filtered to the ones still attached to this scene's axes — an
            animation's ``ax.clear()`` detaches them while the record survives, and a detached collection
            reused as this grid would be a grid on no figure.
        """
        drawn = self._scene._renderer.drawn.get(layer.id)
        if drawn is None:
            return ()
        return tuple(
            artist for artist in drawn.artists if artist.axes is self._scene.ax
        )


def _view_window(scene: Any) -> tuple[float, float, float, float] | None:
    """Return the lon/lat window a scene's view covers, as ``(lon_min, lat_min, lon_max, lat_max)``.

    The view is in the display CRS, so it is converted back to lon/lat through pyramids — over a grid of its
    interior rather than its border, because an oblique projection can place a rectangle's extreme longitude
    inside it. Both the graticule's line generation and its label placement read this: the lines are cut to
    the view and the degrees are placed in it (#393 / review R2-M2).

    Args:
        scene: The map whose axes limits and display CRS define the view.

    Returns:
        The window clipped to the span the lines themselves cover; :data:`_LABEL_WORLD_WINDOW` when nothing
        has framed the axes yet (a view of the whole world once the grid autoscales it); or ``None`` when no
        sample of the view has a lon/lat at all, which is a view the display CRS cannot place.
    """
    xmin, xmax = (float(value) for value in scene.ax.get_xlim())
    ymin, ymax = (float(value) for value in scene.ax.get_ylim())
    if (xmin, xmax, ymin, ymax) == _UNFRAMED_LIMITS:
        return _LABEL_WORLD_WINDOW
    xs, ys = np.meshgrid(
        np.linspace(min(xmin, xmax), max(xmin, xmax), _WINDOW_SAMPLES),
        np.linspace(min(ymin, ymax), max(ymin, ymax), _WINDOW_SAMPLES),
    )
    lon, lat = reproject_coordinates(
        xs.ravel().tolist(), ys.ravel().tolist(), from_crs=scene.crs, to_crs=4326
    )
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    seen = np.isfinite(lon) & np.isfinite(lat)
    if not seen.any():
        return None
    west, south, east, north = _LABEL_WORLD_WINDOW
    lon_min = max(float(lon[seen].min()), west)
    lon_max = min(float(lon[seen].max()), east)
    if _pole_in_view(scene):
        # Every meridian converges at an in-view pole, so longitude is unbounded there and the interior
        # sample under-reports it — on a flat polar/oblique map it missed the antimeridian sector and the
        # line generation then dropped meridians that cross the view (review R2-M2). Widen longitude to the
        # whole world so no crossing meridian is dropped; latitude stays as sampled, clipped to the pole.
        lon_min, lon_max = west, east
    return (
        lon_min,
        max(float(lat[seen].min()), south),
        lon_max,
        min(float(lat[seen].max()), north),
    )


def _pole_in_view(scene: Any) -> bool:
    """Whether a geographic pole sits inside the view as a point meridians converge at.

    The test longitude is unbounded needs: a pole is in view **and** the display CRS is one where meridians
    meet at it (an azimuthal or conic projection), not one where the pole is the top edge (a cylindrical
    projection, where longitude stays bounded however near the pole the view is). Reproject two opposite
    meridians at each pole through pyramids: they land on the same point only where the pole is a
    convergence, and that point is then tested against the axes limits.

    Args:
        scene: The map whose axes limits and display CRS define the view.

    Returns:
        ``True`` when the north or south pole is a convergence point inside the current axes limits — the one
        case where longitude cannot be bounded and the whole meridian set must be drawn.
    """
    xmin, xmax = sorted(float(value) for value in scene.ax.get_xlim())
    ymin, ymax = sorted(float(value) for value in scene.ax.get_ylim())
    span = max(xmax - xmin, ymax - ymin) or 1.0
    for pole in (90.0, -90.0):
        xs, ys = reproject_coordinates(
            [0.0, 180.0], [pole, pole], from_crs=4326, to_crs=scene.crs
        )
        xs = [float(value) for value in xs]
        ys = [float(value) for value in ys]
        if not all(isfinite(value) for value in (*xs, *ys)):
            continue
        converges = (
            abs(xs[0] - xs[1]) <= span * 1e-6 and abs(ys[0] - ys[1]) <= span * 1e-6
        )
        if converges and xmin <= xs[0] <= xmax and ymin <= ys[0] <= ymax:
            return True
    return False


def _window_spans(
    window: tuple[float, float, float, float] | None,
) -> tuple[float, float]:
    """Return the ``(lon_span, lat_span)`` degrees a window covers, defaulting to the whole world.

    Args:
        window: ``(lon_min, lat_min, lon_max, lat_max)``, or ``None`` for the whole world — which is the
            right span to budget an unframed or global view against, so a fine step still refuses there.
            :data:`_LABEL_WORLD_WINDOW` — what :func:`_view_window` returns for an **unframed** flat map — is
            treated as the whole world too: its latitude is inset to ``±89.5`` to keep labels off the poles,
            a span of ``179`` that would otherwise report an unframed refusal as "across this view" when no
            view has been framed (review L1). The budget is the same either way; only the message differs.

    Returns:
        The longitude and latitude spans in degrees; ``(360, 180)`` for the whole world, including the
        unframed world-label window.
    """
    if window is None or window == _LABEL_WORLD_WINDOW:
        return _MERIDIANS.limit * 2.0, _PARALLELS.limit * 2.0
    lon_min, lat_min, lon_max, lat_max = window
    return lon_max - lon_min, lat_max - lat_min


def _checked_step(
    keyword: str, value: float | None, span: float | None = None
) -> float | None:
    """Return a spacing a grid can be cut at, or refuse it by name.

    Args:
        keyword: The :meth:`ProjectionMixin.graticule` keyword the value arrived through — ``spacing``,
            ``lon_step`` or ``lat_step`` — which is what the refusal names. Those three are the method's
            whole numeric surface; it takes no count or ``n`` beside them.
        value: What the caller wrote, or ``None`` for an argument they did not name.
        span: The degrees the **view** covers along this keyword's axis, which bounds how many lines are
            cut; ``None`` (default) budgets against the whole world — the right span for an unframed or
            global view, and what a direct caller gets. A smaller framed view lets a finer step through,
            because only the lines it holds are drawn (#393).

    Returns:
        The value unchanged, ``None`` included: an argument nobody named is not a step to check, and is
        the one case that means "keep what the grid carries".

    Raises:
        ValueError: when the value is not a finite number of degrees greater than zero — zero divided by
            zero inside the projection, ``nan`` and ``inf`` came back as ``arange: cannot compute
            length``, and a **negative** step raised nothing at all, describing a layer and putting an
            empty ``LineCollection`` on the axes (review R2-L4) — **or** when it is so small that the grid
            would exceed :data:`MAX_GRATICULE_LINES` lines along this keyword's axis. The count is
            ``~span/value``: ``span`` is the whole world (``360`` of longitude, ``180`` of latitude) for an
            unframed or global view, and the framed view's own span once there is one (#393), so a fine step
            a small region can show is let through while the same step on the world is refused; ``spacing``
            is held to the meridian (longitude) span, the denser of the two it sets. On the world,
            ``spacing=1e-4`` is finite and positive, so it cleared every other guard, yet it builds ~5.4M
            lines and never returns (the R2-L4 follow-up). The refusal is this arithmetic, so it lands
            before a single line is projected. None of the unbounded messages named the method or the
            keyword.

    Examples:
        - A positive step comes back as it was, fractions included, and so does an argument nobody wrote:
            ```python
            >>> from digitalearth.static.builders.projection import _checked_step
            >>> (_checked_step("spacing", 7.5), _checked_step("lon_step", None))
            (7.5, None)

            ```
        - A step no grid can be cut at is refused, naming the keyword that carried it:
            ```python
            >>> from digitalearth.static.builders.projection import _checked_step
            >>> _checked_step("lat_step", -30.0)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: graticule() was given lat_step=-30.0, which is not a spacing...

            ```
        - And a step too small to draw is refused before it can build millions of lines:
            ```python
            >>> from digitalearth.static.builders.projection import _checked_step
            >>> _checked_step("spacing", 1e-4)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: graticule() was given spacing=0.0001, which would draw about 3600000 gridlines...

            ```
    """
    if value is None:
        return value
    if not (isfinite(value) and value > 0.0):
        raise ValueError(
            f"graticule() was given {keyword}={value!r}, which is not a spacing it can cut a grid at: a "
            "step is a finite number of degrees greater than zero, because the lines are stepped out from "
            f"zero to the poles and the datelines. Pass a positive step — {DEFAULT_GRATICULE_STEP} is the "
            "default and a fraction such as 7.5 is drawn here — or leave the argument out, which keeps the "
            "step the grid already carries."
        )
    # The count is `span / value`: how many step-spaced lines the view holds. `span` is the whole world
    # (360 of longitude, 180 of latitude; `spacing` answers to the denser meridian axis) unless the caller
    # passes the framed view's own span, which is what lets a fine step through on a small region (#393).
    world_span = (
        _PARALLELS.limit * 2.0 if keyword == "lat_step" else _MERIDIANS.limit * 2.0
    )
    span = world_span if span is None else span
    lines = span / value
    if lines > MAX_GRATICULE_LINES:
        floor = span / MAX_GRATICULE_LINES
        world = span >= world_span
        where = "across the world" if world else "across this view"
        # The count is `span / step`, and since #393 `span` is the view's (the world only for an unframed or
        # global view). So the reason and the advice differ: on the world, framing smaller lets a denser step
        # through; already framed small and still over budget, only a coarser step will do.
        reason = (
            "The lines span the whole globe whatever the map is framed on, so a step this small is that "
            "many lines even on a small view; frame a smaller region to let a denser grid through, or pass "
            f"{keyword}>={floor:g}"
            if world
            else "The lines are cut to this view, and even across it that step is that many lines; pass "
            f"{keyword}>={floor:g}, or frame a smaller region"
        )
        raise ValueError(
            f"graticule() was given {keyword}={value!r}, which would draw about {int(lines)} gridlines "
            f"{where} — past the {MAX_GRATICULE_LINES}-line budget a reference grid is held to. {reason} "
            f"({DEFAULT_GRATICULE_STEP:g} is the default)."
        )
    return value


class _GraticuleSteps(NamedTuple):
    """The meridian and parallel spacing one :meth:`ProjectionMixin.graticule` call settles on, in degrees.

    Three arguments, one decision. ``lon_step``, ``lat_step`` and ``spacing`` are the only values that travel
    together through the front of that method, and the only thing done to them is to collapse them into these
    two — with a warning when the caller wrote arguments the collapse throws away. Lifting them out with that
    rule is most of what took `graticule` under the cognitive-complexity bar (`python:S3776`), and it makes
    the rule testable without a map: the collapse is a pure function of what the caller wrote.

    :meth:`symbology` is here for the same reason — the props a graticule layer is described by are these two
    steps and whether it is labelled, and `draw_graticule` reads exactly the keys this writes.

    Attributes:
        lon: Meridian spacing in degrees.
        lat: Parallel spacing in degrees.
        labels: Whether each line carries its degree. Settled by
            :meth:`ProjectionMixin._labels_asked` before this value is built, because it is the one of the
            three that depends on the *frame* rather than on what the caller wrote.
        label_style: `"decimal"` (the default, the tier's own `30°E` spelling) or `"dms"`
            (degrees/minutes/seconds). A presentation choice, so — unlike `labels` — it is independent of
            the frame and carried forward verbatim when a replacing call does not name it.
        rotate: Degrees to rotate each label, or `None` to leave them horizontal. Carried forward like
            `label_style`.
    """

    lon: float
    lat: float
    labels: bool = True
    label_style: str = "decimal"
    rotate: float | None = None

    @classmethod
    def held_by(cls, layer: LayerSpec | None) -> Optional["_GraticuleSteps"]:
        """Read back what a graticule layer the map already describes is drawn at.

        The other half of :meth:`symbology`, and the reason a *replacing*
        :meth:`ProjectionMixin.graticule` call can keep an option it was not given: the props are the only
        record of what the grid already on the axes was asked for.

        Args:
            layer: The described graticule layer, or ``None`` when the map has none yet.

        Returns:
            The steps and label choice that layer carries, or ``None`` for ``None`` — which is what the
            creating call is given, and why its defaults stay the published ones. A prop a layer somehow
            does not carry falls back the way a creating call would.
        """
        if layer is None:
            return None
        symbology = getattr(layer, "symbology", None)
        props: dict[str, Any] = {} if symbology is None else dict(symbology.props)
        return cls(
            float(props.get("lon_step", DEFAULT_GRATICULE_STEP)),
            float(props.get("lat_step", DEFAULT_GRATICULE_STEP)),
            bool(props.get("labels", True)),
            str(props.get("label_style", "decimal")),
            props.get("rotate"),
        )

    @classmethod
    def asked(
        cls,
        lon_step: float | None,
        lat_step: float | None,
        spacing: float | None,
        labels: bool = True,
        carried: Optional["_GraticuleSteps"] = None,
        window: tuple[float, float, float, float] | None = None,
    ) -> "_GraticuleSteps":
        """Collapse what a caller wrote into the two steps a graticule is drawn at.

        Args:
            lon_step: Meridian spacing the caller named, or ``None``.
            lat_step: Parallel spacing the caller named, or ``None``.
            spacing: One step for both, which outranks the other two.
            labels: Whether the lines are labelled, already settled against the frame.
            carried: What the graticule being *replaced* is drawn at, from :meth:`held_by`, or ``None`` on
                the call that creates it. A step the caller does not name is taken from here: a call that
                names one step is asking for that step, not for the other one to be re-cut at the default
                (round 1, M7). ``spacing`` outranks it, since that argument names both steps.
            window: The lon/lat window the view holds (from :func:`_view_window`), so a fine step is
                budgeted against the framed span rather than the world; ``None`` (default — a direct caller,
                an unframed or a global view) budgets against the whole world (#393).

        Returns:
            The two steps — each the caller's own, else ``carried``'s, else
            :data:`DEFAULT_GRATICULE_STEP` — and the label choice.

        Warns:
            UserWarning: when ``spacing`` is given beside either step, because the call has then had two of
                its own arguments thrown away (review R2-L3). ``stacklevel=3`` so it still names the line
                that called ``graticule()``: this frame and ``graticule``'s both sit under it.

        Raises:
            ValueError: from :func:`_checked_step`, for a step that is not a finite number of degrees
                greater than zero — named by its keyword, and refused here rather than in the drawer so
                that nothing has been described, let alone drawn, when the caller hears about it.
        """
        # In the precedence order the rest of this method follows, so the refusal names the argument that
        # would have cut the grid rather than one `spacing` was about to discard anyway. `spacing` answers
        # to the meridian (longitude) span, the denser of the two it sets.
        lon_span, lat_span = _window_spans(window)
        spacing = _checked_step("spacing", spacing, span=lon_span)
        lon_step = _checked_step("lon_step", lon_step, span=lon_span)
        lat_step = _checked_step("lat_step", lat_step, span=lat_span)
        if spacing is not None:
            if lon_step is not None or lat_step is not None:
                warnings.warn(
                    f"graticule() was given spacing={spacing!r} together with "
                    f"lon_step={lon_step!r}/lat_step={lat_step!r}; spacing sets both, so those two are "
                    "discarded. Pass one or the other.",
                    UserWarning,
                    stacklevel=3,
                )
            return cls(spacing, spacing, labels)
        standing = (
            cls(DEFAULT_GRATICULE_STEP, DEFAULT_GRATICULE_STEP)
            if carried is None
            else carried
        )
        lon = standing.lon if lon_step is None else lon_step
        lat = standing.lat if lat_step is None else lat_step
        return cls(lon, lat, labels)

    def symbology(self) -> Symbology:
        """Return the symbology a graticule layer is described by.

        Returns:
            A :class:`~digitalearth.base.spec.Symbology` carrying the drawer key, the two steps and the
            label choice — the props :func:`draw_graticule` reads back. ``labels`` travels because the
            labels are drawn *from* the description: a stored figure read back elsewhere would otherwise
            come back labelled when it was not.
        """
        return Symbology(
            props={
                "via": "graticule",
                "lon_step": self.lon,
                "lat_step": self.lat,
                "labels": self.labels,
                "label_style": self.label_style,
                "rotate": self.rotate,
            }
        )


class _GraticuleEdit(NamedTuple):
    """What one :meth:`ProjectionMixin.graticule` call did to the description, and how to put it back.

    A graticule is described *before* it is drawn, and a draw that raises must leave no layer the map is not
    drawing behind (round 2, M1). These three values are what the undo needs and the only reason any of them
    outlives the describe step — so they travel as one value with :meth:`undo` on it, rather than as three
    locals threaded through the method that would otherwise have to hold all three branches at once.

    Attributes:
        held: The id the graticule is described under now, and the one the drawer is handed.
        was: The layer as it stood before this call, or ``None`` when this call created it.
        pointer: The id the map pointed at before this call. Not always ``was.id``: ``_reset_layers`` clears
            the tree between animation frames while the lines survive, so a remembered id can outlive its
            layer, and then the call creates a layer while ``pointer`` still names the dead one.
    """

    held: str
    was: LayerSpec | None
    pointer: str | None

    def undo(self, scene: Any) -> None:
        """Put the description back as this call found it.

        Args:
            scene: The map whose description was edited.
        """
        if self.was is None:
            scene._forget_layer(self.held)
            scene._graticule_id = self.pointer
        else:
            scene._layer_tree = scene._layer_tree.replace(self.was)


def draw_graticule(scene: Any, _data: Any, layer: LayerSpec) -> DrawnLayer:
    """Draw the lon/lat graticule a described layer asks for, at the spacing it recorded.

    The drawer the kind registry dispatches to; :class:`_Graticule` is what it is, and holds both frames'
    behaviour and the label placement.

    Args:
        scene: The map being drawn on.
        _data: The source slot every drawer takes, unread here — a graticule is computed from the display
            CRS and two spacings, not from data.
        layer: The layer's description.

    Returns:
        What :meth:`_Graticule.draw` left behind: the collection and its degree labels on a flat map, and
        the lines alone on a globe, whose artists the projection frame attaches later.

    Raises:
        ZeroDivisionError: from the projection, for a spacing of zero — before anything is drawn, and only
            for a layer described by hand: :func:`_checked_step` refuses such a spacing by name on the way
            in to :meth:`ProjectionMixin.graticule` (review R2-L4).

    Warns:
        UserWarning: naming any degree the frame cannot place.
    """
    return _Graticule(scene, layer.symbology.props).draw(layer)


class ProjectionMixin(_MixinBase):
    """Extent/domain and globe projection-frame behaviour for :class:`~digitalearth.static.map.Map`.

    A capability mixin of :class:`~digitalearth.static.map.Map`: it is only ever composed into that map class, never
    instantiated or subclassed on its own. Its methods reach the shared figure/axes, the layer registry and the
    display CRS — and the sibling mixins' methods — through ``self``, and only the composition supplies those.

    The ``if TYPE_CHECKING`` base declared above the class is what records that contract for a type checker: it
    resolves each ``self.<attr>`` against :class:`~digitalearth.static.builders.base.GeoLayerBase`, the state ``Map``
    inherits. At runtime that base is plain ``object``, so composing this mixin leaves the ``Map`` MRO exactly what
    it was before the annotation.

    See Also:
        digitalearth.static.map.Map: the composition that supplies the state these methods use.
        digitalearth.static.builders.base.GeoLayerBase: the typing-only base declared above the class.
    """

    #: The region the last framing call left the axes holding, in the display CRS, or ``None`` while nothing
    #: has framed the axes. Declared on the class rather than set in a constructor, because this mixin is
    #: composed into :class:`~digitalearth.static.map.Map` and owns no ``__init__`` of its own — the class
    #: attribute is the default every instance reads until :meth:`set_bounds` writes one of its own.
    #:
    #: It is what :attr:`viewport` reports, and it is written by :meth:`set_bounds` from the limits it has
    #: just set (:meth:`_frame_held`) rather than from the rectangle it was handed, because matplotlib expands
    #: a singular limit and a zero-span frame was otherwise reported as a rectangle nothing was showing
    #: (review R2-M10). It is *not* the axes limits read on demand: those are whatever the last autoscale left
    #: behind, which on an unframed figure is matplotlib's unit square, and ``None`` there is the honest
    #: answer rather than that square.
    _frame_bounds: Bounds | None = None

    #: A caller-set custom frame boundary (PAR-D2) as ``(ring, boundary_kw)`` — an ``(N, 2)`` closed ring in
    #: display-CRS coordinates and the patch style to draw it with — or ``None`` for the default rectangular
    #: (or globe-limb) frame. Like :meth:`inset`, this is an imperative view manipulation applied at render
    #: and **not** carried in the declarative figure, so a stored figure reloads with the default frame.
    #: Declared on the class for the same reason as :attr:`_frame_bounds` — the mixin owns no ``__init__``.
    _custom_boundary: tuple[Any, dict[str, Any]] | None = None

    @property
    def viewport(self) -> Viewport:
        """Where the map is looking, as a value — including the region it has been framed on.

        Returns:
            The view :class:`~digitalearth.static.builders.base.GeoLayerBase` builds from the display CRS, the
            declared domain and the globe flag, carrying the region the last framing call asked for when
            there has been one. A view holds a region **or** a named domain, never both, so a map that was
            built with a ``domain`` and then framed reports the rectangle it is actually showing — which is
            what :meth:`~digitalearth.base.spec.viewport.Viewport.framed` does, and what keeps a stale
            domain from sitting beside a live frame.

            Before order 26 this always answered ``None`` for `bounds`: a map framed by its own data
            described itself as unframed, which is why the basemap coverage guard had to record the axes
            extent on its own layer instead of reading it off the panel.

            A frame recorded in a CRS the map no longer draws in is **not** reported, and is not converted
            either. A rotation swaps the display CRS between frames, and the region a previous frame was
            globally framed on is often one the next projection cannot show at all — so the honest answer
            there is that nothing has framed *this* view yet, rather than a rectangle reprojected across a
            limb or a refusal raised from a property.
        """
        view = super().viewport
        framed = self._frame_bounds
        if framed is None or not same_crs(framed.crs, view.crs):
            return view
        # `framed()` rather than a field write: a view holds a region or a domain and never both, and that is
        # the method that drops the one for the other. Its reprojection is a no-op, the CRSs having matched.
        return view.framed(framed)

    def set_bounds(
        self,
        bounds: Bounds | Sequence[float] | None = None,
        *,
        padding: float = 0.0,
    ) -> Self:
        """Frame the figure on a region, or on everything it draws — the Core contract's framing method.

        Args:
            bounds: A :class:`~digitalearth.base.spec.bounds.Bounds` in **any** CRS — it is reprojected to
                the display CRS, which is the point of passing one — or a bare
                ``(west, south, east, north)`` sequence taken to be in the display CRS already. That is bbox
                order: the order `Bounds` holds its own four numbers in, the order
                :meth:`~digitalearth.base.spec.bounds.Bounds.as_bbox` writes and
                :meth:`~digitalearth.base.spec.bounds.Bounds.from_bbox` reads, and the order the interactive
                and web tiers' ``set_bounds`` take. Prefer `Bounds` even so — it states the CRS as well as
                the ordering, instead of leaving either to position and assumption.

                ``None`` (the default) **fits the figure to its data**: the union of what the panel's data
                layers cover, measured from the artists they actually put on the axes. Only the ``data``
                band counts — a basemap, a graticule and a coastline are drawn around the subject rather
                than being it, and a global coastline would otherwise answer every such call with the world.
                A layer built hidden does not count either.
            padding: Breathing room around the frame, as a fraction of its own span — ``0.05`` leaves a 5%
                margin on every side. It applies to a rectangle you name exactly as it applies to a fitted
                one. Note the **units are this tier's**: a figure is framed in data coordinates here, so a
                proportion of the span is the only padding that means anything, where the web tier's
                ``padding`` is a number of screen pixels.

        Returns:
            This map, so the call chains (``Map(crs=3857).set_bounds(bounds).coastlines()``). The Core
            declares `returns="self"` for this name, and **every tier now answers that way** — static,
            interactive, web and 3-D. The 3-D tier adopted the Core name at GRP-1 (`Scene3D.set_bounds`), beside
            its `domain()`, so `base.contract.PENDING["3d"]` no longer lists it; that tier frames the camera on
            the box (a `Bounds`, reprojected, or a `(west, south, east, north)` sequence in the display CRS) and
            fits the data on `None`, exactly as `domain()` frames. The spelling this tier used to carry returned
            `None`, so one line worked on one tier and raised on another; it returns `self` everywhere now.

        Raises:
            ValueError: if the sequence form does not hold exactly four values; if ``bounds=None`` and the
                figure draws nothing with an extent, because silently doing nothing is indistinguishable
                from the call being dropped; or, from `Bounds`, for a non-finite edge or a ``padding``
                below ``-0.5``, which would turn the frame inside out. Also when the map carries a
                graticule whose stored step would draw more than
                :data:`MAX_GRATICULE_LINES` lines across the view this call frames — a fine step legal on a
                small view is over budget once the view is enlarged (review H1). The reframe is **atomic**:
                such a refusal restores the view this call tried to set, so the map is left exactly as it
                was rather than framed on the new view with the old grid (review R2-M1).

        Warns:
            UserWarning: naming every degree a **labelled graticule**'s re-label cannot place in the view
                this call has just framed — ``graticule()``'s own warning, reaching the caller from here
                because this is the call that moved the view out from under the labels. Measured on
                ``Map(crs=3413)``: a 30-degree grid built unframed carries 18 degrees, and framing it on
                ``[-3e6, -3e6, 3e6, 3e6]`` leaves 5 and names the 8 the polar projection puts outside that
                square. matplotlib raises one of its own for a singular limit, as the note below says.

        Notes:
            A **flipped** pair is honoured in the sequence form: an ``east`` west of its ``west`` inverts the
            x axis, which is how matplotlib expresses ``invert_xaxis`` through the limits, and ``padding``
            grows such an axis outwards rather than inwards. :attr:`viewport` reports the *region* either way
            round: a `Bounds` refuses corners the wrong way round, and the direction an axis runs in is a
            property of the axes rather than of the region shown.

            The sequence used to be read as matplotlib's own ``[xmin, xmax, ymin, ymax]``, which is the order
            the axes limits are set in and the order the method carried under its old name. It was the only
            spelling in the package that read four bare numbers that way, so one call framed two different
            rectangles across the 2-D tiers; the matplotlib ordering is reachable from `Bounds` alone now,
            through :meth:`~digitalearth.base.spec.bounds.Bounds.as_mpl`.

            A **graticule** is re-cut and re-labelled against the view this call leaves behind, because its
            lines are cut to the view and a degree label is positioned in the view it is read off, and a
            flat map has no render-time pass to revisit either (:meth:`_relabel_graticule`, reviews R2-M2
            and #393). The lines are re-cut even when the grid is bare (``labels=False``), since they depend
            on the view whether or not they carry degrees. This is therefore the one call that redraws a
            graticule layer without ``graticule()`` being written, so it carries that method's placement
            warning — see *Warns*.

            What :attr:`viewport` reports is read **back off the axes** once the limits are set, so it is the
            rectangle the figure is holding rather than the one that was asked for. The two differ for a frame
            of zero span — a fit onto a single point, or ``padding=-0.5``, the bottom of the legal range:
            matplotlib refuses a singular limit and expands it (by 5% of the value, warning as it goes), and
            the region reported is that expanded one. It is read at framing time and not re-read, so a later
            builder that autoscales the axes moves the picture without moving what this reports.

        Examples:
            - A rectangle in another CRS is converted, so the frame lands where the data is:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth import Map
                >>> from digitalearth.base.spec import Bounds
                >>> m = Map(crs=3857)
                >>> _ = m.set_bounds(Bounds(0.0, 0.0, 1.0, 1.0, crs=4326))
                >>> round(m.ax.get_xlim()[1])
                111319
                >>> m.close()

                ```
            - The bare sequence is ``(west, south, east, north)``, in the display CRS, and the view reports it
              back in the order it was written:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth import Map
                >>> m = Map(crs=3857)
                >>> _ = m.set_bounds([0.0, 0.0, 100.0, 50.0])
                >>> [float(v) for v in m.ax.get_xlim()], [float(v) for v in m.ax.get_ylim()]
                ([0.0, 100.0], [0.0, 50.0])
                >>> m.viewport.bounds.as_bbox()
                [0.0, 0.0, 100.0, 50.0]
                >>> m.close()

                ```
            - ``padding`` grows the frame by a fraction of its span:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth import Map
                >>> m = Map(crs=3857)
                >>> _ = m.set_bounds([0.0, 0.0, 10.0, 10.0], padding=0.1)
                >>> [float(v) for v in m.ax.get_xlim()]
                [-1.0, 11.0]
                >>> m.close()

                ```
        """
        frame = self._frame_asked(bounds, padding)
        xmin, xmax, ymin, ymax = frame.limits()
        # The view this call is about to replace, kept so the reframe is atomic. Re-cutting the graticule
        # (`_relabel_graticule`) can refuse — a fine stored step is over budget once the view is enlarged
        # (review H1) — and that refusal must not leave the map framed on the new view with the old grid
        # still on it: the limits move *before* the re-cut, so without this a caught error left the two
        # disagreeing (review R2-M1). On a refusal the view this call tried to set is rolled back and the
        # error re-raised, so the map is exactly as the call found it.
        previous_xlim = self.ax.get_xlim()
        previous_ylim = self.ax.get_ylim()
        previous_bounds = self._frame_bounds
        self.ax.set_xlim(xmin, xmax)
        self.ax.set_ylim(ymin, ymax)
        # Read back, not `frame.box`: matplotlib will not hold a singular limit and expands one as it is set,
        # so a zero-span frame — a fit onto one point, or `padding=-0.5` — was recorded as a rectangle the
        # axes was not holding and the figure never showed (review R2-M10).
        self._frame_bounds = self._frame_held(frame.box.crs)
        try:
            self._relabel_graticule()
        except BaseException:
            self.ax.set_xlim(*previous_xlim)
            self.ax.set_ylim(*previous_ylim)
            self._frame_bounds = previous_bounds
            raise
        return self

    def _relabel_graticule(self) -> None:
        """Re-place a labelled flat graticule's degrees against the view that was just framed.

        **Why framing is where this happens.** A degree label is positioned in the view it is read off —
        just inside the lower edge for a meridian, the left edge for a parallel — so it is the one part of
        a graticule that depends on the limits rather than on the display CRS and the two steps. A globe
        revisits its whole grid at render time, through :meth:`_apply_frame`; a flat map has no such pass,
        so a labelled grid built before the framing call kept the labels of a view the figure no longer
        showed: ``graticule(spacing=30.0)`` then :meth:`set_domain` left all 18 degrees outside the axes
        and off the canvas, silently, while the record and the `FigureSpec` both still said 18 (review
        R2-M2). The reverse order worked, which is what made it quiet.

        :meth:`set_bounds` is the single funnel every framing call reaches — :meth:`set_domain` and
        :meth:`set_global` both frame through it — so one call here covers all three.

        The **lines** are re-cut to the new view too, since #393 made them view-dependent: the redraw goes
        through ``Renderer.draw_layer``, which rebuilds the grid from the framed window — so a fine grid on a
        small region re-cuts to the handful of lines that region holds rather than keeping the previous
        view's. The collection is reused, the old labels come off, the described ``visible`` flag is
        re-applied, and a draw that raises takes its own artists back off.

        Note:
            A grid drawn ``labels=False`` is **also** re-cut now: its lines depend on the view even though it
            carries no degrees, so framing has to regenerate them (before #393 the lines spanned the world
            whatever the view, so a bare grid was left alone). A globe is left alone — its grid is drawn
            world-wide at render time and clipped at the limb, not cut to a flat view.
        """
        held = self._graticule_held()
        if self.globe or held is None:
            return
        if _GraticuleSteps.held_by(held) is None:
            return
        self._renderer.draw_layer(self.figure_spec, held.id)

    def _frame_held(self, crs: Any) -> Bounds:
        """Return the rectangle the axes is holding, as a region in `crs`.

        Args:
            crs: The display CRS the limits are measured in, taken from the frame they were set from.

        Returns:
            The limits as a `Bounds`, corners in order: which way each axis runs is a property of the axes
            rather than of the region, so an inverted pair is read back as the same rectangle it frames.
        """
        left, right = (float(value) for value in self.ax.get_xlim())
        bottom, top = (float(value) for value in self.ax.get_ylim())
        return Bounds(
            min(left, right), min(bottom, top), max(left, right), max(bottom, top), crs
        )

    def _hold_view(self) -> Callable[[], None]:
        """Note how the axes is framed and titled, for a figure that is refused after it moved them.

        Returns:
            A call that puts back the limits, whether they follow the data, the limits of the data itself, the
            aspect, the region :attr:`viewport` reports, and the words and font of the title. It may be called
            more than once.

        Examples:
            - A frame and a title set since are taken back:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> m = Map(crs=4326).set_title("mine")
                >>> put_back = m._hold_view()
                >>> _ = m.set_bounds((0.0, 0.0, 10.0, 5.0)).set_title("theirs")
                >>> put_back()
                >>> [float(edge) for edge in m.ax.get_xlim()], m.viewport.bounds, m.ax.get_title()
                ([0.0, 1.0], None, 'mine')
                >>> m.close()

                ```
        """
        axes, framed = self.ax, self._frame_bounds
        xlim, ylim = axes.get_xlim(), axes.get_ylim()
        follows_x, follows_y = axes.get_autoscalex_on(), axes.get_autoscaley_on()
        aspect, covered = axes.get_aspect(), axes.dataLim.frozen()
        title, font = axes.get_title(), axes.title.get_fontproperties().copy()

        def put_back() -> None:
            """Frame and title the axes as it was."""
            axes.dataLim = covered
            axes.set_aspect(aspect)
            axes.set_xlim(*xlim, auto=follows_x)
            axes.set_ylim(*ylim, auto=follows_y)
            self._frame_bounds = framed
            axes.title.set_text(title)
            axes.title.set_fontproperties(font)

        return put_back

    def _leave_view_of(self, gone: Collection[str]) -> None:
        """Fit the view to the data layers that stay, as if the others had never been drawn.

        matplotlib goes on counting an artist it no longer shows, so the view would hold the old place as well
        as the new one. With nothing left to fit, the axes is unframed again, as a new one is. The equal aspect
        a raster gives the axes goes with the last raster.

        Args:
            gone: The ids of the layers about to be taken off or drawn from other data.

        Examples:
            - Without its one raster, the map looks at nothing and has no shape of its own:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> m = Map(crs=4326).field("examples/data/acc4000.tif", name="dem")
                >>> [round(float(edge), 1) for edge in m.ax.get_xlim()], m.ax.get_aspect()
                ([-75.6, -75.1], 1.0)
                >>> m._leave_view_of({"dem"})
                >>> [round(float(edge), 1) for edge in m.ax.get_xlim()], m.ax.get_aspect()
                ([0.0, 1.0], 'auto')
                >>> m.close()

                ```
        """
        axes, stays = self.ax, self._data_extents()
        images = {
            layer_id
            for layer_id, drawn in self._renderer.drawn.items()
            if isinstance(drawn.artist, AxesImage)
        }
        if images and images.issubset(gone):
            axes.set_aspect("auto")
        left, right, bottom, top = _UNFRAMED_LIMITS
        axes.dataLim = Bbox.null()
        axes.set_xlim(left, right, auto=True)
        axes.set_ylim(bottom, top, auto=True)
        for layer_id in stays.keys() - set(gone):
            west, south, east, north = stays[layer_id].as_bbox()
            axes.update_datalim([(west, south), (east, north)])
            axes.autoscale_view()

    def _fit_view(self) -> None:
        """Fit the view to the data layers the map shows, as drawing the last of them leaves it.

        Drawing a layer fits the view, so this is for the layers a figure leaves on the axes, which are not
        drawn again. A raster frames the axes on itself, and any other layer on all the data. A view that a
        coastline or a basemap holds still is left alone, unless it is that of an axes nothing has framed: then
        it is fitted to everything on the axes. A flat graticule is cut to the view again.

        Examples:
            - A raster still on the axes is looked at again:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> m = Map(crs=4326).field("examples/data/acc4000.tif", name="dem")
                >>> _ = m.ax.set_xlim(0.0, 1.0, auto=True)
                >>> m._fit_view()
                >>> [round(float(edge), 1) for edge in m.ax.get_xlim()]
                [-75.6, -75.1]
                >>> m.close()

                ```
        """
        axes = self.ax
        shown = [
            self._renderer.drawn[layer_id].artist for layer_id in self._data_extents()
        ]
        unframed = (*axes.get_xlim(), *axes.get_ylim()) == _UNFRAMED_LIMITS
        if unframed and axes.has_data():
            axes.relim()
            axes.autoscale()
        elif shown and isinstance(shown[-1], AxesImage):
            shown[-1].set_extent(shown[-1].get_extent())
        elif shown:
            axes.autoscale_view()
        self._relabel_graticule()

    def _frame_asked(
        self,
        bounds: Bounds | Sequence[float] | None,
        padding: float,
    ) -> "_Frame":
        """Resolve what a caller asked for into one rectangle in the display CRS, padded.

        Split from :meth:`set_bounds` because the two halves answer different questions: this one is *which
        rectangle*, its caller is *what to do with it* — set the limits, and record the region the view
        reports. Each of the three spellings pads exactly once, inside its own branch, so no route can pad
        twice and none can skip it.

        Args:
            bounds: What the caller passed — a `Bounds`, a ``(west, south, east, north)`` sequence, or
                ``None`` to fit the data.
            padding: The fraction to grow the rectangle by.

        Returns:
            The frame, carrying the rectangle and which way each axis runs.

        Raises:
            ValueError: for a sequence that is not four values, for ``None`` with nothing to frame on, or
                from `Bounds` for a non-finite edge or a padding that would invert the rectangle.

        Notes:
            The sequence branch is where the ordering changed, and the flipped-axis contract was preserved
            through that change **for the two literals the suite frames with** rather than by construction.
            Going from the matplotlib reading this tier used to carry to this one swaps positions 2 and 3, and
            in ``[10, 0, 0, 10]`` and ``[0, 10, 10, 0]`` those two positions hold equal values — so the swap
            is a no-op on them before any normalisation runs, and both readings frame the same rectangle. A
            flipped literal whose middle pair differs frames two different rectangles. Executed over the four:

            | literal | this reading | the matplotlib reading | same |
            |---|---|---|---|
            | ``[10, 0, 0, 10]`` | x 10→0, y 0→10 | x 10→0, y 0→10 | yes |
            | ``[0, 10, 10, 0]`` | x 0→10, y 10→0 | x 0→10, y 10→0 | yes |
            | ``[10, 0, 5, 10]`` | x 10→5, y 0→10 | x 10→0, y 5→10 | no |
            | ``[0, 10, 20, 30]`` | x 0→20, y 10→30 | x 0→10, y 20→30 | no |

            So a flip is not order-agnostic, and the two palindromic literals are evidence that the *contract*
            survived rather than that the orderings agree. Both of the differing literals are pinned in
            ``tests/static/test_static_set_bounds.py``, so neither reading can be reintroduced quietly.
        """
        if bounds is None:
            return _Frame(self._fitted_box(padding))
        if isinstance(bounds, Bounds):
            # to_crs is a no-op when the CRSs already match. Without it a rectangle that carries its CRS
            # would be trusted to be in the display one, which is exactly the mistake Bounds exists to stop.
            return _Frame(_padded(bounds.to_crs(self.crs), padding))
        values = [float(value) for value in bounds]
        if len(values) != 4:
            raise ValueError(
                f"set_bounds needs exactly 4 values as (west, south, east, north); got {len(values)}"
            )
        west, south, east, north = values
        # Normalised into a Bounds so the padding and the recorded region are the same arithmetic every
        # other spelling gets; which way each axis runs travels beside it, because a Bounds cannot hold it.
        box = Bounds(
            min(west, east),
            min(south, north),
            max(west, east),
            max(south, north),
            self.crs,
        )
        return _Frame(_padded(box, padding), east < west, north < south)

    def _fitted_box(self, padding: float) -> Bounds:
        """Return the region the panel's own data layers cover, padded.

        Args:
            padding: The fraction to grow the union by.

        Returns:
            The union, in the display CRS. The panel does the merging
            (:meth:`~digitalearth.base.spec.figure.PanelSpec.bounds_of`): which layers count is its layer
            list and which CRS they meet in is its view, and neither is this tier's to decide.

        Raises:
            ValueError: when no data layer had an extent to give. Framing on nothing and doing nothing look
                identical from the outside, so the refusal says what to pass instead.
        """
        panel = self.figure_spec.panels[0]
        box = panel.bounds_of(self._data_extents(), padding=padding)
        if box is None:
            raise ValueError(
                "set_bounds() has nothing to frame on: this figure draws no data layer with an extent — "
                "a basemap, graticule or coastline is drawn around the subject rather than being it, and a "
                "hidden layer is not drawn at all. Add the data first, or pass a rectangle."
            )
        return box

    def _data_extents(self) -> dict:
        """Return what each of the panel's data layers covers, by layer id, in the display CRS.

        Read from the **artists**, not from the sources: a layer is drawn where the reprojection and the
        cell-edge maths left it, and that is the region the frame has to hold. A layer with nothing on the
        axes — a graticule before the frame goes on, a layer whose data fell off the limb — simply has no
        entry, which :meth:`~digitalearth.base.spec.figure.PanelSpec.bounds_of` reads as "no extent to
        give" rather than as an error.

        Returns:
            ``{layer_id: Bounds}`` for the visible layers of the ``data`` band.
        """
        measured = {}
        for layer in self._layer_tree.layers:
            if self._renderer.band_for(layer) != "data":
                continue
            if not self._layer_tree.is_visible(layer.id):
                continue
            drawn = self._renderer.drawn.get(layer.id)
            covered = None if drawn is None else _drawn_extent(drawn.artists, self.ax)
            if covered is not None:
                # A polygon edge at a pole reprojects to an extreme finite value in Web Mercator (PROJ does
                # not clamp), so the artist extent read back here would blow the frame out ~10x past the
                # valid world. Pull it into the world square before it fits — only a past-the-pole edge is
                # affected; any real region short of the poles is unchanged (#637).
                if is_web_mercator(self.crs):
                    covered = clamp_bounds_to_web_mercator(*covered)
                measured[layer.id] = Bounds(*covered, self.crs)
        return measured

    def set_domain(self, domain: DomainLike | None = None) -> Self:
        """Set the axes extent from a named region or bbox, reprojected to the display CRS via pyramids.

        Args:
            domain: A registered region name (e.g. ``"Europe"``), an explicit ``(west, south, east, north)``
                bbox in EPSG:4326, or ``None`` to fall back to the domain passed at construction. A no-op
                when neither resolves to a domain.

        Returns:
            This map, so the call chains like :meth:`set_bounds`, which it frames through. **The no-op
            path answers the map as well**: a call with nothing to resolve frames nothing, and a chain
            must survive it (L6).

        Raises:
            ValueError: if a caller-supplied bbox has its corners the wrong way round — including one
                crossing the antimeridian, which a single rectangle cannot express.

        Examples:
            - In a geographic CRS the axes limits equal the named region's bounds:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> m = Map(crs=4326)
                >>> _ = m.set_domain("europe")
                >>> [float(v) for v in m.ax.get_xlim()]
                [-25.0, 45.0]
                >>> [float(v) for v in m.ax.get_ylim()]
                [34.0, 72.0]
                >>> m.close()

                ```
        """
        bbox = resolve_domain(domain if domain is not None else self.domain)
        if bbox is None:
            return self
        # A resolved domain is always EPSG:4326 (see `static/domains.py`), which is exactly the assumption
        # a bare 4-tuple used to carry implicitly. Bounds makes it a value, and does the warp through pyramids.
        try:
            box = Bounds.from_bbox(bbox, crs=4326)
        except ValueError as error:
            # Bounds refuses corners the wrong way round, and its message names only the numbers. A caller
            # who wrote a bbox crossing the antimeridian needs to hear which argument and which ordering.
            raise ValueError(
                f"set_domain got a bbox whose corners are the wrong way round: {tuple(bbox)}. It takes "
                "(west, south, east, north) in EPSG:4326, and cannot express a region crossing the "
                f"antimeridian — split it into two, or set the extent directly ({error})"
            ) from error
        return self.set_bounds(box.to_crs(self.crs))

    # ------------------------------------------------------------------ globe / projection frame

    def graticule(
        self,
        lon_step: float | None = None,
        lat_step: float | None = None,
        *,
        spacing: float | None = None,
        labels: bool | None = None,
        label_style: str | None = None,
        rotate: float | None = None,
        name: str | None = None,
        visible: bool | None = None,
    ) -> Self:
        """Add a lon/lat graticule to the map, with its degrees labelled.

        A second call **replaces** the first — the map holds one set of graticule lines, so it draws one
        graticule — and the description follows: the layer keeps its id and its place in the tree and only
        what the replacing call named changes. Describing the second call as a second layer would say the
        map draws two grids where it draws one — and that is also why a ``name`` on a *replacing* call
        names nothing: the layer already has its id, and taking a new one would break every caller holding
        the old one.

        **One rule for the rest of the arguments: a replacing call keeps every option it does not name.**
        A call that names a spacing is asking for a spacing, not for a hidden grid to come back
        (``visible``, review R-L5), nor for the degrees of a deliberately bare grid to come back
        (``labels``), nor for the step it did not mention to be re-cut at the default (``lon_step`` /
        ``lat_step``) — the last two used to fall back to their construction defaults, which relabelled
        and re-cut grids in silence (round 1, M7). ``spacing`` is the one argument that overrides what the
        grid carries without being asked twice, because it names both steps by definition. The frame still
        outranks all of it: ``labels=True`` on a globe is refused whatever the grid it replaces carried.

        **Which frame draws it, and when.** On a flat map — the default — the lines and their labels go on
        the axes as this call runs. On a ``globe=True`` map they are drawn later, by the projection frame
        (``render()``/``save()``/``show()``), because a globe's grid has to be clipped at the limb with
        everything else. Before #221 the *flat* map had no such pass, so this call computed a grid, stored
        it, and drew nothing at all while the figure described a layer that was drawn.

        **A later framing call re-cuts and re-labels it.** The lines are cut to the view and the degrees
        are placed in it, so a grid drawn before :meth:`set_bounds`, :meth:`set_domain` or
        :meth:`set_global` is redrawn by that call against the view it leaves behind
        (:meth:`_relabel_graticule`) — the lines are re-cut to the new region and the labels re-placed in
        it (#393). Until #393 the lines spanned the world whatever the view, so only the labels moved; now a
        fine grid on a small region draws the handful of lines that region holds rather than the world's.
        Until R2-M2 the labels were placed once: ``graticule(spacing=30.0)`` followed by
        ``set_domain("europe")`` left all 18 degrees outside the axes and off the canvas without a word,
        and the reverse order of the same two calls drew three. A bare (``labels=False``) grid is re-cut
        too — its lines depend on the view even though it carries no degrees — but its degrees do not come
        back, the rule a *replacing* call here already follows.

        Args:
            lon_step: Meridian spacing in degrees; ``None`` (default) means
                :data:`DEFAULT_GRATICULE_STEP` on the call that **creates** the graticule, and the step
                the grid already carries on a *replacing* one. Any of the three must be a finite number
                greater than zero — ``0``, a negative, ``nan`` and ``inf`` are each refused by the keyword
                that carried them (see *Raises*).
            lat_step: Parallel spacing in degrees, the same way round.
            spacing: One step for both, for a caller who wants a square grid; it overrides the two
                above, and **warns** when it does, because a call that names all three has had two of
                its own arguments thrown away (review R2-L3). The same **keyword** the web and
                interactive tiers take, so one call draws one grid on every tier that draws a graticule
                at all (#324). The **values** are each engine's own: this tier generates its meridians,
                so any positive step draws, and so does the web tier — while the interactive tier draws
                Natural Earth's pre-cut layers and honours only ``1``, ``5``, ``10``, ``15``, ``20`` and
                ``30``. ``spacing=7.5`` draws here and raises there (review R-L10).
            labels: Whether each line carries its degree — ``"30°E"``, ``"60°N"``, the web tier's own
                spelling. ``None`` (the default) labels the frames that can be labelled, which is every
                flat map and no globe — and on a *replacing* call means whatever the grid already
                carries, so restyling a bare grid leaves it bare; ``True`` asks for them and **raises** on
                a globe, where there is no edge to hang a degree on (see *Raises*); ``False`` draws the
                lines bare. Each label sits on
                its own line, just inside the lower edge of the view for a meridian and the left edge for a
                parallel, and a degree the display CRS cannot place there is **named in a warning** rather
                than dropped in silence.
            label_style: How each degree reads — `"decimal"` (the default, this tier's own `30°E` /
                `7.5°S` spelling, shared with the web tier) or `"dms"` for degrees/minutes/seconds
                through cleopatra's :class:`~cleopatra.styling.graticule.LonLatFormatter` (`30°00'00"E`).
                `None` (default) keeps the style the grid already carries on a *replacing* call, and is
                `"decimal"` on the call that creates it. A presentation choice, so unlike `labels` it is
                refused outright for an unknown value (see *Raises*) rather than negotiated against the frame.
            rotate: Degrees to rotate each label, or `None` to leave it horizontal (and, on a *replacing*
                call, to keep whatever rotation the grid already carries).
            name: The caller's own name for the layer, used as its id and its label on the call that
                **creates** it; ``None`` (default) generates one from the kind (#321). A *replacing*
                call cannot rename the layer, so one that names a different name **warns** rather than
                dropping it in silence (review R2-L3).
            visible: Whether the graticule is drawn. ``False`` builds it hidden **and** describes it
                hidden, so a switcher reading the figure agrees with the axes (#327). ``None`` (default)
                leaves the flag as it is: on the call that creates the layer that means drawn, and on a
                *replacing* call it means whatever the caller last chose, so restyling a hidden graticule
                does not put it back on screen (review R-L5).

        Returns:
            This map, so the call chains like every other layer builder on the tier
            (``m.graticule(spacing=30.0).set_global()``). It registers ``graticule-1`` and draws, which
            makes it a builder by every other test here; it used to hand back nothing, which broke the
            chain on the one tier whose `visible`/`name` contract is the most elaborate (L6).

            The grid itself is reached by id, and a graticule is the layer where the two spellings differ.
            `Scene.artist(layer_id)` hands back **what the drawer computed** — the list of projected
            polylines, 18 of them at the default spacing on an unframed (world) view, as `(N, 2)` arrays —
            because that is this drawer's value, and it answers that way even on a globe whose lines are not
            on the axes yet. What is *on* the axes is `Renderer.drawn[layer_id].artists`, and it is a
            different shape per frame. A flat map carries one `LineCollection` for the whole grid plus one
            `Text` per **labelled line**. Both the polylines and the labels track the *view* since #393: a
            framed view cuts the lines to the region it holds and places a degree on each line it can,
            whichever order the framing call and this one are written in. Measured on `Map(crs=4326)`, both
            orders:

            ```
            unframed, spacing=30                  polylines=18  LineCollection=1  Text=18
            framed THEN graticule, spacing=30     polylines= 9  LineCollection=1  Text=6
            graticule THEN framed, spacing=30     polylines= 9  LineCollection=1  Text=6
            unframed, spacing=60                  polylines= 9  LineCollection=1  Text=10
            framed THEN graticule, spacing=60     polylines= 5  LineCollection=1  Text=3
            graticule THEN framed, spacing=60     polylines= 5  LineCollection=1  Text=3
            labels=False, unframed                polylines=18  LineCollection=1
            labels=False, framed (either order)   polylines= 9  LineCollection=1
            ```

            ("framed" is `[-35, -5, 35, 65]`.) The two orders agree: a framing call re-cuts and re-labels a
            grid drawn before it to the same view a grid drawn after it is cut to. Before #393 the polyline
            counts did not clip — a framed grid carried the world's 18 (or 9) lines — and before R2-M2 the
            two orders' label counts differed, the second row of each pair carrying the first row's labels,
            placed against a view the figure had already left.

            A globe's grid is instead drawn by `apply_projection_frame` as one `Line2D` per
            polyline (measured: 18, and 0 artists before `render()`). `set_visible` and `remove_layer` act
            on that second list, so both reach every frame's grid. Neither spelling raises for a graticule
            this call built — the `KeyError` `Scene.artist` documents is for an id the figure does not hold.

        Warns:
            UserWarning: when ``spacing`` is given beside either step, which discards the step; when a
                *replacing* call names a ``name`` the layer does not already carry, which is discarded
                because the id is the one thing a replacement cannot change (review R2-L3); and when a
                degree label cannot be placed, which names it.

        Raises:
            ValueError: for a `label_style` other than `"decimal"` or `"dms"`, refused before
                anything is described; for `labels=True` on a `globe=True` map, which cannot carry them
                — see :meth:`_labels_asked`; and for a step that is not a finite number of degrees greater
                than zero, naming the keyword that carried it — see :func:`_checked_step`. `0` used to divide
                by zero inside the projection, ``nan`` and ``inf`` to come back as ``arange: cannot
                compute length``, and a **negative** step to describe a layer and draw an empty grid for
                it without a word (review R2-L4). Both refusals land before anything is described, so they
                cost the figure nothing.
            Exception: whatever computing the grid raises, after the description has been put back as it
                was. A figure must not name a layer that was not drawn, and a refused *replacement* must
                not restyle the graticule the map is still drawing (round 2, M1).

        Examples:
            - A flat map's grid is one collection, and every line in view carries its degree:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth import Map
                >>> m = Map(crs=4326)
                >>> _ = m.set_bounds([-35.0, -5.0, 35.0, 65.0])
                >>> _ = m.graticule(spacing=30.0)
                >>> sorted({text.get_text() for text in m.ax.texts})
                ['0°', '30°E', '30°N', '30°W', '60°N']
                >>> m.close()

                ```
            - The lines can be drawn bare:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth import Map
                >>> m = Map(crs=4326)
                >>> _ = m.graticule(spacing=60.0, labels=False)
                >>> len(m.ax.texts)
                0
                >>> m.close()

                ```
            - A replacing call keeps what it does not name: the grid is re-cut at 60 degrees and stays
              bare, and its parallels keep the step only the first call named:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth import Map
                >>> m = Map(crs=4326)
                >>> _ = m.set_bounds([-35.0, -5.0, 35.0, 65.0])
                >>> _ = m.graticule(lon_step=30.0, lat_step=45.0, labels=False)
                >>> _ = m.graticule(lon_step=60.0)
                >>> props = m._layer_tree.get(m._graticule_id).symbology.props
                >>> (props["lon_step"], props["lat_step"], props["labels"])
                (60.0, 45.0, False)
                >>> len(m.ax.texts)
                0
                >>> m.close()

                ```
            - A globe draws the grid unlabelled, and **refuses** `labels=True` rather than dropping them
              quietly — the default `labels=None` is what lets one line serve both frames:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth import Map
                >>> globe = Map(crs=4326, globe=True)
                >>> _ = globe.graticule(spacing=30.0)
                >>> len(globe.ax.texts)
                0
                >>> globe.graticule(spacing=30.0, labels=True)  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: graticule(labels=True) cannot place degree labels on a globe frame...
                >>> globe.close()

                ```
            - A degree the frame cannot place is **named in a warning**, not silently missing: a polar
              projection framed on a square puts most meridians' anchors outside the view:
                ```python
                >>> import warnings
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth import Map
                >>> m = Map(crs=3413)
                >>> _ = m.set_bounds([-3.0e6, -3.0e6, 3.0e6, 3.0e6])
                >>> with warnings.catch_warnings(record=True) as caught:
                ...     warnings.simplefilter("always")
                ...     _ = m.graticule(spacing=30.0)
                >>> message = str(caught[0].message)
                >>> message.split(":")[0]
                'graticule() could not place 8 degree label(s)'
                >>> "150°W" in message, "120°E" in message
                (True, True)
                >>> len(m.ax.texts)
                6
                >>> m.close()

                ```
        """
        # Read before anything is described: a replacing call keeps every option it does not name, and
        # the layer it replaces is the only record of what those options were.
        if label_style is not None and label_style not in ("decimal", "dms"):
            raise ValueError(
                f"graticule(label_style={label_style!r}) is not a label style: pass 'decimal' (the "
                "default, 30°E) or 'dms' (30°00'00\"E)."
            )
        carried = _GraticuleSteps.held_by(self._graticule_held())
        steps = _GraticuleSteps.asked(
            lon_step,
            lat_step,
            spacing,
            self._labels_asked(labels, carried),
            carried,
            window=None if self.globe else _view_window(self),
        )
        # label_style/rotate are presentation, not part of the step/label collapse, so they are settled
        # here with the same "a name the caller omits is kept from the replaced grid" rule: the caller's
        # value wins, else the replaced grid's, else the creating default.
        if label_style is not None:
            resolved_style = label_style
        elif carried is not None:
            resolved_style = carried.label_style
        else:
            resolved_style = "decimal"
        if rotate is not None:
            resolved_rotate: float | None = rotate
        elif carried is not None:
            resolved_rotate = carried.rotate
        else:
            resolved_rotate = None
        steps = steps._replace(label_style=resolved_style, rotate=resolved_rotate)
        edit = self._describe_graticule(steps.symbology(), name=name, visible=visible)
        # Described first, then drawn — but through the renderer directly rather than through
        # `Scene._draw`, because a second call replaces the layer it already has rather than adding one,
        # and the funnel only knows how to add. The undo the funnel owns is therefore spelled by the edit,
        # which is the only thing that knows which of the two shapes this call took.
        try:
            self._renderer.draw_layer(self.figure_spec, edit.held)
        except BaseException:
            edit.undo(self)
            raise
        return self

    def _labels_asked(
        self, labels: bool | None, carried: Optional["_GraticuleSteps"] = None
    ) -> bool:
        """Settle whether this graticule is labelled, refusing the frame that cannot carry labels.

        The one of :meth:`graticule`'s arguments that depends on the **frame** rather than on what the
        caller wrote, which is why it is settled here and not in :meth:`_GraticuleSteps.asked`.

        **Why a globe is refused rather than quietly left bare.** A globe's grid is drawn by cleopatra's
        ``apply_projection_frame``, which turns the axes off (``set_axis_off``) and gives a figure with no
        edge to hang a degree on: every meridian converges at the limb, where a label would sit on top of
        its neighbours, and the near side has no outer boundary a reader reads coordinates off. Placing a
        degree on a projected frame is generic matplotlib artistry and cleopatra already owns both the
        frame and the degree formatters it uses on its flat path, so that placement is the upstream ask
        recorded in #221 — not something to reimplement here. Until it lands, a call that asks for labels
        on a globe is told so by name; drawing the lines and dropping the labels in silence is the shape of
        defect this row exists to end.

        Args:
            labels: What the caller wrote — ``True``, ``False``, or ``None`` for "wherever this frame can".
            carried: What the graticule being *replaced* carries, or ``None`` on the call that creates it.
                A call that does not name ``labels`` is asking for a different spacing, not for the
                degrees of a deliberately bare grid to come back — the rule ``visible`` already follows
                (round 1, M7).

        Returns:
            Whether the lines are labelled: always ``False`` on a globe; otherwise what the caller asked
            for, else what the grid being replaced carried, else ``True``.

        Raises:
            ValueError: for ``labels=True`` on a ``globe=True`` map — whatever the replaced grid
                carried, because the refusal is about the frame and not about the layer.
        """
        if not self.globe:
            if labels is not None:
                return bool(labels)
            return True if carried is None else bool(carried.labels)
        if labels:
            raise ValueError(
                "graticule(labels=True) cannot place degree labels on a globe frame: the projection "
                "frame turns the axes off and its meridians converge at the limb, so there is no edge to "
                "place a degree on. Placing one there is cleopatra's to add (the upstream ask in "
                "Digital-Earth#221). Draw the globe's grid unlabelled — graticule() with no labels= does "
                "— or label a flat projected map instead (Map(crs=...) without globe=True)."
            )
        return False

    def _graticule_held(self) -> LayerSpec | None:
        """Return the graticule layer a next call would replace, or ``None`` for a creating call.

        Read by :meth:`graticule` for the options a replacing call inherits and by
        :meth:`_describe_graticule` for the layer it edits, so the two cannot disagree about which call
        this is.

        Returns:
            The described layer :attr:`_graticule_id` points at, or ``None`` when the map has no graticule
            — including when the id outlived its layer: ``_reset_layers`` clears the tree between
            animation frames while the lines themselves survive, so the membership test is what keeps the
            remembered id from raising here.
        """
        pointer = self._graticule_id
        if pointer is None or pointer not in self._layer_tree.ids:
            return None
        return self._layer_tree.get(pointer)

    def _describe_graticule(
        self,
        symbology: Symbology,
        *,
        name: str | None,
        visible: bool | None,
    ) -> _GraticuleEdit:
        """Describe the one graticule layer, replacing the map's own rather than adding a second.

        Split from :meth:`graticule` because the two halves answer to different things: this one is the
        description — which layer the map already has, what a replacement may and may not change — while its
        caller is the draw and the undo. Keeping them in one method is what put four of that method's
        branches at a nesting level they did not need (`python:S3776`).

        Args:
            symbology: What the graticule is drawn at, from :meth:`_GraticuleSteps.symbology`.
            name: The caller's own name for the layer, honoured only on the call that creates it.
            visible: Whether the graticule is drawn, or ``None`` to leave the flag as it is — which means
                drawn on a creating call, and whatever the caller last chose on a replacing one.

        Returns:
            The edit, carrying what it takes to put the description back if the draw then raises.

        Warns:
            UserWarning: when a *replacing* call names a ``name`` the layer does not already carry, which is
                discarded because the id is the one thing a replacement cannot change (review R2-L3).
                ``stacklevel=3`` so it still names the line that called ``graticule()``.
        """
        pointer = self._graticule_id
        was = self._graticule_held()
        if was is None:
            held = self._describe_layer(
                LayerRecord(
                    "graticule",
                    name=name,
                    visible=True if visible is None else visible,
                    symbology=symbology,
                )
            )
            self._graticule_id = held
            return _GraticuleEdit(held, None, pointer)
        held = was.id
        if name is not None and name != held:
            warnings.warn(
                f"graticule(name={name!r}) is discarded: this call replaces the graticule already "
                f"described as {held!r}, and a replacement keeps the id every caller holding it "
                "knows. Name it on the call that creates it.",
                UserWarning,
                stacklevel=3,
            )
        self._layer_tree = self._layer_tree.replace(
            with_fields(
                was,
                symbology=symbology,
                visible=was.visible if visible is None else visible,
            )
        )
        return _GraticuleEdit(held, was, pointer)

    def _frame(self) -> tuple:
        """Return the cached ``(boundary, xlim, ylim)`` for the display CRS (computed once per CRS).

        ``projection_frame`` reprojects a dense lon/lat sample of the whole sphere, so it is memoised here to
        avoid recomputing it for both ``set_global`` and ``_apply_frame``. The cache is keyed on the display
        CRS and recomputed only when the CRS changes.

        Returns:
            The ``(boundary_xy, (xmin, xmax), (ymin, ymax))`` tuple from
            :func:`digitalearth.static.view.projections.projection_frame` for the current display CRS — a closed
            ``(N, 2)`` boundary ring plus the projected x/y limits.
        """
        if self._frame_cache is None or self._frame_cache[0] != self.crs:
            self._frame_cache = (self.crs, projections.projection_frame(self.crs))
        return self._frame_cache[1]

    def set_global(self) -> Self:
        """Set the axes extent to the full projection domain (the whole globe/world).

        Returns:
            This map, so the call chains like :meth:`set_bounds`, which it frames through — it is that
            method with the whole projection domain for an argument.

        Examples:
            - The frame is the projection's own, and the call hands the map on:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth import Map
                >>> m = Map(crs=4326)
                >>> m.set_global() is m
                True
                >>> [float(value) for value in m.ax.get_xlim()]
                [-180.0, 180.0]
                >>> m.close()

                ```
        """
        _, xlim, ylim = self._frame()
        # `_frame` answers in matplotlib's pairs; `set_bounds` reads (west, south, east, north), so the
        # four values are re-ordered here rather than handed over in the order they arrived.
        return self.set_bounds([xlim[0], ylim[0], xlim[1], ylim[1]])

    def set_boundary(
        self,
        vertices: Any = None,
        *,
        radius: float | None = None,
        center: tuple[float, float] | None = None,
        n: int = 256,
        **boundary_kw: Any,
    ) -> Self:
        """Clip the map to a custom, non-rectangular frame boundary (PAR-D2).

        The cartopy ``GeoAxes.set_boundary`` capability for this tier: give a closed ring (``vertices``) or a
        ``radius`` for a circle, and at render time the data layers are clipped to that shape, the boundary is
        drawn as its outline, and the rectangular spines are turned off — the way a circular Arctic/Antarctic
        map is made on a polar-stereographic CRS. It reuses the same frame machinery the globe limb uses
        (``cleopatra.basemap.apply_projection_frame``).

        Like :meth:`inset`, this is an **imperative** view manipulation: it is applied when the figure is
        rendered/saved/shown and is **not** part of the declarative figure, so a map rebuilt from a stored
        figure comes back with the ordinary frame. It is refused on a globe map, which already clips to its
        limb.

        Args:
            vertices: A closed ring of ``(x, y)`` vertices in the display CRS's coordinates, or ``None`` to
                use ``radius`` instead. Exactly one of ``vertices`` / ``radius`` must be given.
            radius: Radius of a circular boundary in display-CRS units; ``None`` to use ``vertices``.
            center: Circle centre ``(x, y)`` in display-CRS units; ``None`` (default) uses the current frame
                centre (the midpoint of the axes limits), so frame the map first.
            n: Number of vertices to sample a circular boundary with.
            **boundary_kw: Patch keywords for the drawn outline (``edgecolor``, ``linewidth``, ``facecolor``…).

        Returns:
            This map, so the call chains.

        Raises:
            ValueError: on a globe map, when neither or both of ``vertices`` / ``radius`` are given, or when a
                ring has fewer than three vertices.

        Examples:
            - A circular boundary on a polar map is recorded and the call chains:
                ```python
                >>> import matplotlib
                >>> matplotlib.use("Agg")
                >>> from digitalearth.static import Map
                >>> m = Map(crs=3413)
                >>> _ = m.set_bounds([-3.0e6, -3.0e6, 3.0e6, 3.0e6])
                >>> m.set_boundary(radius=3.0e6) is m
                True
                >>> m.render()
                >>> m.ax.axison
                False
                >>> m.close()

                ```
        """
        if self.globe:
            raise ValueError(
                "set_boundary is for a flat projected map; a globe already clips to its limb"
            )
        if (vertices is None) == (radius is None):
            raise ValueError("set_boundary needs exactly one of vertices= or radius=")
        if radius is not None:
            if center is None:
                x0, x1 = self.ax.get_xlim()
                y0, y1 = self.ax.get_ylim()
                center = ((x0 + x1) / 2.0, (y0 + y1) / 2.0)
            angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=True)
            ring = np.column_stack(
                [
                    center[0] + radius * np.cos(angles),
                    center[1] + radius * np.sin(angles),
                ]
            )
        else:
            ring = np.asarray(vertices, dtype=float)
            if ring.ndim != 2 or ring.shape[1] != 2 or len(ring) < 3:
                raise ValueError(
                    "set_boundary vertices must be an (N, 2) ring with N >= 3"
                )
            if not np.allclose(ring[0], ring[-1]):
                ring = np.vstack([ring, ring[:1]])
        self._custom_boundary = (ring, dict(boundary_kw))
        self._framed = False  # a new boundary re-frames at the next render
        return self

    def _apply_frame(self) -> Any:
        """Draw the projection boundary + graticule and clip the layers to it (once, at render time).

        This is also where the graticule layer is handed the artists it owns. Its lines are computed when
        the layer is described and only put on the axes here, so the record its drawer returned carried
        none — and hiding or removing the layer reached nothing (round 2, N5).

        Returns:
            The boundary patch the frame put on the axes, or ``None`` when there was nothing to do — the
            map is flat, or the frame has already been applied. It is idempotent for that reason: a scene
            that is rendered, saved and shown frames itself once.
        """
        if self._framed:
            return None
        if self.globe:
            boundary, xlim, ylim = self._frame()
            graticule_lines = self._graticule_lines
            boundary_kw: dict[str, Any] | None = None
        elif self._custom_boundary is not None:
            # A flat map with a caller-set custom boundary (PAR-D2): clip to the ring and draw it, reusing the
            # same frame helper as the globe limb. The limits are the ring's own bounding box, and there is no
            # projection graticule to hand over (a flat map draws its grid at describe time, not here).
            boundary, boundary_kw = self._custom_boundary
            xlim = (float(boundary[:, 0].min()), float(boundary[:, 0].max()))
            ylim = (float(boundary[:, 1].min()), float(boundary[:, 1].max()))
            graticule_lines = None
        else:
            return None
        with artists_added(self.ax) as drawn_by_frame:
            patch = apply_projection_frame(
                self.ax,
                boundary_xy=boundary,
                xlim=xlim,
                ylim=ylim,
                graticule_lines=graticule_lines,
                boundary_kw=boundary_kw,
            )
        self._framed = True
        # Everything but the patch: `apply_projection_frame` adds the boundary and then one line per
        # graticule polyline, and the boundary is the *frame's* — hiding the grid must not take the globe's
        # outline with it.
        self._own_the_graticule(
            tuple(artist for artist in drawn_by_frame if artist is not patch)
        )
        return patch

    def _own_the_graticule(self, artists: tuple[Any, ...]) -> None:
        """Give the described graticule layer the artists the projection frame drew for it, and its flag.

        Args:
            artists: The line artists the frame added, in the order it added them.

        Note:
            This writes into the renderer's record of what it drew, which no public method reaches — every
            other layer's artists are known to its drawer, and a graticule's are not. A
            ``Renderer.attach_artists`` would be the tidier home for it.

            **The flag is applied here because this is the only place it can be.** ``Renderer.draw_layer``
            applies a layer's ``visible`` the moment its drawer returns, which for every other layer is the
            moment its artists exist. A graticule's do not: they are drawn by ``apply_projection_frame``,
            after the funnel has run and found nothing on the axes to toggle — so a grid built
            ``visible=False`` was described hidden and drawn visible (#333). Adopting the artists and
            applying the flag are one step for that reason, and the flag is read from the tree, exactly as
            the funnel reads it, so the two cannot answer differently.
        """
        layer_id = self._graticule_id
        if layer_id is None or not artists:
            return
        drawn = self._renderer.drawn.get(layer_id)
        if drawn is None:
            return
        self._renderer._drawn[layer_id] = with_fields(drawn, artists=artists)
        # Guarded on membership rather than caught: `_reset_layers` clears the tree between animation frames
        # while `_graticule_id` survives it, so the remembered id can outlive its layer — and `is_visible`
        # answers a missing id with a `KeyError`, which is not a question about visibility.
        if layer_id in self._layer_tree.ids and not self._layer_tree.is_visible(
            layer_id
        ):
            self._renderer.set_visible(layer_id, False)

    def render(self) -> None:
        """Apply the projection frame if this is a globe map (idempotent). Call before showing/saving."""
        self._apply_frame()

    def save(self, path: Union[str, "os.PathLike[str]"], **kwargs: Any) -> Path:
        """Apply the projection frame (for a globe map) then save the figure.

        Args:
            path: Destination file path; the extension picks the format matplotlib writes.
            **kwargs: Forwarded to :meth:`~digitalearth.static.core.scene.Scene.save` / ``Figure.savefig``.

        Returns:
            The path that was written, as a :class:`pathlib.Path`.
        """
        self._apply_frame()
        return super().save(path, **kwargs)

    def show(self) -> None:
        """Apply the projection frame (for a globe map) then show the figure."""
        self._apply_frame()
        super().show()
