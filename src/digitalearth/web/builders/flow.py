"""FlowMixin — particles that a wind or a current carries over the map.

A flow is two rasters, the speed to the east and to the north. pyramids traces the paths particles take through it, and
deck.gl draws a tail behind each as it moves. The page runs the clock, so the particles move in a notebook as on a saved
page, and Python sends no frames.
"""

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.arrays import component_bands, read_masked_band
from digitalearth.base.crs import declared_crs, is_geographic
from digitalearth.base.spec import DEFAULT_BAND, LayerSpec, Symbology
from digitalearth.web.builders.bigdata import _DEGREE, DECK_TYPE_KEY
from digitalearth.web.builders.deckrows import deck_drawn
from digitalearth.web.core.base import _require_layer_api, as_finite

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["FLOW_ROUND_KEY", "FlowMixin", "draw_streamlines"]

#: The key a flow's layer keeps the length of its round under, in seconds.
FLOW_ROUND_KEY = "flowRound"

#: How many particles a density of 1 lets loose.
_PARTICLES = 1000

#: The share of the grid a particle crosses while it is followed, when no duration is given.
_CROSSED = 0.2

#: The most corners a path keeps. A path traced through a fine grid has many more than a screen shows.
_CORNERS = 48


def _flow_field(u: Any, v: Any, band: int | Sequence[int]) -> Any:
    """Return the two components as the bands of one raster.

    Args:
        u: The raster of the speed to the east.
        v: The raster of the speed to the north.
        band: The 1-based band of each, or the two bands when they differ.

    Returns:
        A pyramids `Dataset` of two bands, on the grid of the components.

    Raises:
        ValueError: when the components are not on the same grid.
    """
    from pyramids.dataset import Dataset, GeoReference

    parts = [
        read_masked_band(raster, number)
        for raster, number in zip((u, v), component_bands(band))
    ]
    if parts[0].shape != parts[1].shape or not np.allclose(
        u.geotransform, v.geotransform
    ):
        raise ValueError(
            "streamlines() needs u and v on the same grid; "
            f"u has {parts[0].shape} cells from {tuple(u.geotransform)[::3]} and v {parts[1].shape} from "
            f"{tuple(v.geotransform)[::3]}. Bring one to the other with v.spatial.align(u)"
        )
    return Dataset.from_array(
        np.nan_to_num(np.stack(parts), nan=-9999.0),
        geo_ref=GeoReference(geo=u.geotransform, epsg=u.crs),
        no_data_value=-9999.0,
    )


def _average_speed(field: Any) -> float:
    """Return how fast a flow moves.

    Args:
        field: The flow, as :func:`_flow_field` returns it.

    Returns:
        The mean speed over the cells with a value, in metres per second.

    Raises:
        ValueError: when nothing moves.
    """
    u, v = (read_masked_band(field, number) for number in (1, 2))
    speed = np.hypot(u, v)
    average = float(np.nanmean(speed)) if np.isfinite(speed).any() else 0.0
    if average <= 0:
        raise ValueError("streamlines(): the field stands still, so there is no path")
    return average


def _crossing_time(field: Any, speed: float) -> float:
    """Return how long a particle takes to cross a fifth of a flow.

    Args:
        field: The flow, as :func:`_flow_field` returns it.
        speed: How fast the particle moves, in metres per second.

    Returns:
        The time in seconds.
    """
    _, width, _, top, _, height = field.geotransform
    across, down = width * field.columns, height * field.rows
    if is_geographic(declared_crs(field)):
        middle = np.radians(top + down / 2)
        across, down = across * _DEGREE * np.cos(middle), down * _DEGREE
    return _CROSSED * float(np.hypot(across, down)) / speed


def _starts(field: Any, count: int) -> Any:
    """Return places at random where a flow is known.

    pyramids can choose them too, but at most one for each cell and in its middle, which shows on a coarse grid.

    Args:
        field: The flow, as :func:`_flow_field` returns it.
        count: How many places.

    Returns:
        The points, in the CRS of the flow.
    """
    from pyramids.feature import FeatureCollection

    chance = np.random.default_rng(0)
    u, v = (read_masked_band(field, number) for number in (1, 2))
    rows, columns = np.nonzero(np.isfinite(u) & np.isfinite(v))
    cell = chance.integers(0, len(rows), count)
    across, down = (
        columns[cell] + chance.random(count),
        rows[cell] + chance.random(count),
    )
    left, right, tilt, top, turn, below = field.geotransform
    x = left + across * right + down * tilt
    y = top + across * turn + down * below
    return FeatureCollection.from_xyz(x, y, crs=field.crs)


def _turns(longitudes: Any) -> list[int]:
    """Return how far to move a path so that a viewer on either side of the date line sees it.

    Args:
        longitudes: The longitudes of its corners. A grid can count them from 0 to 360, and the map has no place at 270.

    Returns:
        The degrees to add: one number, or two for a path that crosses the date line.

    Examples:
        - A path at 90 degrees west, and one that crosses the date line:
            ```python
            >>> from digitalearth.web.builders.flow import _turns
            >>> _turns([270.0, 280.0]), _turns([175.0, 185.0])
            ([-360], [0, -360])

            ```
    """
    first, last = (
        int(np.floor((end + 180) / 360)) for end in (min(longitudes), max(longitudes))
    )
    return [-360 * turn for turn in range(first, last + 1)]


def _staggered(lines: Any, duration: float, trail: float) -> list[dict[str, Any]]:
    """Spread the starts of the paths over a round of the clock, so that particles come and go all the time.

    Args:
        lines: The paths, with a `timestamps` column that counts the seconds since each started.
        duration: The length of a round, in seconds.
        trail: How long the tail behind a particle lasts, in seconds.

    Returns:
        A row for each path as deck.gl takes it, its `path` and its `timestamps`. One that is still under way when the
        round ends has a second row, which lets it finish in the next, and so has one that crosses the date line.
    """
    starts = np.random.default_rng(0).uniform(0, duration, len(lines))
    rows = []
    for shape, times, start in zip(lines.geometry, lines["timestamps"], starts):
        every = max(1, -(-(len(times) - 1) // _CORNERS))
        # The last corner stays, because it says where and when the path ends.
        kept = np.unique(np.append(np.arange(0, len(times), every), len(times) - 1))
        corners = np.asarray(shape.coords)[kept, :2]
        # A path from a grid in metres jumps from 180 to -180, and would be drawn round the world.
        corners[:, 0] = np.unwrap(corners[:, 0], period=360)
        moments = np.round(np.asarray(times, dtype=float)[kept] + start, 2)
        for shift in (0.0, duration):
            shown = np.flatnonzero(
                (moments - shift >= -trail) & (moments - shift <= duration)
            )
            if shown.size == 0:
                continue
            # One more at each side: the clock stops between two corners.
            part = slice(max(shown[0] - 1, 0), shown[-1] + 2)
            played = np.round(moments[part] - shift, 2).tolist()
            for turn in _turns(corners[part, 0]):
                path = np.round(corners[part] + [turn, 0], 6).tolist()
                rows.append({"path": path, "timestamps": played})
    return rows


def draw_streamlines(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the deck.gl `TripsLayer` a flow layer describes.

    Args:
        web_map: The map being drawn, whose display CRS the paths are placed in.
        data: The two components, eastward first, as rasters or as paths to them.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` on the deck route.

    Raises:
        ValueError: when the components are not on the same grid, or nothing moves.
    """
    _require_layer_api()
    props = layer.symbology.props
    u, v = (web_map._opened(part) for part in data)
    field = _flow_field(u, v, props.get("band", DEFAULT_BAND))
    speed = _average_speed(field)
    duration = props.get("duration") or _crossing_time(field, speed)
    lines = field.vector.trace_streamlines(
        seeds=_starts(field, max(1, round(_PARTICLES * props.get("density", 1.0)))),
        duration=duration,
    )
    placed = web_map._display_gdf(lines, method="streamlines")
    trail = duration * props.get("trail", 0.25)
    template = {
        DECK_TYPE_KEY: "TripsLayer",
        "getPath": "@@=path",
        "getTimestamps": "@@=timestamps",
        "getColor": list(props.get("color") or (37, 99, 235)),
        "getWidth": float(props.get("width", 2.0)),
        "widthUnits": "pixels",
        "capRounded": True,
        "trailLength": trail,
        "currentTime": 0.0,
        # Not deck.gl's: how long a round of the clock is, which the page asks of whoever starts it.
        FLOW_ROUND_KEY: duration,
    }
    return deck_drawn(layer, template, _staggered(placed, duration, trail))


class FlowMixin(_MixinBase):
    """Capability mixin for flows: a wind or a current, drawn by what it carries."""

    def streamlines(
        self,
        u: Any,
        v: Any,
        *,
        band: int | Sequence[int] = DEFAULT_BAND,
        density: float = 1.0,
        duration: float | None = None,
        trail: float = 0.25,
        color: Sequence[int] = (37, 99, 235),
        width: float = 2.0,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Let particles drift through a wind or a current, each with a tail that shows where it came from.

        The paths are traced once, from the field as it is, and the page plays them over and over: in a notebook as on a
        saved page, without :meth:`~digitalearth.web.output.export.ExportMixin.play`. Put them over a :meth:`field` of
        the speed to show how strong the flow is. The grid can count its longitudes from -180 to 180 or from 0 to 360.

        Args:
            u: The speed to the east in metres per second: a pyramids `Dataset`, or a path or URL to a raster. A figure
                with a flow cannot be written down yet, because a layer names one source and this one has two.
            v: The speed to the north, on the same grid.
            band: The 1-based band of each component. Two numbers are the band of `u` and that of `v`, for a file that
                holds both.
            density: How many particles there are, in `(0, 1]`. `1.0` lets loose 1,000.
            duration: How long a particle is followed, in seconds of the flow. It takes ten seconds on the screen
                whatever this is, so a longer one makes the particles go further and look faster. `None` lets one of
                average speed cross a fifth of the grid.
            trail: How much of that time the tail behind a particle lasts, in `(0, 1]`.
            color: The RGB colour of the particles, 0 to 255 each.
            width: The width of the tails, in pixels.
            name: The layer's id; `None` numbers it `streamlines-1`, `streamlines-2`, …
            visible: Whether the layer starts drawn.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when `density`, `duration` or `trail` is out of range, the components are not on the same grid,
                `band` names more than two, or nothing moves.

        Examples:
            - The wind over Europe on 14 April 2010, from a file whose band 22 is the northward wind:
                ```python
                >>> from digitalearth.web import WebMap
                >>> wind = "examples/data/europe_wind_april_2010.tif"
                >>> m = WebMap().streamlines(wind, wind, band=(1, 22), name="wind")
                >>> m.layer_ids
                ['wind']

                ```
            - Two components that do not cover the same cells are refused:
                ```python
                >>> import numpy as np
                >>> from pyramids.dataset import Dataset, GeoReference
                >>> from digitalearth.web import WebMap
                >>> def speed(cells):
                ...     grid = GeoReference(top_left_corner=(0, 50), cell_size=1.0, epsg=4326)
                ...     return Dataset.from_array(np.ones((cells, cells)), geo_ref=grid)
                >>> WebMap().streamlines(speed(4), speed(5))  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: streamlines() needs u and v on the same grid; ...

                ```

        See Also:
            digitalearth.web.builders.bigdata.BigDataMixin.trips: plays paths that are known, such as those of ships.
        """
        _require_layer_api()
        for number, says in ((density, "density"), (trail, "trail")):
            if not 0 < number <= 1:
                raise ValueError(
                    f"streamlines({says}=) takes a share above 0 and up to 1; got {number!r}"
                )
        if (
            duration is not None
            and as_finite(duration, "duration", "streamlines()") <= 0
        ):
            raise ValueError(
                f"streamlines(duration=) takes a number of seconds above 0; got {duration!r}"
            )
        self._index_layer(
            self._layer_id("streamlines", name),
            name,
            kind="streamlines",
            visible=visible,
            # Opened here, as the other tiers do: they draw a pair of rasters, not of paths.
            source=(self._opened(u), self._opened(v)),
            symbology=Symbology(
                props={
                    "band": list(component_bands(band)),
                    "density": float(density),
                    "duration": None if duration is None else float(duration),
                    "trail": float(trail),
                    "color": list(color),
                    "width": float(width),
                }
            ),
        )
        return self
