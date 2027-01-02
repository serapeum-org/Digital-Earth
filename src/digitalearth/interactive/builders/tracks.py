"""TrackMixin — the paths of ships, vehicles, birds and storms, with where they are heading.

`trajectory` shades millions of positions into a density. `tracks` is for the tens or hundreds of paths a reader follows
one by one: each step can have its own colour, an arrow shows the direction, and the tooltip reads one step.
"""

from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.points import PointArrays
from digitalearth.base.spec import Encoding, LayerSpec, Symbology
from digitalearth.interactive.core.base import (
    _require_holoviz,
    _skips_off_limb,
    cmap_name,
    describe,
    describe_opts,
    held_props,
)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

#: Where arrows may stand: at the end of each track, at every step, or nowhere.
ARROWS = ("end", "all", "none")

#: The columns the drawer adds for the arrows, kept out of the tooltip. `_TRACK` repeats the track id so the
#: arrow hook can carry a stopped step's direction forward within its own track and no further.
_IS_LAST, _HEADING, _TRACK = "track_is_last", "track_heading", "track_group"

#: The column that says which positions a filter keeps.
KEPT = "track_position_is_kept"


def track_steps(gdf: Any, props: Any) -> Any:
    """Turn ordered positions into one row per step from a position to the next.

    Args:
        gdf: The positions, as points in the display CRS.
        props: The layer's properties: the columns that name the track, order it, colour it and give its heading.

    Returns:
        A table with the two ends of each step, the columns of the position it leads to, and what the arrows need.

    Raises:
        KeyError: when a named column is not there.
        ValueError: when no track has two positions.
    """
    import pandas as pd

    from digitalearth.interactive.render.renderer import NothingToDraw

    track, time = props["track"], props.get("time")
    heading, color = props.get("heading"), props.get("color")
    speed_unit = props.get("speed_unit")
    named = [name for name in (track, time, heading, color) if name]
    # `speed` and `heading` are measured when `speed_unit` is set, so a `color="speed"` naming one of them is not
    # a missing column; a column the data already holds under either name would mix measured with given values.
    measured = ("speed", "heading") if speed_unit else ()
    if speed_unit:
        if not time:
            raise ValueError(
                "tracks(): speed_unit needs a time= to measure each step over"
            )
        clash = [name for name in measured if name in gdf.columns]
        if clash:
            raise ValueError(
                f"tracks(): speed_unit cannot measure {clash}; the data already has that column, and "
                "measured and given values must not be mixed"
            )
    missing = [
        name for name in named if name not in gdf.columns and name not in measured
    ]
    if missing:
        raise KeyError(f"tracks(): no column {missing}; there are {list(gdf.columns)}")
    points = PointArrays.from_features(gdf, centroids=False)
    frame = pd.DataFrame(gdf.drop(columns=gdf.geometry.name)).assign(
        x1=points.x, y1=points.y
    )
    frame = frame[np.isfinite(points.x) & np.isfinite(points.y)]
    # A stable sort by track alone keeps the rows of each in the order they came, when no time is given.
    frame = frame.sort_values([track, time] if time else [track], kind="stable")
    if KEPT not in frame:
        frame[KEPT] = True
    before = frame.groupby(track, sort=False)[["x1", "y1", KEPT]].shift()
    frame = frame.assign(x0=before["x1"], y0=before["y1"])
    if speed_unit:
        # The previous position's time, so each step knows how long it took; carried past the filter below.
        frame["_track_t0"] = frame.groupby(track, sort=False)[time].shift()
    # A step stands when both its ends are kept, so a filtered track has a gap and not a short cut.
    frame = frame[frame[KEPT] & (before[KEPT] == True)]  # noqa: E712 - missing at the start of a track
    frame[_IS_LAST] = ~frame.duplicated(track, keep="last")
    frame[_HEADING] = frame[heading].astype("float64") if heading else np.nan
    frame[_TRACK] = frame[track]
    if speed_unit:
        _measure_motion(frame, time, gdf.crs, speed_unit)
    steps = frame
    if steps.empty:
        raise NothingToDraw(
            f"tracks(): no value of {track!r} has two positions to join"
        )
    shown = list(dict.fromkeys(name for name in named if name))
    shown += [name for name in measured if name not in shown]
    return steps[["x0", "y0", "x1", "y1", *shown, _IS_LAST, _HEADING, _TRACK]]


def _measure_motion(frame: Any, time: str, crs: Any, unit: str) -> None:
    """Add measured `speed` and `heading` columns to each step, in place.

    Args:
        frame: The steps, with `x0`/`y0`/`x1`/`y1` in the display CRS, the step's own time under `time` and the
            previous position's time under `_track_t0`.
        time: The name of the time column.
        crs: The display CRS the step coordinates are in; the geodesic measurement reprojects it to geographic.
        unit: The speed unit passed to :func:`~digitalearth.base.motion.step_motion`.
    """
    from pyramids.feature import FeatureCollection

    from digitalearth.base.motion import step_motion

    elapsed = frame[time] - frame["_track_t0"]
    seconds = (
        elapsed.dt.total_seconds()
        if elapsed.dtype.kind == "m"
        else elapsed.astype("float64")
    )
    # `from_xyz` is pyramids' array-native point builder, so the tier reaches its geodesy without importing a
    # GIS competitor; a projected display CRS is reprojected to geographic inside the geodesic methods.
    start = FeatureCollection.from_xyz(
        frame["x0"].to_numpy(), frame["y0"].to_numpy(), crs=crs
    )
    end = FeatureCollection.from_xyz(
        frame["x1"].to_numpy(), frame["y1"].to_numpy(), crs=crs
    )
    frame["speed"], frame["heading"] = step_motion(
        start, end, seconds.to_numpy(), unit=unit
    )


def arrow_hook(where: str, pixels: float) -> Any:
    """Return the HoloViews hook that puts an arrow head where a step ends.

    Args:
        where: `"end"` for the last step of each track, `"all"` for every step.
        pixels: The size of a head.

    Returns:
        A hook, as `.opts(hooks=[...])` takes.
    """

    def draw(plot: Any, _element: Any) -> None:
        """Add the heads once, on the very data the steps are drawn from."""
        import pandas as pd
        from bokeh.models import CDSView, IndexFilter, Scatter

        figure, source = plot.state, plot.handles["source"]
        steps = plot.handles["glyph_renderer"]
        data = {key: np.asarray(values) for key, values in source.data.items()}
        # The direction of the drawn step, unless the data gives a heading. Web Mercator keeps angles, so this
        # screen direction is the compass heading too.
        across = data["x1"].astype("float64") - data["x0"].astype("float64")
        up = data["y1"].astype("float64") - data["y0"].astype("float64")
        given = data[_HEADING].astype("float64")
        # A stopped step has no direction of its own (`arctan2(0, 0)` would be a misleading north), so it takes
        # the last heading its own track had — a stopped ship keeps pointing the way it last went. Movement is
        # the displacement magnitude being positive (avoids a float equality test; S1244).
        moved = np.hypot(across, up) > 0.0
        drawn = np.where(moved, np.degrees(np.arctan2(across, up)), np.nan)
        carried = pd.Series(drawn).groupby(pd.Series(data[_TRACK])).ffill().to_numpy()
        clockwise = np.where(np.isnan(given), carried, given)
        source.data["track_angle"] = -np.radians(clockwise)
        # A track that never moved has no direction at all and is left without an arrow.
        drawable = ~np.isnan(clockwise)
        chosen = (
            np.asarray(data[_IS_LAST], dtype=bool)
            if where == "end"
            else np.ones(len(given), dtype=bool)
        )
        rows = np.flatnonzero(chosen & drawable)
        view = CDSView(filter=IndexFilter([int(row) for row in rows]))
        tag = f"arrows:{source.id}"
        found = figure.select({"tags": tag})
        if found:
            found[0].view = view
            return
        heads = Scatter(
            x="x1",
            y="y1",
            angle="track_angle",
            marker="triangle",
            size=pixels,
            line_color=None,
            fill_color=steps.glyph.line_color,
            fill_alpha=steps.glyph.line_alpha,
        )
        drawn = figure.add_glyph(source, heads, view=view, tags=[tag])
        drawn.visible = steps.visible
        steps.js_link("visible", drawn, "visible")

    return draw


def draw_tracks(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the steps a described track layer asks for.

    Args:
        interactive_map: The map being drawn.
        data: The positions.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer`.
    """
    from digitalearth.interactive.render.renderer import DrawnLayer

    _, hv = _require_holoviz()
    shapes, where = interactive_map._shapes()
    props = held_props(interactive_map, layer)
    steps = track_steps(interactive_map._display_gdf(data, method="tracks"), props)
    ends = ["x0", "y0", "x1", "y1"]
    others = [name for name in steps.columns if name not in ends]
    element = shapes.Segments(steps, kdims=ends, vdims=others, **where)
    common: dict[str, Any] = {"line_width": 2}
    if props.get("color"):
        common.update(color=props["color"], cmap=props.get("cmap"), colorbar=True)
    common.update(dict(props.get("opts") or {}))
    from bokeh.models import HoverTool

    # A tool of our own rather than HoloViews' `hover_tooltips`: GeoViews expects two coordinates there, and a step
    # has four.
    shown = [name for name in others if name not in (_IS_LAST, _HEADING, _TRACK)]
    clean = hv.core.util.dimension_sanitizer
    dates = {name for name in shown if steps[name].dtype.kind == "M"}
    tooltip = HoverTool(
        tooltips=[
            (name, f"@{{{clean(name)}}}" + ("{%F %T}" if name in dates else ""))
            for name in shown
        ],
        formatters={f"@{{{clean(name)}}}": "datetime" for name in dates},
    )
    bokeh: dict[str, Any] = {"tools": [tooltip]}
    if props["arrows"] != "none":
        pixels = 5 + 3 * float(common["line_width"])
        bokeh["hooks"] = [
            *(common.pop("hooks", None) or []),
            arrow_hook(props["arrows"], pixels),
        ]
    element = interactive_map._styled(element, common=common, bokeh=bokeh)
    return DrawnLayer(element=element, style=common)


class TrackMixin(_MixinBase):
    """Paths through ordered positions.

    A capability mixin of :class:`~digitalearth.interactive.map.InteractiveMap`: it is only ever composed into that
    map class, never instantiated or subclassed on its own.
    """

    @_skips_off_limb
    def tracks(
        self,
        features: Any,
        track: str,
        *,
        time: str | None = None,
        color: str | None = None,
        heading: str | None = None,
        speed_unit: str | None = None,
        arrows: str = "end",
        cmap: str = "viridis",
        name: str | None = None,
        visible: bool = True,
        **opts: Any,
    ) -> Self:
        """Join ordered positions into tracks, with an arrow for the direction.

        Args:
            features: A point `FeatureCollection`, one row per position; reprojected through pyramids.
            track: The column that says which track a position belongs to.
            time: The column the positions of a track are ordered by. `None` keeps the order of the rows.
            color: A numeric column to colour each step by, such as the speed. A step takes the value of the
                position it leads to.
            heading: The column holding the heading, in degrees clockwise from north. `None` points each arrow along
                its step.
            speed_unit: Measure each step from its positions and times instead of reading them from the data.
                One of `"m/s"`, `"km/h"`, `"mph"` or `"kn"`. It adds a `speed` and a `heading` column to every
                step and to the tooltip, so `color="speed"` works on data that has neither. It needs `time=`, and
                it is refused if the data already has a `speed` or `heading` column, so measured and given values
                are never mixed. The measured heading is the forward bearing of the shortest ground path, which on
                a long step is not the straight line on the map, so it goes in the tooltip and does not turn the
                arrow; `heading=` still does.
            arrows: `"end"` for one arrow per track, at its last position, `"all"` for one per step, or `"none"`.
                A stopped step keeps the heading of the last step of its track that moved, so a halted track still
                points the way it last went; a track that never moved gets no arrow.
            cmap: The colormap for `color`.
            name: The caller's own name for the layer, used as its id and its label; `None` generates one.
            visible: Whether the layer is drawn.
            **opts: Extra HoloViews style options, such as `line_width` or `clim`.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when a named column is not there.
            ValueError: for an unknown `arrows`; for a `speed_unit` with no `time=`, an unknown `speed_unit`, or
                one on data that already has a `speed` or `heading` column; or when no track has two positions.

        Note:
            A track with one position has no step and is not drawn, and a filter on positions leaves a gap. One that crosses the 180th meridian is drawn the
            long way round.

        Examples:
            - Ships coloured by their speed:
                ```python
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap().tracks(                              # doctest: +SKIP
                ...     positions, "mmsi", time="seen", color="speed", heading="course"
                ... )

                ```

        See Also:
            trajectory: the density of millions of positions.
        """
        if arrows not in ARROWS:
            raise ValueError(f"arrows={arrows!r} is not one of {list(ARROWS)}")
        self._require_vector(features, "tracks")  # type: ignore[attr-defined]
        held: dict[str, Any] = {}
        described_opts = describe_opts(held, opts)
        return self.add_layer(
            None,
            name=name,
            visible=visible,
            kind="lines",
            source=features,
            held=held,
            symbology=Symbology(
                encodings=(
                    {"color": Encoding.by_field("color", color)} if color else {}
                ),
                props={
                    "via": "tracks",
                    "track": track,
                    "time": time,
                    "color": color,
                    "heading": heading,
                    "speed_unit": speed_unit,
                    "arrows": arrows,
                    "cmap": describe(held, "cmap", cmap, cmap_name(cmap)),
                    "opts": described_opts,
                },
            ),
        )
