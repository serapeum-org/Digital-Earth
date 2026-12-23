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

#: The columns the drawer adds for the arrows, kept out of the tooltip.
_IS_LAST, _HEADING = "track_is_last", "track_heading"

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
    named = [name for name in (track, time, heading, color) if name]
    missing = [name for name in named if name not in gdf.columns]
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
    # A step stands when both its ends are kept, so a filtered track has a gap and not a short cut.
    frame = frame[frame[KEPT] & (before[KEPT] == True)]  # noqa: E712 - missing at the start of a track
    frame[_IS_LAST] = ~frame.duplicated(track, keep="last")
    frame[_HEADING] = frame[heading].astype("float64") if heading else np.nan
    steps = frame
    if steps.empty:
        raise NothingToDraw(
            f"tracks(): no value of {track!r} has two positions to join"
        )
    shown = list(dict.fromkeys(name for name in named if name))
    return steps[["x0", "y0", "x1", "y1", *shown, _IS_LAST, _HEADING]]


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
        from bokeh.models import CDSView, IndexFilter, Scatter

        figure, source = plot.state, plot.handles["source"]
        steps = plot.handles["glyph_renderer"]
        data = {key: np.asarray(values) for key, values in source.data.items()}
        # The direction on the figure, unless the data gives one. Web Mercator keeps angles, so a compass heading
        # is the same angle on the map.
        across = data["x1"].astype("float64") - data["x0"].astype("float64")
        up = data["y1"].astype("float64") - data["y0"].astype("float64")
        given = data[_HEADING].astype("float64")
        clockwise = np.where(np.isnan(given), np.degrees(np.arctan2(across, up)), given)
        source.data["track_angle"] = -np.radians(clockwise)
        rows = np.flatnonzero(data[_IS_LAST]) if where == "end" else range(len(given))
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

    gv, hv = _require_holoviz()
    props = held_props(interactive_map, layer)
    steps = track_steps(interactive_map._display_gdf(data, method="tracks"), props)
    ends = ["x0", "y0", "x1", "y1"]
    others = [name for name in steps.columns if name not in ends]
    element = gv.Segments(
        steps, kdims=ends, vdims=others, crs=gv.util.process_crs(interactive_map.crs)
    )
    common: dict[str, Any] = {"line_width": 2}
    if props.get("color"):
        common.update(color=props["color"], cmap=props.get("cmap"), colorbar=True)
    common.update(dict(props.get("opts") or {}))
    from bokeh.models import HoverTool

    # A tool of our own rather than HoloViews' `hover_tooltips`: GeoViews expects two coordinates there, and a step
    # has four.
    shown = [name for name in others if name not in (_IS_LAST, _HEADING)]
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
            arrows: `"end"` for one arrow per track, at its last position, `"all"` for one per step, or `"none"`.
            cmap: The colormap for `color`.
            name: The caller's own name for the layer, used as its id and its label; `None` generates one.
            visible: Whether the layer is drawn.
            **opts: Extra HoloViews style options, such as `line_width` or `clim`.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when a named column is not there.
            ValueError: for an unknown `arrows`, or when no track has two positions.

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
                    "arrows": arrows,
                    "cmap": describe(held, "cmap", cmap, cmap_name(cmap)),
                    "opts": described_opts,
                },
            ),
        )
