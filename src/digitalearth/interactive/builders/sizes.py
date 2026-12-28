"""What a point's size can stand for: a column's value, or a distance on the ground.

`points(size=6)` is a number of screen pixels, on every tier. The two value types here say something else on
purpose, so a call reads as what it does: `size=SizeBy("population")` or `size=GroundRadius(500)`.
"""

from dataclasses import dataclass, replace
from typing import Any, cast

import numpy as np

from digitalearth.base.bigdata import refuse_complex_polygons
from digitalearth.base.crs import is_geographic, is_web_mercator
from digitalearth.base.spec import Encoding, LayerSpec, Scale, Symbology
from digitalearth.interactive.core.base import (
    _require_holoviz,
    free_axes,
    held_props,
)

__all__ = ["GroundRadius", "SizeBy"]

#: The column of pixel sizes the drawer adds beside the caller's own. It is kept out of the tooltip.
PIXELS = "marker size (px)"

#: How far apart the same place is on the axis, one turn round a Web Mercator world.
_MERCATOR_TURN = 2 * np.pi * 6378137.0


@dataclass(frozen=True)
class SizeBy:
    """Size each marker by a column, stretched into a range of pixels.

    Attributes:
        column: The numeric column.
        pixels: The smallest and the largest marker, as diameters in screen pixels.
        legend: Whether a key beside the map shows which size means which value.

    Raises:
        ValueError: when `column` is empty, or `pixels` is not two positive numbers, the smaller one first.

    Examples:
        - The column's lowest value gets the smallest marker:
            ```python
            >>> from digitalearth.interactive import SizeBy
            >>> encoding = SizeBy("population", pixels=(4, 24)).encoding([10.0, 20.0, 30.0])
            >>> encoding.resolve([10.0, 20.0, 30.0])
            [4.0, 14.0, 24.0]

            ```
    """

    column: str
    pixels: tuple[float, float] = (4.0, 24.0)
    legend: bool = True

    def __post_init__(self) -> None:
        """Check the column and the range; see the class for what is refused."""
        if not isinstance(self.column, str) or not self.column:
            raise ValueError(f"SizeBy needs a column name; got {self.column!r}")
        low, high = self.pixels
        if not 0 < low < high:
            raise ValueError(
                f"SizeBy pixels must be (smallest, largest), both positive; got {self.pixels!r}"
            )

    def encoding(self, values: Any) -> Encoding:
        """Return the size channel for a column that holds these values.

        Args:
            values: The column.

        Returns:
            The encoding every tier's size channel is described by: the column, its limits and the pixels.

        Raises:
            ValueError: when the column holds no finite number.
        """
        numbers = np.asarray(values, dtype="float64")
        numbers = numbers[np.isfinite(numbers)]
        if numbers.size == 0:
            raise ValueError(f"column {self.column!r} holds no number to size by")
        low, high = float(numbers.min()), float(numbers.max())
        # One value throughout still needs a scale with some width, and then draws the smallest marker.
        return Encoding.by_field(
            "size",
            self.column,
            scale=Scale.from_limits(low, high if high > low else low + 1.0),
            output_range=(float(self.pixels[0]), float(self.pixels[1])),
        )

    def described(self, symbology: Symbology, frame: Any) -> Symbology:
        """Return a point layer's description with this size in it.

        Args:
            symbology: The description without a size.
            frame: The points, whose column says how far the pixels are stretched.

        Returns:
            The description.
        """
        return replace(
            symbology,
            encodings={
                **symbology.encodings,
                "size": self.encoding(frame[self.column]),
            },
            props={**symbology.props, "size_key": self.legend},
        )


@dataclass(frozen=True)
class GroundRadius:
    """Draw each point as a circle with this radius on the ground, so it grows as the map zooms in.

    Attributes:
        metres: One radius for every point, or the name of a column holding one each. A row whose radius is
            missing or not positive is left out.

    Raises:
        ValueError: when `metres` is neither a positive number nor a column name.

    Examples:
        - A sampling radius of half a kilometre:
            ```python
            >>> from digitalearth.interactive import GroundRadius
            >>> GroundRadius(500).metres
            500

            ```
    """

    metres: float | str

    def __post_init__(self) -> None:
        """Check the radius; see the class for what is refused."""
        if isinstance(self.metres, str):
            valid = bool(self.metres)
        else:
            valid = not isinstance(self.metres, bool) and np.isfinite(self.metres)
            valid = valid and self.metres > 0
        if not valid:
            raise ValueError(
                f"GroundRadius needs a positive number of metres or a column name; got {self.metres!r}"
            )

    def described(self, symbology: Symbology, _frame: Any) -> Symbology:
        """Return a point layer's description with this radius in it.

        Args:
            symbology: The description without a size.
            _frame: Unused — the radius is read as the layer is drawn. Taken so both sizes are asked alike.

        Returns:
            The description, drawn by :func:`draw_footprint`.
        """
        recorded = {"via": "footprint", "radius": self.metres}
        return replace(symbology, props={**symbology.props, **recorded})


def ground_circles(
    lon: np.ndarray, lat: np.ndarray, radii: np.ndarray, crs: Any
) -> list[np.ndarray]:
    """Return one circle per point as a ring in the display CRS.

    Args:
        lon: The centres' longitudes.
        lat: The centres' latitudes.
        radii: The radius of each, in metres.
        crs: The display CRS.

    Returns:
        An `(n, 2)` ring per point, in the points' order. cleopatra builds the circles and pyramids moves them.
    """
    from cleopatra.basemap.solar import tissot_circles
    from pyramids.base.crs import reproject_coordinates

    rings: list[Any] = [None] * len(lon)
    # cleopatra takes one radius per call, so the points are drawn a radius at a time.
    for radius in np.unique(radii):
        (rows,) = np.nonzero(radii == radius)
        circles = tissot_circles(lon[rows], lat[rows], float(radius), n=65)
        for row, circle in zip(rows, circles, strict=True):
            rings[row] = circle
    corners = np.concatenate(rings)
    turn: float | None = None  # how far apart a CRS draws one meridian from itself
    if is_geographic(crs):
        x, y, turn = corners[:, 0], corners[:, 1], 360.0
    else:
        x, y = reproject_coordinates(
            corners[:, 0].tolist(),
            corners[:, 1].tolist(),
            from_crs=4326,
            to_crs=crs,
            precision=None,
        )
        if is_web_mercator(crs):
            turn = _MERCATOR_TURN
    moved = np.column_stack([x, y]).reshape(len(rings), -1, 2)
    if turn is not None:
        # A circle over the 180th meridian comes back with one half at each end of the world.
        first = moved[:, :1, 0]
        moved[:, :, 0] = first + (moved[:, :, 0] - first + turn / 2) % turn - turn / 2
    return list(moved)


def size_channel(layer: LayerSpec, hv_type: str) -> Encoding | None:
    """Return what sizes a layer's markers by column.

    Args:
        layer: The layer's description.
        hv_type: What it is drawn as.

    Returns:
        The size channel, or `None` for anything but markers, and for a size that is one number for all of them:
        that is in the style already.
    """
    size = layer.symbology.encodings.get("size")
    if hv_type != "Points" or size is None or size.field is None:
        return None
    return size


def size_options(
    common: dict[str, Any], encoding: Encoding, *, key: bool
) -> dict[str, Any]:
    """Return the Bokeh options that size an element's markers, and name the size in its style.

    Args:
        common: The layer's style, with the caller's own in it. The size is added unless the caller gave one.
        encoding: The size channel, as :func:`sized_frame` filled it in.
        key: Whether to draw the key.

    Returns:
        The hook that draws the key after the caller's own, when a key is asked for.
    """
    common.setdefault("size", PIXELS)
    options: dict[str, Any] = {}
    if key:
        own = common.pop("hooks", None) or []
        options["hooks"] = [*own, size_key_hook(encoding)]
    return options


def sized_frame(gdf: Any, encoding: Encoding | None) -> tuple[Any, Encoding | None]:
    """Add the pixel size of each marker to a frame.

    Args:
        gdf: The points, in the display CRS.
        encoding: What drives the size, or `None`, which leaves the frame as it is.

    Returns:
        A copy of the frame with the :data:`PIXELS` column, and the encoding with its limits filled in, which a
        figure from another tier may not carry.
    """
    if encoding is None:
        return gdf, None
    values = gdf[encoding.field].to_numpy(dtype="float64")
    if encoding.scale is None or encoding.output_range is None:
        pixels = encoding.output_range or (4.0, 24.0)
        encoding = SizeBy(str(encoding.field), pixels).encoding(values)
    return gdf.assign(**{PIXELS: encoding.resolve(values)}), encoding


#: How many sizes a key shows.
_KEY_ENTRIES = 5

#: Draws a circle of its own size. A legend draws every other marker as large as the entry is high.
_KEY_MARKER = """
const path = new Path2D()
path.arc(0, 0, radius, 0, 2 * Math.PI)
return path
"""


def size_key_hook(encoding: Encoding) -> Any:
    """Return the HoloViews hook that asks for a key of marker sizes beside the map.

    It only notes the key on the figure, for :func:`draw_size_keys` to draw when every layer is there. A layer
    coloured by category adds its entries to whatever legend it finds, and would add them to this one.

    Args:
        encoding: The size channel, with its limits and its range of pixels.

    Returns:
        A hook, as `.opts(hooks=[...])` takes.
    """
    title = str(encoding.field)
    # `sized_frame` has filled it in.
    scale = cast(Scale, encoding.scale)
    values = np.linspace(scale.vmax, scale.vmin, _KEY_ENTRIES)
    # Two layers share a key only when it says the same thing: the column, its range and the pixels.
    name = f"size-key:{title}:{scale.vmin}:{scale.vmax}:{encoding.output_range}"
    noted = {
        "name": name,
        "title": title,
        "entries": [
            [label, float(pixels)]
            for label, pixels in zip(
                _written(values), encoding.resolve(values), strict=True
            )
        ],
    }

    def note(plot: Any, element: Any) -> None:
        """Note the key once, however often the figure is drawn."""
        figure = plot.state
        if plot.handles["glyph_renderer"].visible and noted not in figure.tags:
            figure.tags = [*figure.tags, noted]
        if not plot.overlaid:
            draw_size_keys(plot, element)

    return note


def _written(values: Any) -> list[str]:
    """Return values as text, with three digits that count or as many as it takes to tell them apart.

    None is written as a power of ten: `"146"`, `"90.6"`, `"1230000"`.
    """
    written: list[str] = []
    for digits in range(3, 13):
        written = [f"{float(f'{value:.{digits}g}'):.12g}" for value in values]
        if len(set(written)) == len(written):
            break
    return written


def draw_size_keys(plot: Any, _element: Any) -> None:
    """Draw the keys the layers of a figure asked for, as a HoloViews hook of the whole figure.

    Bokeh has a bar of sizes of its own, which loses its numbers on a map with a basemap.

    Args:
        plot: The plot of the figure.
        _element: Not used.
    """
    from bokeh.models import (
        ColumnDataSource,
        CustomJS,
        Legend,
        LegendItem,
        Scatter,
    )

    figure = plot.state
    drawn = {legend.name: legend for legend in figure.legend}
    for noted in [tag for tag in figure.tags if isinstance(tag, dict)]:
        name = noted.get("name", "")
        if not name.startswith("size-key"):
            continue
        if name in drawn:
            # When a layer is drawn anew, the engine gathers the entries of every legend in the first one.
            own = [item for item in drawn[name].items if item.name == name]
            drawn[name].items = own
            continue
        nowhere = [float("nan")]
        items = []
        for label, pixels in noted["entries"]:
            circle = CustomJS(args={"radius": pixels / 2}, code=_KEY_MARKER)
            sample = figure.add_glyph(
                ColumnDataSource({"x": nowhere, "y": nowhere}),
                Scatter(
                    marker="@sample",
                    defs={"@sample": circle},
                    fill_color="gray",
                    line_color=None,
                ),
            )
            items.append(
                LegendItem(name=name, label={"value": label}, renderers=[sample])
            )
        room = int(np.ceil(noted["entries"][0][1])) + 2
        key = Legend(
            name=name,
            title=noted["title"],
            items=items,
            glyph_width=room,
            glyph_height=room,
            spacing=1,
            border_line_color=None,
            background_fill_alpha=0,
        )
        figure.add_layout(key, "right")


def draw_footprint(interactive_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the circles a point layer sized by :class:`GroundRadius` asks for.

    Args:
        interactive_map: The map being drawn.
        data: The points.
        layer: The layer's description.

    Returns:
        A :class:`~digitalearth.interactive.render.renderer.DrawnLayer` of polygons, each carrying its point's
        attributes, so the tooltip and the colours work as they do for a marker.

    Raises:
        ValueError: when no point has a usable radius.
    """
    from pyramids.base.crs import reproject_coordinates
    from pyramids.feature.geometry import create_polygon

    from digitalearth.base.points import PointArrays
    from digitalearth.interactive.app.selection import (
        SOURCE_ROW,
        own_columns_only,
        popup_hook,
        rows_hook,
    )
    from digitalearth.interactive.builders.colour import (
        _as_labels,
        with_decimal_colours,
    )
    from digitalearth.interactive.render.renderer import DrawnLayer, NothingToDraw

    _, hv = _require_holoviz()
    props = held_props(interactive_map, layer)
    gdf = interactive_map._display_gdf(data, method=layer.kind)
    labels = props.get("labels")
    if labels:
        gdf = _as_labels(gdf, labels["column"], labels["missing"])
    metres = props["radius"]
    radii = (
        gdf[metres].to_numpy(dtype="float64")
        if isinstance(metres, str)
        else np.full(len(gdf), float(metres))
    )
    centres = PointArrays.from_features(gdf, centroids=False)
    usable = np.isfinite(centres.x) & np.isfinite(centres.y) & (radii > 0)
    if not usable.any():
        raise NothingToDraw(f"no point has a positive radius in {metres!r}")
    if not usable.all():
        from loguru import logger

        logger.info(
            f"points: {int((~usable).sum()):,} of {len(gdf):,} have no radius or no place, and are left out"
        )
    x, y = centres.x[usable], centres.y[usable]
    lon, lat = reproject_coordinates(
        x.tolist(),
        y.tolist(),
        from_crs=interactive_map.crs,
        to_crs=4326,
        precision=None,
    )
    # The largest first, so a small circle is drawn over a large one and stays visible.
    order = np.argsort(-radii[usable], kind="stable")
    rings = ground_circles(
        np.asarray(lon)[order],
        np.asarray(lat)[order],
        radii[usable][order],
        interactive_map.crs,
    )
    circles = gdf.loc[usable].iloc[order]
    circles = circles.set_geometry(
        [create_polygon(ring) for ring in rings], crs=interactive_map.crs
    )
    refuse_complex_polygons(circles.geometry, caller="InteractiveMap.points()")
    asked = {
        **dict(props.get("common") or {}),
        **dict(props.get("opts") or {}),
    }
    circles = with_decimal_colours(circles, asked)
    columns = [name for name in circles.columns if name != circles.geometry.name]
    if interactive_map._projection is None and is_web_mercator(interactive_map.crs):
        # Already where the figure draws them. GeoViews would project each ring onto itself, which takes many
        # times as long as drawing it.
        element = hv.Polygons(
            circles, free_axes(columns), columns, datatype=["geodataframe"]
        )
    else:
        element = interactive_map._vector_element("Polygons", circles, columns)
    # See-through, so circles that overlap can be told apart. As `alpha`, which `opacity=` and the dashboard's
    # slider set too.
    common = asked if {"alpha", "fill_alpha"} & set(asked) else {"alpha": 0.5, **asked}
    bokeh: dict[str, Any] = {"tools": ["hover"], **own_columns_only(element, common)}
    added = []
    if SOURCE_ROW in columns:
        added.append(rows_hook(interactive_map._drawn_rows, layer.id))
    if props.get("popup"):
        added.append(popup_hook(props["popup"]))
    if added:
        bokeh["hooks"] = [*(common.pop("hooks", None) or []), *added]
    element = interactive_map._styled(element, common=common, bokeh=bokeh)
    return DrawnLayer(element=element, style=common)
