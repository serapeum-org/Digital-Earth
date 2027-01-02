"""SelectionMixin — read what is on the map: click a feature, pick several, draw a line, look at the values in view.

`popup` works in any page, saved ones included. The other three compute as the viewer acts, so they need a live kernel
or a served app; each returns a panel to put beside the map.
"""

from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.chartdata import SelectionSummary
from digitalearth.base.spec import DEFAULT_BAND, LayerSpec
from digitalearth.interactive.builders.mesh import is_mesh_dataset, values_on_faces
from digitalearth.interactive.core.base import (
    _require_holoviz,
    held_props,
    joined_tools,
)

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.interactive.core.base import InteractiveMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

#: The column that says which row of the layer's own table a drawn feature is, kept out of the tooltip.
SOURCE_ROW = "source_row"

#: Shows the clicked feature's fields beside it, and opens towards the middle of the map so an edge does not cut it.
_SHOW_FEATURE = """
const i = source.selected.indices[0]
if (i == null) {
  label.visible = false
  return
}
const written = (value, is_date) => {
  if (value == null) return ""
  if (typeof value != "number") return String(value)
  if (Number.isNaN(value)) return ""
  if (is_date) return new Date(value).toISOString().replace("T00:00:00.000Z", "").replace(/\\.000Z$/, "Z")
  if (Number.isInteger(value)) return String(value)
  return String(Number(Math.abs(value) >= 1 ? value.toFixed(4) : value.toPrecision(4)))
}
label.text = fields.map(([name, key, is_date]) =>
  name + ": " + written(source.data[key] ? source.data[key][i] : null, is_date)).join("\\n")
const at = cb_data && cb_data.geometries
if (at) {
  label.x = at.x
  label.y = at.y
}
const right = label.x > (x.start + x.end) / 2
const top = label.y > (y.start + y.end) / 2
label.anchor = (top ? "top" : "bottom") + "_" + (right ? "right" : "left")
label.x_offset = right ? -12 : 12
label.y_offset = top ? -12 : 12
label.visible = true
"""


def _holds_dates(values: np.ndarray) -> bool:
    """Whether a column of the figure's data holds dates, which reach the page as numbers."""
    if values.dtype.kind == "M":
        return True
    first = next((value for value in values if value is not None), None)
    return values.dtype == object and hasattr(first, "isoformat")


def own_columns_only(element: Any, common: dict[str, Any]) -> dict[str, Any]:
    """Return the tooltip that leaves out the columns a drawer added, unless the caller wrote one.

    Args:
        element: The layer.
        common: Its style, with the caller's own in it.

    Returns:
        The Bokeh option, or nothing when no column was added.
    """
    from digitalearth.interactive.builders.sizes import PIXELS

    names = [dim.name for dim in element.dimensions()]
    added = {PIXELS, SOURCE_ROW} & set(names)
    if not added or "hover_tooltips" in common:
        return {}
    return {"hover_tooltips": [name for name in names if name not in added]}


def rows_hook(kept: dict[str, Any], layer_id: str) -> Any:
    """Return the HoloViews hook that keeps a drawn layer's data, to tell which row a selected glyph is.

    Args:
        kept: Where to keep it.
        layer_id: Under which name.

    Returns:
        A hook, as `.opts(hooks=[...])` takes.
    """

    def draw(plot: Any, _element: Any) -> None:
        """Keep the data source."""
        kept[layer_id] = plot.handles["source"]

    return draw


def popup_hook(fields: list[str]) -> Any:
    """Return the HoloViews hook that shows a feature's fields when it is clicked.

    Args:
        fields: The columns to show.

    Returns:
        A hook, as `.opts(hooks=[...])` takes. It runs in the page, so a saved map has it too.
    """

    def draw(plot: Any, _element: Any) -> None:
        """Add the label and the tool once, however often the figure is drawn."""
        from bokeh.models import CustomJS, Label, TapTool

        _, hv = _require_holoviz()
        figure, source = plot.state, plot.handles["source"]
        tag = f"popup:{source.id}"
        if tag in figure.tags:
            return
        label = Label(
            x=0,
            y=0,
            text="",
            visible=False,
            text_font_size="12px",
            background_fill_color="white",
            background_fill_alpha=0.95,
            border_line_color="#888888",
            border_radius=4,
            padding=6,
        )
        figure.add_layout(label)
        named = []
        for name in fields:
            key = hv.core.util.dimension_sanitizer(name)
            held = np.asarray(source.data.get(key, []))
            named.append([name, key, _holds_dates(held)])
        show = CustomJS(
            args={
                "source": source,
                "label": label,
                "fields": named,
                "x": figure.x_range,
                "y": figure.y_range,
            },
            code=_SHOW_FEATURE,
        )
        figure.add_tools(
            TapTool(callback=show, renderers=[plot.handles["glyph_renderer"]])
        )
        # A click beside every feature clears the selection, and with it the label.
        source.selected.js_on_change("indices", show)
        figure.tags = [*figure.tags, tag]

    return draw


class SelectionMixin(_MixinBase):
    """Reading features and values off the map.

    A capability mixin of :class:`~digitalearth.interactive.map.InteractiveMap`: it is only ever composed into that
    map class, never instantiated or subclassed on its own.
    """

    #: What `selectable` and `line_profile` built, read back through the properties below.
    _selection_panel: Any = None
    _profile_curve: Any = None

    def popup(self, fields: list[str] | None = None, *, layer: Any = None) -> Self:
        """Show a feature's attributes beside it when it is clicked, in a saved page too.

        Args:
            fields: The columns to show. `None` shows all of them.
            layer: The layer's id, or a list of ids; `None` takes the layer added last.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id, or a layer has no such column.
            ValueError: when there is no layer, the list is empty, or a layer is not drawn feature by feature.

        Examples:
            - Click a well to read its name and its depth:
                ```python
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap().points(wells).popup(["name", "depth"])  # doctest: +SKIP

                ```

        See Also:
            hover: the same on moving over a feature.
        """
        if layer is None:
            layer = (
                self.layer_ids[self._last_layer_index("popup")] if self.layers else []
            )
        ids = [layer] if isinstance(layer, str) else list(layer)
        if not ids:
            raise ValueError("popup() needs a layer — add a builder call first")
        tree = self._layer_tree
        for layer_id in ids:
            spec, data = self._feature_layer(layer_id, "popup")
            columns = [name for name in data.columns if name != data.geometry.name]
            shown = columns if fields is None else list(fields)
            missing = [name for name in shown if name not in columns]
            if missing:
                raise KeyError(
                    f"layer {layer_id!r} has no column {missing}; it has {columns}"
                )
            tree = tree.replace(_with_props(spec, popup=shown))
        self._change(self._figure_with(tree))
        return self

    def _feature_layer(self, layer_id: str, method: str) -> tuple[LayerSpec, Any]:
        """Return a layer's description and its table, refusing a layer that draws no single features.

        Args:
            layer_id: The layer's id.
            method: The public method asking, named in the refusal.

        Returns:
            `(description, table)`.
        """
        data = self._layer_data(layer_id)
        spec = self.get_layer(layer_id)
        if spec.symbology.props.get("via") not in ("geometry", "footprint"):
            raise ValueError(
                f"{method}() reads features one by one, and layer {layer_id!r} is not drawn that way; use it on "
                "points(), lines(), polygons() or choropleth()"
            )
        return spec, data

    def selectable(self, layer: str, columns: list[str] | None = None) -> Self:
        """Let the viewer select features of a layer, to summarise and to download.

        The layer gets a box and a lasso tool beside its own, whether those are names or Bokeh objects, and
        :attr:`selection_panel` shows how many features are selected and what their numbers come to. Call this when
        the layer is complete: changing it later draws it again, and the panel then listens to the old one.

        Args:
            layer: The layer's id.
            columns: The numeric columns to summarise. `None` takes all of them.

        Returns:
            The same map instance, so builder calls chain. The panel is :attr:`selection_panel`.

        Raises:
            KeyError: when no layer has that id, or it has no such column.
            ValueError: when the layer is not drawn feature by feature.

        Examples:
            - Beside the map, in a notebook or a served app:
                ```python
                >>> import panel as pn                                        # doctest: +SKIP
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap().points(wells, name="wells")          # doctest: +SKIP
                >>> _ = m.selectable("wells", ["depth"])                      # doctest: +SKIP
                >>> pn.Row(m.render(), m.selection_panel)                     # doctest: +SKIP

                ```
        """
        from digitalearth.interactive.app.dashboard import _require_panel

        pn = _require_panel()
        from holoviews.streams import Selection1D

        spec, data = self._feature_layer(layer, "selectable")
        SelectionSummary.of(
            data, columns
        )  # called for its refusal of a column that is not there
        opts = dict(spec.symbology.props.get("opts") or {})
        own = joined_tools(
            None, dict(held_props(self, spec).get("opts") or {}).get("tools")
        )
        tools = joined_tools(own, ["tap", "box_select", "lasso_select"])
        # A tool may be a Bokeh object, which no figure can carry: the description names the ones with a name.
        opts["tools"] = [tool for tool in tools if isinstance(tool, str)]
        described = _with_props(spec, opts=opts, selectable=True)
        if len(opts["tools"]) == len(tools):
            self.replace_layer(described)
        else:
            self._replace_holding(described, tools=tools)
        element = self.layers[self.layer_ids.index(layer)]
        picked = Selection1D(source=element)

        def chosen(index: Any) -> Any:
            """Return the rows of the table that are selected.

            A glyph is not a row: a filter leaves rows out, a line has a glyph per piece, and circles are drawn the
            largest first. So each glyph says which row it is.
            """
            drawn = self._drawn_rows.get(layer)
            if drawn is None:
                return data.iloc[[]]
            rows = np.asarray(drawn.data[SOURCE_ROW])
            return data.iloc[np.unique(rows[list(index)].astype(int))]

        def summary(index: list[int]) -> Any:
            """Describe the selection as it is now."""
            rows = chosen(index)
            if len(rows) == 0:
                return pn.pane.Markdown("Nothing selected. Use the box or the lasso.")
            found = SelectionSummary.of(rows, columns)
            return pn.Column(
                pn.pane.Markdown(f"**{found.count:,} selected**"),
                pn.pane.DataFrame(found.to_frame(), float_format=lambda v: f"{v:g}"),
            )

        def download() -> Any:
            """Write the selected rows as GeoJSON."""
            return self._download_data_callback(chosen(picked.index), "geojson")()  # type: ignore[attr-defined]

        self._selection_panel = pn.Column(
            pn.bind(summary, picked.param.index),
            pn.widgets.FileDownload(
                callback=download,
                filename=f"{layer}.geojson",
                label="Download selection",
            ),
        )
        return self

    @property
    def selection_panel(self) -> Any:
        """The summary and the download button :meth:`selectable` built, or `None` before it is called."""
        return self._selection_panel

    def line_profile(
        self,
        data: Any,
        *,
        band: int = DEFAULT_BAND,
        value_column: str | None = None,
        name: str | None = None,
    ) -> Self:
        """Let the viewer draw a line, and plot the values along it.

        The map gets a drawing tool: double-click to start a line, click for each corner, double-click to end it. A
        new line replaces the one before.

        Args:
            data: A pyramids `Dataset`, read at 200 places along the line, or a `MeshDataset`, read once for each
                face the line crosses. pyramids does the reading. A missing value leaves a gap in the curve.
            band: The 1-based band of a raster, or the step of a mesh variable with a time axis.
            value_column: The mesh variable to read, as :meth:`trimesh` takes it; `None` reads the first.
            name: The name of the layer that holds the line.

        Returns:
            The same map instance, so builder calls chain. The curve is :attr:`profile_curve`: metres along the line,
            or the units of a mesh's CRS, against the value.

        Examples:
            - A terrain section beside its map:
                ```python
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem).line_profile(dem)         # doctest: +SKIP
                >>> m.render() + m.profile_curve                              # doctest: +SKIP

                ```
        """
        gv, hv = _require_holoviz()
        from holoviews.streams import PolyDraw

        path = gv.Path([], crs=gv.util.process_crs(self.crs))
        line = PolyDraw(source=path, num_objects=1, rename={"data": "data_"})
        self.add_layer(path, name=name or "profile-line", kind="custom:holoviews")

        def curve(data_: Any) -> Any:
            """Return the values along the line drawn last."""
            xs = [xs for xs in (data_ or {}).get("xs", []) if len(xs) > 1]
            empty = hv.Curve([], "distance", "value")
            if not xs:
                return empty
            ys = data_["ys"][-1]
            distance, values = _along(
                data, np.asarray(xs[-1]), np.asarray(ys), self.crs, (band, value_column)
            )
            return hv.Curve((distance, values), "distance", "value")

        self._profile_curve = hv.DynamicMap(curve, streams=[line])
        return self

    @property
    def profile_curve(self) -> Any:
        """The live curve :meth:`line_profile` built, or `None` before it is called."""
        return self._profile_curve

    def colour_histogram(self, layer: str, *, bins: int = 30) -> Any:
        """Show how the values in view spread, in the layer's own colours.

        It follows the map as it is panned and zoomed. The value axis stays that of the whole layer, so bars can be
        compared from one place to another.

        Args:
            layer: The id of a raster layer, or of a layer coloured by a numeric column.
            bins: The number of bars.

        Returns:
            A `DynamicMap` of the histogram, turned on its side to stand beside the colour bar.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer has no values to count: it is in one colour, or drawn anew for each view.

        Examples:
            - The heights in view beside the map:
                ```python
                >>> from digitalearth.interactive import InteractiveMap       # doctest: +SKIP
                >>> m = InteractiveMap().field(dem, name="dem")               # doctest: +SKIP
                >>> m.render() + m.colour_histogram("dem")                    # doctest: +SKIP

                ```
        """
        _, hv = _require_holoviz()
        from holoviews.streams import RangeXY

        self._require_layer(layer)
        element = self.layers[self.layer_ids.index(layer)]
        value = _value_dimension(hv, element)
        if value is None:
            raise ValueError(
                f"layer {layer!r} has no values to count; use a raster, or a layer coloured by a numeric column"
            )
        style = self.style_of(element)["common"]
        low, high = style.get("clim") or element.range(value)

        def histogram(x_range: Any, y_range: Any) -> Any:
            """Count the values inside the view."""
            shown = element
            if x_range and y_range:
                shown = in_box(element, tuple(x_range), tuple(y_range))
            # From the table where there is one: HoloViews repeats an area's value for each of its corners.
            table = hasattr(shown.data, "cx")
            held = shown.data[value] if table else shown.dimension_values(value)
            numbers = np.asarray(held, dtype="float64")
            counts, edges = np.histogram(
                numbers[np.isfinite(numbers)],
                bins=bins,
                range=(float(low), float(high)),
            )
            return hv.Histogram((edges, counts), kdims=[value], vdims=["count"]).opts(
                color=hv.dim(value),
                cmap=style.get("cmap") or "viridis",
                invert_axes=True,
                width=220,
                line_color=None,
            )

        return hv.DynamicMap(histogram, streams=[RangeXY(source=element)])


def _with_props(spec: LayerSpec, **changed: Any) -> LayerSpec:
    """Return a layer's description with some of its recorded properties changed."""
    from dataclasses import replace

    props = {**spec.symbology.props, **changed}
    return replace(spec, symbology=replace(spec.symbology, props=props))


def in_box(
    element: Any, x_range: tuple[float, float], y_range: tuple[float, float]
) -> Any:
    """Return the part of a layer inside a box.

    Args:
        element: The layer.
        x_range: The box's ends across, in the display CRS.
        y_range: Its ends upwards.

    Returns:
        An element of the same kind and style: a raster's cells, or the features that touch the box.
    """
    (left, right), (low, high) = sorted(x_range), sorted(y_range)
    if hasattr(element.data, "cx"):
        # Asked of the table: HoloViews' own selection finds no feature by the coordinates of a geometry column.
        return element.clone(element.data.cx[left:right, low:high])
    x, y = (dim.name for dim in element.kdims[:2])
    # A cell belongs to the box when any of it does, and not only its middle; zoomed in, no middle may be in sight.
    # A hair less than half a cell, so a box that ends on a border does not take the cell behind it.
    across = 0.499 / getattr(element, "xdensity", np.inf)
    up = 0.499 / getattr(element, "ydensity", np.inf)
    return element.select(
        **{x: (left - across, right + across), y: (low - up, high + up)}
    )


def _value_dimension(hv: Any, element: Any) -> str | None:
    """Return the numeric dimension an element's colour follows, or `None`."""
    if isinstance(element, (hv.Image, hv.QuadMesh)) and element.vdims:
        return str(element.vdims[0].name)
    if not isinstance(element, hv.Element):
        return None
    colour = hv.Store.lookup_options("bokeh", element, "style").kwargs.get("color")
    name = getattr(colour, "name", colour)
    if not isinstance(name, str) or name not in [dim.name for dim in element.vdims]:
        return None
    numeric = np.asarray(element.dimension_values(name)).dtype.kind in "iuf"
    return name if numeric else None


def _along(
    data: Any,
    x: np.ndarray,
    y: np.ndarray,
    crs: Any,
    what: tuple[int, str | None],
) -> tuple[np.ndarray, np.ndarray]:
    """Read a raster or a mesh along a line, through pyramids.

    Args:
        data: The `Dataset` or `MeshDataset`.
        x: The line's corners in the display CRS.
        y: The same.
        crs: The display CRS.
        what: The 1-based band or step, and the mesh variable.

    Returns:
        `(distances, values)`, with `NaN` where there is no value.
    """
    from pyramids.feature import FeatureCollection

    from digitalearth.base.crs import declared_crs, reproject

    band, column = what
    drawn = {"type": "LineString", "coordinates": np.column_stack([x, y]).tolist()}
    feature = {"type": "Feature", "properties": {}, "geometry": drawn}
    held = declared_crs(data)
    row = FeatureCollection.from_features([feature], crs=crs)
    line = (row if held is None else reproject(row, held)).geometry.iloc[0]
    if is_mesh_dataset(data):
        faces = values_on_faces(data, column, band)
        distances, values, _ = faces.analysis.sample_line(line, "value")
        return np.asarray(distances), np.asarray(values)
    points = data.analysis.transect(line, n=200, band=band - 1)
    values = points["value"].to_numpy(dtype="float64")
    missing = data.no_data_value[band - 1]
    if missing is not None:
        values = np.where(np.isclose(values, float(missing), rtol=1e-6), np.nan, values)
    return points["distance"].to_numpy(), values
