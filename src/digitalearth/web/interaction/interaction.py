"""InteractionMixin — what a map does for its viewer, and what it tells Python about them.

A map in a notebook reports where it was clicked and where it has been moved to. Those methods hand that to a callback,
or answer it when asked. A saved page has no Python behind it, so it draws the same map and reports nothing.

What the page does by itself — naming the position under the cursor, outlining a feature — works in both.
"""

import math
from collections.abc import Callable
from dataclasses import replace as replace_fields
from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.spec import Viewport
from digitalearth.web.core.base import _require_maplibre, as_finite
from digitalearth.web.interaction.events import view_from_state, whole_turns
from digitalearth.web.interaction.filters import ViewerFilter, drawn_filters

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["InteractionMixin"]


class InteractionMixin(_MixinBase):
    """Clicks, the live view, the value beneath a point, and what follows the cursor."""

    def on_click(self, callback: Callable[[float, float], Any]) -> Self:
        """Call a function each time the map is clicked.

        It is told for this map whichever cell it is displayed in, and still after the map is displayed again.

        Args:
            callback: Called with the longitude, from -180 to 180, and the latitude that were clicked. What it prints
                goes to the notebook's log; to show something, write to an `ipywidgets.Output`. An error in it is
                logged.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            TypeError: when `callback` cannot be called.

        Examples:
            - Collect the positions, and stop listening:
                ```python
                >>> from digitalearth.web import WebMap
                >>> clicks = []
                >>> def keep(lon, lat):
                ...     clicks.append((lon, lat))
                >>> m = WebMap().on_click(keep)
                >>> m.forget_callback(keep) is m
                True

                ```

        See Also:
            value_at: reads the raster beneath the position.
            on_view_change: the same for panning and zooming.
        """
        self._events.subscribe("click", callback)
        return self

    def on_view_change(self, callback: Callable[[Viewport], Any]) -> Self:
        """Call a function each time the viewer has panned or zoomed the map.

        Args:
            callback: Called with the new view once the movement ends.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            TypeError: when `callback` cannot be called.

        Examples:
            - Keep the last zoom level the viewer chose:
                ```python
                >>> from digitalearth.web import WebMap
                >>> zooms = []
                >>> m = WebMap().on_view_change(lambda view: zooms.append(view.zoom))

                ```

        See Also:
            current_view: asks for the view instead of waiting for it.
        """
        self._events.subscribe("view", callback)
        return self

    def forget_callback(self, callback: Callable[..., Any]) -> Self:
        """Stop calling a function given to `on_click` or `on_view_change`.

        Args:
            callback: The function, as it was given.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when the map was not calling it.

        Examples:
            - Listen for a while, then stop:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().on_click(print).forget_callback(print)

                ```
        """
        if not self._events.unsubscribe(callback):
            raise ValueError(f"this map is not calling {callback!r}")
        return self

    def current_view(self) -> Viewport | None:
        """Return where the viewer is looking now.

        `viewport` is where the map was built to look. This is where it has been panned and zoomed to since.

        Returns:
            The center, the zoom and, while the view is on one world, the bounds, in EPSG:4326. `None` until the map
            has been on screen in a notebook.

        Examples:
            - A map nobody has displayed is looking nowhere yet:
                ```python
                >>> from digitalearth.web import WebMap
                >>> WebMap(center=(4.9, 52.4), zoom=7).current_view() is None
                True

                ```
        """
        return view_from_state(getattr(self._widget, "view_state", None))

    def value_at(
        self, lon: float, lat: float, *, layer_id: str | None = None
    ) -> float | tuple[float | None, ...] | None:
        """Read a raster layer's value at a position.

        The value comes from the raster itself, at its own resolution and in its own units, and not from the picture on
        the map. Only the cell at the position is read.

        Args:
            lon: Longitude, in degrees. A whole turn more or less is the same place.
            lat: Latitude, in degrees.
            layer_id: The raster layer; `None` reads the topmost visible one.

        Returns:
            The value of the band the layer draws, or one value per band for a composite. `None` where the raster has
            no data, and outside it.

        Raises:
            KeyError: when `layer_id` names no layer on this map.
            ValueError: when the layer holds no raster to read — another kind of layer, or one drawn from tiles written
                beside the page — when no layer on the map does, or when a coordinate is not a finite number.

        Examples:
            - The elevation beneath a click:
                ```python
                >>> from pyramids.dataset import Dataset
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().field(Dataset.read_file("examples/data/acc4000.tif"), name="flow")
                >>> m.value_at(-75.1174, 4.3246, layer_id="flow")
                88.0
                >>> m.value_at(0.0, 0.0) is None
                True

                ```

        See Also:
            on_click: hands the clicked position to a function.
        """
        call = "WebMap.value_at()"
        position = (as_finite(lon, "lon", call), as_finite(lat, "lat", call))
        layer_id = self._raster_layer(layer_id, call)
        layer = self.get_layer(layer_id)
        bands = layer.symbology.props.get("bands") or layer.symbology.props["band"]
        listed = bands if isinstance(bands, tuple) else (bands,)
        dataset = self._sources[layer_id].open()
        # The map draws a raster in every copy of the world, and a raster may count its longitudes from 0 to 360, so the
        # place is looked for as it was given, then between -180 and 180, then a turn to either side.
        east, north = position
        home = east - whole_turns(east)
        for longitude in dict.fromkeys((east, home, home + 360, home - 360)):
            values = self._sample(dataset, (longitude, north), listed)
            if any(value is not None for value in values):
                break
        return values if isinstance(bands, tuple) else values[0]

    def cursor_position(
        self, *, position: str = "bottom-right", digits: int = 4
    ) -> Self:
        """Show the longitude and latitude under the cursor in a corner of the map.

        It works in a notebook and on a saved page. Nothing is shown while the cursor is off the map.

        Args:
            position: Corner placement (`"top-right"`/`"top-left"`/`"bottom-right"`/`"bottom-left"`).
            digits: Decimals of a degree. Four is about ten metres.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: when `position` is not one of the four corners, or `digits` is not a whole number from 0 to 10.

        Examples:
            - It is described like any other control:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().cursor_position(digits=2)
                >>> [item.kind for item in m.figure_spec.panels[0].furniture]
                ['cursor_position']

                ```
        """
        from digitalearth.web.decoration.decoration import _check_position

        _require_maplibre()
        _check_position(position)
        if (
            isinstance(digits, bool)
            or not isinstance(digits, int)
            or not 0 <= digits <= 10
        ):
            raise ValueError(
                f"WebMap.cursor_position() needs digits to be a whole number from 0 to 10; got {digits!r}"
            )

        def apply(widget: Any) -> None:
            widget.add_call("addCursorPosition", position, {"digits": digits})

        self._record_furniture("cursor_position", anchor=position, digits=digits)
        return self._queue(apply)

    def highlight(
        self, layer_id: str, *, color: str | None = "#ff6d00", width: float = 3.0
    ) -> Self:
        """Outline the feature under the cursor, in one layer.

        It works in a notebook and on a saved page. The layer keeps its own colours, sizes and legend: the outline is
        drawn over it, for one feature at a time.

        Args:
            layer_id: A layer of points, lines or polygons.
            color: The outline's colour, as CSS writes it. `None` takes a highlight off again.
            width: The outline's width in pixels.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when `width` is not above zero, or when the layer has no features the browser can outline: an
                image, a deck.gl layer, extruded polygons, or vector tiles, which cut a feature at each tile's edge.

        Examples:
            - The outline is part of the layer's description, so a stored figure keeps it:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326)
                >>> m = WebMap().points(wells, name="wells").highlight("wells", width=2)
                >>> dict(m.get_layer("wells").symbology.props["highlight"])
                {'color': '#ff6d00', 'width': 2.0}

                ```

        See Also:
            tooltip: names the feature under the cursor.
        """
        call = "WebMap.highlight()"
        layer = self.get_layer(layer_id)
        pixels = as_finite(width, "width", call)
        if pixels <= 0:
            raise ValueError(f"{call} needs a width above zero; got {width!r}")
        if not self._has_outlines(layer_id):
            raise ValueError(
                f"{call} cannot outline a feature of {layer_id!r}: the browser holds no whole features for this "
                f"{layer.kind!r} layer. It can for points, lines and flat polygons drawn from a table"
            )
        outline = None if color is None else {"color": str(color), "width": pixels}
        self._describe(layer, highlight=outline)
        return self

    def filter_control(
        self,
        layer_id: str,
        column: str,
        *,
        kind: str | None = None,
        label: str | None = None,
        position: str = "top-left",
        visible: bool = True,
    ) -> Self:
        """Let the viewer filter a layer by one of its columns.

        A control in a corner of the map: two sliders for numbers and dates, or boxes to tick for names. It works in a
        notebook and on a saved page, which needs no Python behind it. Several controls share a panel, and a feature
        has to meet all of them, as well as the layer's own `filter()`. A feature without a value stays until the
        viewer uses the control, and is hidden then.

        Args:
            layer_id: A layer of points, lines, polygons or labels drawn from a table.
            column: The column to filter by. Each column has one control; asking again replaces it.
            kind: `"range"` or `"choice"`. `None` takes a range for numbers and dates, and a choice for the rest.
            label: The heading over the control. `None` shows the column's name.
            position: Corner placement (`"top-right"`/`"top-left"`/`"bottom-right"`/`"bottom-left"`).
            visible: `False` takes the control off again.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id, or its data has no such column.
            ValueError: when `kind` or `position` is not one of those named; when the page does not hold the layer's
                features: an image, clusters, vector tiles, or a layer deck.gl draws; or when the column holds nothing
                to choose from: one value for a range, or more than 40 for a choice.

        Examples:
            - What the viewer may choose is read from the data:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(
                ...     {"depth": [3, 12], "use": ["farm", "town"]}, geometry=[Point(5, 52), Point(5, 53)], crs=4326
                ... )
                >>> m = WebMap().points(wells, name="wells")
                >>> m = m.filter_control("wells", "depth").filter_control("wells", "use", label="Used by")
                >>> [held["kind"] for held in m.get_layer("wells").symbology.props["viewer_filters"]]
                ['range', 'choice']

                ```

        See Also:
            filter: filters a layer from Python, for every viewer alike.
            timeslider: draws one step of a time series, or a window over it.
        """
        call = "WebMap.filter_control()"
        from digitalearth.web.decoration.decoration import _check_position

        layer = self.get_layer(layer_id)
        _check_position(position)
        if kind not in {None, "range", "choice"}:
            raise ValueError(f'{call} kind must be "range" or "choice"; got {kind!r}')
        kept = [
            each.record()
            for each in drawn_filters(layer.symbology.props)
            if each.column != column
        ]
        if visible:
            values = self._filterable(layer_id, column, call)
            options: dict[str, Any] = {"label": label, "position": position}
            chosen = (
                ViewerFilter.for_values(column, values, **options)
                if kind is None
                else ViewerFilter(column, kind, **options)
            )
            try:
                chosen.control(values)
            except ValueError as refusal:
                raise ValueError(f"{call}: {refusal}") from None
            kept.append(chosen.record())
        self._describe(layer, viewer_filters=tuple(kept) or None)
        return self

    def _filterable(self, layer_id: str, column: str, call: str) -> Any:
        """Return a column of the features the page holds for a layer.

        Args:
            layer_id: The layer.
            column: The column.
            call: The public method, for the messages.

        Returns:
            The values, as a pandas Series.

        Raises:
            KeyError: when the layer's data has no such column.
            ValueError: when the page does not hold the layer's features one by one.
        """
        from digitalearth.web.render.renderer import STYLE_ROUTE

        drawn = self._renderer.drawn.get(layer_id)
        table: Any = None if drawn is None else drawn.source_spec
        if (
            drawn is None
            or drawn.route != STYLE_ROUTE
            or not hasattr(table, "geometry")
        ):
            raise ValueError(
                f"{call} cannot filter {layer_id!r}: the page does not hold the features of this "
                f"{self.get_layer(layer_id).kind!r} layer one by one. It does for points, lines, polygons and labels "
                "drawn from a table; big=False keeps a large one there"
            )
        if column not in table.columns:
            raise KeyError(
                f"{call}: layer {layer_id!r} has no column {column!r}; it has "
                f"{[str(name) for name in table.columns if name != table.geometry.name]}"
            )
        return table[column]

    def _describe(self, layer: Any, **props: Any) -> None:
        """Record something on a layer's description, and draw the figure with it.

        Args:
            layer: The layer's description.
            **props: The props to record; `None` takes one off.
        """
        described = replace_fields(layer, symbology=layer.symbology.with_props(**props))
        self._change(self._figure_with(self._layer_tree.replace(described)))

    def _has_outlines(self, layer_id: str) -> bool:
        """Whether the browser holds a layer's features whole, in a shape the page can outline.

        Asked of the drawing and not of the layer's kind, so a kind added later is answered without being listed here.

        Args:
            layer_id: The layer to ask about.

        Returns:
            `True` for circles, lines and flat fills drawn from GeoJSON.
        """
        from digitalearth.web.render.renderer import STYLE_ROUTE

        drawn = self._renderer.drawn.get(layer_id)
        if drawn is None or drawn.route != STYLE_ROUTE or drawn.source_spec is None:
            return False
        source = drawn.source_spec
        kind = source.get("type") if isinstance(source, dict) else source.type
        # A table is written as GeoJSON; its `type` is its own column of geometry types, not a source's name.
        whole = kind == "geojson" if isinstance(kind, str) else True
        return whole and drawn.layer.type in {"circle", "line", "fill"}

    def _raster_layer(self, layer_id: str | None, call: str) -> str:
        """Resolve the layer a value is read from.

        Args:
            layer_id: The caller's choice, or `None` for the topmost visible raster.
            call: The public method, for the messages.

        Returns:
            The id of a layer whose raster this map holds.

        Raises:
            KeyError: when `layer_id` names no layer on this map.
            ValueError: when there is no raster to read.
        """
        tree = self._layer_tree
        readable = [
            layer.id
            for layer in tree
            if layer.kind in {"raster", "rgb"} and layer.source_id in self._sources
        ]
        if layer_id is None:
            shown = [held for held in readable if tree.is_visible(held)]
            if not shown:
                raise ValueError(
                    f"{call} has no raster to read: draw one with field() first"
                )
            return shown[-1]
        kind = self.get_layer(layer_id).kind
        if layer_id not in readable:
            raise ValueError(
                f"{call} cannot read layer {layer_id!r}: this map holds no raster for a {kind!r} layer. The ones it "
                f"can read are {readable}"
            )
        return layer_id

    @staticmethod
    def _sample(
        dataset: Any, position: tuple[float, float], bands: tuple[int, ...]
    ) -> tuple[float | None, ...]:
        """Read some bands of a raster at one position, through pyramids.

        Args:
            dataset: The pyramids dataset, in its own CRS.
            position: `(lon, lat)`.
            bands: The bands, numbered from 1 as this package does.

        Returns:
            One value per band, `None` where there is none.
        """
        import numpy as np
        import pandas as pd

        point = pd.DataFrame({"x": [position[0]], "y": [position[1]]})
        places = [band - 1 for band in bands]  # pyramids numbers them from 0
        # Read twice: a packed raster marks missing data in what it stores, and the answer is what that stands for.
        # `masked` covers only a position outside the raster.
        stored, meant = (
            np.ma.filled(
                np.ma.asarray(
                    dataset.analysis.sample(
                        point, points_crs=4326, bands=places, masked=True, unpack=unpack
                    ),
                    dtype=float,
                ),
                np.nan,
            ).ravel()
            for unpack in (False, True)
        )
        markers = [dataset.no_data_value[place] for place in places]
        return tuple(
            None
            if math.isnan(raw)
            or (marker is not None and math.isclose(raw, marker, rel_tol=1e-6))
            else float(value)
            for raw, value, marker in zip(stored, meant, markers)
        )
