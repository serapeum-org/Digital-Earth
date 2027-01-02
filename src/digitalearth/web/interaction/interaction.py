"""InteractionMixin — what a map does for its viewer, and what it tells Python about them.

A map in a notebook reports where it was clicked and where it has been moved to. Those methods hand that to a callback,
or answer it when asked. A saved page has no Python behind it, so it draws the same map and reports nothing.

What the page does by itself — naming the position under the cursor, outlining a feature — works in both.
"""

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace as replace_fields
from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.spec import Viewport
from digitalearth.web.core.base import _require_maplibre, as_finite
from digitalearth.web.interaction.events import view_from_state, whole_turns
from digitalearth.web.interaction.filters import ViewerFilter, drawn_filters
from digitalearth.web.interaction.linked import LinkedChart, drawn_charts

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
        """Stop calling a function given to `on_click`, `on_view_change` or `on_select`.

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
        the map. Only the cell at the position is read. The raster is the source the layer names: a builder files it
        under the layer's id, and a figure may file it under any key.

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
            - A layer a figure brought is read from the source it names, here one filed under `dem`:
                ```python
                >>> from dataclasses import replace
                >>> from pyramids.dataset import Dataset
                >>> from digitalearth.base.spec import DataRef
                >>> from digitalearth.web import WebMap
                >>> band = Dataset.read_file("examples/data/acc4000.tif")
                >>> figure = WebMap().field(band, name="flow").figure_spec
                >>> layers = figure.layers.replace(replace(figure.layers.get("flow"), source_id="dem"))
                >>> m = WebMap.from_figure(replace(figure, layers=layers, sources={"dem": DataRef.of(band)}))
                >>> m.value_at(-75.1174, 4.3246, layer_id="flow")
                88.0

                ```
            - A layer that holds no raster is refused, naming the ones that can be read:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().text(4.9, 52.4, "Amsterdam", name="amsterdam")
                >>> m.value_at(4.9, 52.4, layer_id="amsterdam")  # doctest: +ELLIPSIS
                Traceback (most recent call last):
                    ...
                ValueError: WebMap.value_at() cannot read layer 'amsterdam': this map holds no raster for ...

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
        dataset = self._sources[str(layer.source_id)].open()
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
        return self._outlined(layer_id, "highlight", color, width)

    def _outlined(
        self, layer_id: str, what: str, color: str | None, width: float
    ) -> Self:
        """Record that a layer's features are outlined, when the viewer points at them or selects them.

        Args:
            layer_id: The layer.
            what: The public method, which is also the prop it is recorded under.
            color: The outline's colour, or `None` to take it off.
            width: The outline's width in pixels.

        Returns:
            This map.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when `width` is not above zero, when the browser holds no whole features for the layer, or when
                a layer to select in draws clusters, which are not rows of its data.
        """
        call = f"WebMap.{what}()"
        layer = self.get_layer(layer_id)
        pixels = as_finite(width, "width", call)
        if pixels <= 0:
            raise ValueError(f"{call} needs a width above zero; got {width!r}")
        rows = what != "selectable" or self._holds_rows(layer_id)
        if not self._has_outlines(layer_id) or not rows:
            raise ValueError(
                f"{call} cannot outline a feature of {layer_id!r}: the browser holds no whole features for this "
                f"{layer.kind!r} layer. It can for points, lines and flat polygons drawn from a table"
            )
        if (
            color is None
            and what == "selectable"
            and layer.symbology.props.get("table")
        ):
            raise ValueError(
                f"{call}: the table of {layer_id!r} selects in it; take that off first with "
                f"attribute_table({layer_id!r}, visible=False)"
            )
        outline = None if color is None else {"color": str(color), "width": pixels}
        self._describe(layer, **{what: outline})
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
        notebook and on a saved page, which needs no Python behind it. The controls in one corner share a panel, and a
        feature has to meet all of its layer's, as well as the layer's own `filter()`. A feature without a value stays
        until the viewer narrows the choice, and is hidden then.

        Args:
            layer_id: A layer the page draws from a table: points, lines, polygons, labels, extruded polygons or a heat
                map.
            column: The column to filter by. Each column has one control; asking again replaces it.
            kind: `"range"` or `"choice"`. `None` takes a range for numbers and dates, and a choice for the rest.
            label: The heading over the control. `None` shows the column's name.
            position: Corner placement (`"top-right"`/`"top-left"`/`"bottom-right"`/`"bottom-left"`).
            visible: `False` takes the control off again.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id, or its data has no such column. The shape of a feature is not one.
            ValueError: when `kind` or `position` is not one of those named; when the page does not hold the layer's
                features: an image, clusters, vector tiles, or a layer deck.gl draws; or when the column holds nothing
                to choose from: for a range, fewer than two finite values or values that are neither numbers nor
                dates, and for a choice, no value or more than 40.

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

    def selectable(
        self, layer_id: str, *, color: str | None = "#1a73e8", width: float = 3.0
    ) -> Self:
        """Let the viewer select features of a layer.

        A click selects a feature. With Shift or Ctrl it adds to the selection, or takes the feature out again. A click
        beside every feature clears it. Dragging with Shift held selects what the box touches, in place of zooming to
        it. Selected features are outlined, in a notebook and on a saved page. In a notebook, `selected_features()`
        returns them and `on_select()` calls a function each time.

        Args:
            layer_id: A layer of points, lines or polygons.
            color: The outline's colour, as CSS writes it. `None` makes the layer unselectable again.
            width: The outline's width in pixels.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when `width` is not above zero, or when the browser does not hold the layer's features one by
                one, in a shape it can outline: an image, labels, a heat map, clusters, a deck.gl layer, extruded
                polygons, or vector tiles. Also when `color` is `None` and the layer has an `attribute_table()`, which
                selects in it.

        Examples:
            - The layer's description records it:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326)
                >>> m = WebMap().points(wells, name="wells").selectable("wells")
                >>> dict(m.get_layer("wells").symbology.props["selectable"])
                {'color': '#1a73e8', 'width': 3.0}

                ```

        See Also:
            highlight: outlines the feature under the cursor.
        """
        return self._outlined(layer_id, "selectable", color, width)

    def attribute_table(
        self,
        layer_id: str,
        columns: Sequence[str] | None = None,
        *,
        title: str | None = None,
        rows: int = 200,
        position: str = "bottom-left",
        visible: bool = True,
    ) -> Self:
        """List the features of a layer in a table that goes with the map.

        The table lists what the map shows now, so it follows the view and the viewer's filters. A click on a row
        selects the feature on the map, and one selected on the map is marked in the table. A click on a heading sorts
        by that column. It works in a notebook and on a saved page, which needs no Python behind it.

        Args:
            layer_id: A layer of points, lines or polygons. It is made `selectable()` when it is not.
            columns: The columns to list. `None` lists them all.
            title: The heading over the table. `None` shows the layer's name.
            rows: The most rows listed. The table says how many features there are.
            position: Corner placement (`"top-right"`/`"top-left"`/`"bottom-right"`/`"bottom-left"`).
            visible: `False` takes the table off again. The layer stays selectable.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id, or its data has no such column.
            ValueError: when `position` is not one of those named, `rows` is below one, or the browser does not hold the
                layer's features one by one in a shape it can outline.

        Note:
            An area too small to be drawn at the present zoom is not on the map, and so not in the table.

        Examples:
            - The layer's description records it:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame({"depth": [3, 12]}, geometry=[Point(5, 52), Point(5, 53)], crs=4326)
                >>> m = WebMap().points(wells, name="wells").attribute_table("wells")
                >>> m.get_layer("wells").symbology.props["table"]["columns"]
                ('depth',)

                ```

        See Also:
            linked_chart: counts the features in bars.
            on_select: tells Python which features are selected.
        """
        from digitalearth.web.decoration.decoration import _check_position

        call = "WebMap.attribute_table()"
        layer = self.get_layer(layer_id)
        _check_position(position)
        if not visible:
            self._describe(layer, table=None)
            return self
        if rows < 1:
            raise ValueError(f"{call} needs rows of one or more; got {rows!r}")
        if not layer.symbology.props.get("selectable"):
            self.selectable(layer_id)
            layer = self.get_layer(layer_id)
        held = self._page_columns(self._page_rows(layer_id, f"{call} cannot list"))
        for column in columns or ():
            if column not in held:
                raise KeyError(
                    f"{call}: layer {layer_id!r} has no column {column!r}; it has {held}"
                )
        table = {
            "title": title or layer.label or layer_id,
            "columns": list(held if columns is None else columns),
            "rows": int(rows),
            "position": position,
        }
        self._describe(layer, table=table)
        return self

    def linked_chart(
        self,
        layer_id: str,
        column: str,
        *,
        bins: int = 10,
        title: str | None = None,
        color: str = "#1a73e8",
        position: str = "bottom-right",
        visible: bool = True,
    ) -> Self:
        """Count the features of a layer in a chart that goes with the map.

        Numbers are counted by range and names one by one. The coloured part of a bar counts what the map shows now, and
        the grey part all of the layer. A click on a bar filters the layer to it, and another click undoes that; several
        bars can be chosen. It works in a notebook and on a saved page, which needs no Python behind it.

        Args:
            layer_id: A layer the page draws from a table: points, lines, polygons or labels.
            column: The column to count by. Each column has one chart; asking again replaces it.
            bins: How many bars a column of numbers is divided over.
            title: The heading over the chart. `None` shows the column's name.
            color: The bars' colour, as CSS writes it.
            position: Corner placement (`"top-right"`/`"top-left"`/`"bottom-right"`/`"bottom-left"`).
            visible: `False` takes the chart off again.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id, or its data has no such column.
            ValueError: when `position` is not one of those named; when `bins` is below one; when the page does not hold
                the layer's features one by one; or when the column holds no value, or more than 20 different names.

        Examples:
            - One chart of numbers and one of names:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(
                ...     {"depth": [3, 12], "use": ["farm", "town"]}, geometry=[Point(5, 52), Point(5, 53)], crs=4326
                ... )
                >>> m = WebMap().points(wells, name="wells")
                >>> m = m.linked_chart("wells", "depth", bins=5).linked_chart("wells", "use")
                >>> [held["column"] for held in m.get_layer("wells").symbology.props["linked_charts"]]
                ['depth', 'use']

                ```

        See Also:
            attribute_table: lists the features.
            filter_control: filters by any range or choice of values.
        """
        from digitalearth.web.decoration.decoration import _check_position

        call = "WebMap.linked_chart()"
        layer = self.get_layer(layer_id)
        _check_position(position)
        kept = [
            each.record()
            for each in drawn_charts(layer.symbology.props)
            if each.column != column
        ]
        if visible:
            if bins < 1:
                raise ValueError(f"{call} needs bins of one or more; got {bins!r}")
            chart = LinkedChart(column, int(bins), title, color, position)
            try:
                chart.control(self._filterable(layer_id, column, call))
            except ValueError as refusal:
                raise ValueError(f"{call}: {refusal}") from None
            kept.append(chart.record())
        self._describe(layer, linked_charts=tuple(kept) or None)
        return self

    def follow(self, layer_id: str, url: str | None, *, every: float = 30.0) -> Self:
        """Keep a layer up to date from an address that serves GeoJSON.

        The page reads the address when it opens and again every so many seconds, and draws what it holds then. It needs
        no Python behind it, so a saved page stays live. While the page is hidden it asks for nothing. When a read
        fails, the features read last stay, and the map says so in its corner.

        The layer keeps the colours and sizes it was drawn with, so give it a first set of features with the same
        columns and with the values you expect.

        Args:
            layer_id: A layer the page draws from a table: points, lines, polygons, labels or a heat map.
            url: The address of a GeoJSON `FeatureCollection` in longitude and latitude. Its server has to let other
                sites read it (CORS). `None` stops following.
            every: How many seconds to wait between two reads; one or more.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when `url` is not an `http(s)` address, when `every` is below one, or when the page does not
                hold the layer's features one by one, or the layer is one of `feature_charts`.

        Note:
            The address is written into the page as it is, a key in it included. A popup that formats a value has
            nothing to show for the features read this way, because Python writes that text; one that only names fields
            does.

            A selection ends when other features come in, because they have no name to be found again by. Python does
            not get them, so `selected_features()` and `on_select()` refuse a layer that is followed.

        Examples:
            - Buses, read again every ten seconds:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> buses = gpd.GeoDataFrame({"line": [4]}, geometry=[Point(5.1, 52.1)], crs=4326)
                >>> m = WebMap().points(buses, name="buses")
                >>> m = m.follow("buses", "https://example.org/buses.geojson", every=10)
                >>> m.get_layer("buses").symbology.props["follow"]["every"]
                10.0

                ```

        See Also:
            set_data: replaces the data from Python.
        """
        call = "WebMap.follow()"
        layer = self.get_layer(layer_id)
        if url is None:
            self._describe(layer, follow=None)
            return self
        if not str(url).lower().startswith(("http://", "https://")):
            raise ValueError(f"{call} needs an http(s) address; got {url!r}")
        wait = as_finite(every, "every", call)
        if wait < 1:
            raise ValueError(
                f"{call} needs every= of one second or more; got {every!r}"
            )
        self._page_rows(layer_id, f"{call} cannot follow")
        if layer.kind == "feature_charts":
            raise ValueError(
                f"{call} cannot follow {layer_id!r}: Python works out how the charts of a {layer.kind!r} layer divide, "
                "and the page cannot. set_data() draws them again from Python"
            )
        self._describe(layer, follow={"url": str(url), "every": wait})
        return self

    def on_select(
        self,
        callback: Callable[[Any], Any],
        *,
        kind: str = "index",
        layer_id: str | None = None,
    ) -> Self:
        """Call a function each time the viewer changes what is selected.

        The layer is made selectable when it is not. A saved page has no Python behind it, so nothing is called there.

        Args:
            callback: With `kind="index"`, called with the row numbers of the selected features in the layer's data,
                counted from 0; an empty list when the selection was cleared. With `kind="box"`, called with each box
                that is dragged, whatever it touches, as `(west, south, east, north)` in degrees. On a turned or tilted
                map these are the outermost degrees of its four corners. `east` is above 180 when the box crosses the
                180° meridian.
            kind: `"index"` or `"box"`.
            layer_id: The layer to select in. `None` takes the topmost one that is `selectable()`, or the topmost that
                can be made so when none is.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            KeyError: when no layer has that id.
            TypeError: when `callback` cannot be called.
            ValueError: when `kind` is not one of the two, when there is no layer to select in, or when the one named
                cannot be made `selectable()`.

        Examples:
            - Keep the rows of the latest selection. The layer is made selectable for it:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(4.9, 52.4)], crs=4326)
                >>> latest = {}
                >>> m = WebMap().points(wells, name="wells").on_select(lambda rows: latest.update(rows=rows))
                >>> dict(m.get_layer("wells").symbology.props["selectable"])
                {'color': '#1a73e8', 'width': 3.0}

                ```

        See Also:
            selected_features: returns the selected rows themselves.
        """
        call = "WebMap.on_select()"
        if kind not in {"index", "box"}:
            raise ValueError(f'{call} kind must be "index" or "box"; got {kind!r}')
        if not callable(callback):
            raise TypeError(
                f"a map callback must be callable; got {type(callback).__name__}"
            )
        chosen = self._selection_layer(layer_id, call)
        if not self.get_layer(chosen).symbology.props.get("selectable"):
            self.selectable(chosen)
        self._events.subscribe("box" if kind == "box" else f"select:{chosen}", callback)
        return self

    def selected_features(self, layer_id: str | None = None) -> Any:
        """Return the features the viewer has selected, with all their columns.

        Args:
            layer_id: The layer to read. `None` takes the topmost selectable one.

        Returns:
            A pyramids `FeatureCollection` of the selected rows of the layer's data, in the data's own CRS and order.
            It has no rows when nothing is selected, and until the map has been on screen in a notebook.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer is not `selectable()`, or no layer is.

        Examples:
            - Nothing is selected until someone does:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame({"depth": [7]}, geometry=[Point(4.9, 52.4)], crs=4326)
                >>> m = WebMap().points(wells, name="wells").selectable("wells")
                >>> len(m.selected_features("wells")), list(m.selected_features().columns)
                (0, ['depth', 'geometry'])

                ```

        See Also:
            features_within: returns the features inside a shape the viewer drew.
        """
        call = "WebMap.selected_features()"
        chosen = self._selection_layer(layer_id, call, selectable=True)
        state = getattr(self._widget, "selected", None) or {}
        numbers = (state.get("selected") or {}).get(chosen, [])
        shown = self._on_screen.get(chosen)
        source = str(self.get_layer(chosen).source_id)
        reference = self._sources[source] if shown is None else shown[0]
        return _rows_of(
            reference, self._rows_on_screen(self._on_screen, chosen, numbers)
        )

    def features_within(self, layer_id: str, *, whole: bool = False) -> Any:
        """Return the features of a layer that the shapes drawn on the map touch or contain.

        The viewer draws the shapes with the control `measure()` adds. They are compared with the features where the map
        drew those, so data without a CRS counts as lon/lat, or as what `labels(crs=)` said it is in. Features a filter
        hides are returned too.

        Args:
            layer_id: A layer drawn from a table. It does not have to be selectable.
            whole: `True` returns only the features that lie inside a shape entirely.

        Returns:
            A pyramids `FeatureCollection` of the rows, in the data's own CRS and order. It has no rows when nothing is
            drawn.

        Raises:
            KeyError: when no layer has that id.
            RuntimeError: when the map has not been on screen yet.
            ValueError: when the layer is not drawn from a table of features.

        See Also:
            drawn_features: returns the shapes themselves.
        """
        call = "WebMap.features_within()"
        layer = self.get_layer(layer_id)
        reference = self._sources.get(str(layer.source_id))
        table: Any = None if reference is None else reference.open()
        if not hasattr(table, "geometry"):
            raise ValueError(
                f"{call} needs a layer drawn from a table of features; {layer_id!r} is a {layer.kind!r} layer"
            )
        host: Any = self  # drawing is another mixin of the same map
        shapes = host.drawn_features()
        if not len(shapes):
            return _rows_of(reference, [])
        # Compared where the map drew them when it did: a table without a CRS of its own was placed by the layer's.
        placed = self._renderer.drawn[layer_id].source_spec
        if not self._holds_rows(layer_id):
            placed = table
        moved = shapes if placed.crs is None else shapes.to_crs(placed.crs)
        area = moved.union_all()
        inside = placed.within(area) if whole else placed.intersects(area)
        found = [int(row) for row in inside.to_numpy().nonzero()[0]]
        return _rows_of(reference, _own_rows(table, placed, found))

    def _selection_layer(
        self, layer_id: str | None, call: str, *, selectable: bool = False
    ) -> str:
        """Resolve the layer a selection is made in.

        Args:
            layer_id: The caller's choice, or `None` for the topmost.
            call: The public method, for the messages.
            selectable: Whether it has to be selectable already.

        Returns:
            The layer's id.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when no layer will do.
        """

        def fits(layer: Any) -> bool:
            """Whether a selection can be made in a layer."""
            props = layer.symbology.props
            if props.get("follow"):
                return False
            if selectable:
                return bool(props.get("selectable"))
            return self._has_outlines(layer.id) and self._holds_rows(layer.id)

        if layer_id is not None:
            if self.get_layer(layer_id).symbology.props.get("follow"):
                raise ValueError(
                    f"{call}: the page reads the features of {layer_id!r} by itself, and Python does not have them"
                )
            if selectable and not fits(self.get_layer(layer_id)):
                raise ValueError(
                    f"{call}: layer {layer_id!r} is not selectable; call selectable({layer_id!r}) first"
                )
            return self.get_layer(layer_id).id
        able = [layer for layer in self._layer_tree if fits(layer)]
        held = [layer for layer in able if layer.symbology.props.get("selectable")]
        if not able:
            raise ValueError(
                f"{call} has no layer to select in: "
                + (
                    "call selectable() on one first"
                    if selectable
                    else "draw points, lines or polygons first"
                )
            )
        return (held or able)[-1].id

    def _selectable_rows(self) -> dict[str, tuple[Any, Any]]:
        """Return the data of every selectable layer, as it is drawn now.

        Returns:
            By layer id, the reference to the caller's data and the table the page was given.
        """
        return {
            layer.id: (
                self._sources[str(layer.source_id)],
                self._renderer.drawn[layer.id].source_spec,
            )
            for layer in self._layer_tree
            if layer.symbology.props.get("selectable")
            and layer.id in self._renderer.drawn
        }

    @staticmethod
    def _rows_on_screen(
        on_screen: Mapping[str, tuple[Any, Any]], layer_id: str, numbers: list[int]
    ) -> list[int]:
        """Turn the numbers features have on the page into rows of the caller's data.

        The page numbers the features it was given. Those are the rows of the data unless some could not be placed on
        the map, and then the table's index says which row each one was.

        Args:
            on_screen: What :meth:`_selectable_rows` returned when the widget was built.
            layer_id: A selectable layer.
            numbers: The features' numbers.

        Returns:
            The rows, counted from 0.
        """
        if layer_id not in on_screen:
            return []
        reference, table = on_screen[layer_id]
        return _own_rows(reference.open(), table, numbers)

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
        table = self._page_rows(layer_id, f"{call} cannot filter")
        held = self._page_columns(table)
        if column not in held:
            raise KeyError(
                f"{call}: layer {layer_id!r} has no column {column!r}; it has {held}"
            )
        return table[column]

    @staticmethod
    def _page_columns(table: Any) -> list[str]:
        """Return the columns of a table that the page can look up.

        Args:
            table: The features, as the page is given them.

        Returns:
            The names, without the shape. A page finds a value by a name, so a column that is a number is none it could
            look up.
        """
        shape = table.geometry.name
        return [n for n in table.columns if isinstance(n, str) and n != shape]

    def _page_rows(self, layer_id: str, refusal: str) -> Any:
        """Return the table a layer is drawn from, when the page holds its features one by one.

        Args:
            layer_id: The layer.
            refusal: How the message starts: the public method, and what it cannot do.

        Returns:
            The table, as the page is given it.

        Raises:
            ValueError: for an image, clusters, vector tiles, or a layer deck.gl draws.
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
                f"{refusal} {layer_id!r}: the page does not hold the features of this "
                f"{self.get_layer(layer_id).kind!r} layer one by one. It does for points, lines, polygons and labels "
                "drawn from a table; big=False keeps a large one there"
            )
        return table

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

    def _holds_rows(self, layer_id: str) -> bool:
        """Whether each feature on the page is a row of a table: a cluster is several.

        Args:
            layer_id: The layer to ask about.

        Returns:
            `True` for a layer drawn from a table as it is.
        """
        drawn = self._renderer.drawn.get(layer_id)
        return drawn is not None and hasattr(drawn.source_spec, "geometry")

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


def _own_rows(own: Any, placed: Any, numbers: list[int]) -> list[int]:
    """Turn rows of the table a layer was drawn from into rows of the caller's.

    Args:
        own: The caller's table.
        placed: The table as it was placed on the map, which lacks the rows that could not be.
        numbers: Rows of `placed`, counted from 0.

    Returns:
        The same features' rows in `own`.
    """
    if len(own) == len(placed):
        return [int(number) for number in numbers]
    return [int(row) for row in own.index.get_indexer(placed.index[list(numbers)])]


def _rows_of(reference: Any, rows: list[int]) -> Any:
    """Return some rows of a layer's data as pyramids' own type.

    Args:
        reference: The reference to the data.
        rows: The rows, counted from 0.

    Returns:
        A `FeatureCollection`.
    """
    from pyramids.feature import FeatureCollection

    table = reference.open()
    picked = table.iloc[rows]
    return (
        picked if isinstance(picked, FeatureCollection) else FeatureCollection(picked)
    )
