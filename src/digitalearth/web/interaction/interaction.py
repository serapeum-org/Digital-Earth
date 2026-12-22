"""InteractionMixin — what the viewer does on a map in a notebook, in Python.

A map in a notebook reports where it was clicked and where it has been moved to. These methods hand that to a callback,
or answer it when asked. A saved page has no Python behind it, so it draws the same map and reports nothing.
"""

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, Self

from digitalearth.base.spec import Viewport
from digitalearth.web.core.base import as_finite
from digitalearth.web.interaction.events import view_from_state

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["InteractionMixin"]


class InteractionMixin(_MixinBase):
    """Clicks, the live view, and the value beneath a point."""

    def on_click(self, callback: Callable[[float, float], Any]) -> Self:
        """Call a function each time the map is clicked.

        It is told for this map whichever cell it is displayed in, and still after the map is displayed again.

        Args:
            callback: Called with the longitude and latitude that were clicked. What it prints goes to the notebook's
                log; to show something, write to an ``ipywidgets.Output``. An error in it is logged.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            TypeError: when `callback` cannot be called.

        Note:
            Clicking exactly the same position twice in a row is reported once.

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
        """
        if not self._events.unsubscribe(callback):
            raise ValueError(f"this map is not calling {callback!r}")
        return self

    def current_view(self) -> Viewport | None:
        """Return where the viewer is looking now.

        `viewport` is where the map was built to look. This is where it has been panned and zoomed to since.

        Returns:
            The center, the zoom and, while the view is on one world, the bounds, in EPSG:4326. ``None`` until the map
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
            lon: Longitude, in degrees.
            lat: Latitude, in degrees.
            layer_id: The raster layer; ``None`` reads the topmost visible one.

        Returns:
            The value of the band the layer draws, or one value per band for a composite. ``None`` where the raster has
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
        values = self._sample(self._sources[layer_id].open(), position, listed)
        return values if isinstance(bands, tuple) else values[0]

    def _raster_layer(self, layer_id: str | None, call: str) -> str:
        """Resolve the layer a value is read from.

        Args:
            layer_id: The caller's choice, or ``None`` for the topmost visible raster.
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
            position: ``(lon, lat)``.
            bands: The bands, numbered from 1 as this package does.

        Returns:
            One value per band, ``None`` where there is none.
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
