"""SplatMixin — a scanned scene drawn as Gaussian splats, by the tier's own script in the page."""

import base64
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.spec import LayerSpec, Symbology
from digitalearth.base.splats import Splats
from digitalearth.web.builders.deckrows import whole_turns
from digitalearth.web.core.base import _require_layer_api, as_finite

if TYPE_CHECKING:
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:
    _MixinBase = object

__all__ = ["PageLayer", "SplatMixin", "draw_gaussian_splats"]

#: How many metres a degree of latitude is, near enough to frame a scan with.
_DEGREE = 111_320.0


@dataclass
class PageLayer:
    """A layer the page draws with a script of ours, which a call adds.

    Attributes:
        id: The layer's id.
        method: The call that adds it.
        options: What the call is given after the id.
        layout: Whether the layer is shown, where a MapLibre layer says it.
        paint: Nothing: the script has the colours.
        type: What MapLibre calls a layer it does not draw itself.
    """

    id: str
    method: str
    options: dict[str, Any]
    layout: dict[str, Any] | None = None
    paint: dict[str, Any] | None = None
    type: str = "custom"

    def __call__(self, widget: Any) -> None:
        """Add the layer to a widget.

        Args:
            widget: The MapLibre widget being assembled.
        """
        shown = (self.layout or {}).get("visibility") != "none"
        widget.add_call(self.method, self.id, {**self.options, "visible": shown})


def packed(splats: Splats) -> str:
    """Return splats as the text a page carries them in.

    Args:
        splats: The splats.

    Returns:
        32 bytes each, in base64: the place and the size as 32-bit numbers, the colour and the rotation as bytes.

    Examples:
        - One splat takes 32 bytes:
            ```python
            >>> import base64
            >>> from digitalearth.base.splats import Splats
            >>> from digitalearth.web.builders.splats import packed
            >>> len(base64.b64decode(packed(Splats.read([[0, 0, 0]], 1))))
            32

            ```
    """
    row = np.dtype(
        [
            ("place", "<f4", 3),
            ("size", "<f4", 3),
            ("colour", "u1", 4),
            ("turn", "u1", 4),
        ]
    )
    held = np.empty(len(splats.places), dtype=row)
    held["place"] = splats.places
    held["size"] = splats.sizes
    held["colour"] = splats.colours
    held["turn"] = np.round(splats.rotations * 127 + 128)
    return base64.b64encode(held.tobytes()).decode("ascii")


def draw_gaussian_splats(web_map: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the page layer of a described scan.

    Args:
        web_map: The map being drawn.
        data: The layer's source: the splats.
        layer: The layer's description, which says where they stand.

    Returns:
        A :class:`~digitalearth.web.render.renderer.DrawnLayer` that adds itself to the page, or `None` when there are
        no splats and the map is not `strict`.

    Raises:
        TypeError: when the source is something else than splats.
        ValueError: when the description does not say where they stand.
        OffLimbError: when there are no splats and the map is `strict`.
    """
    from digitalearth.web.render.renderer import CALL_ROUTE, DrawnLayer, required_props

    props = required_props(layer, "at", "altitude")
    if not isinstance(data, Splats):
        raise TypeError(
            f"layer {layer.id!r} draws splats, as digitalearth.base.splats.Splats.read() makes them; got "
            f"{type(data).__name__}"
        )
    splats = data.known()
    if not len(splats.places):
        web_map._skipped(layer.id, "there are no splats to draw")
        return None
    lng, lat = props["at"]
    options = {
        "at": [lng - float(whole_turns(lng)), lat],
        "altitude": props["altitude"],
        "splats": packed(splats),
    }
    return DrawnLayer(
        source_id=None,
        source_spec=None,
        layer=PageLayer(layer.id, "addSplats", options),
        route=CALL_ROUTE,
    )


class SplatMixin(_MixinBase):
    """Adds :meth:`gaussian_splats` to a :class:`~digitalearth.web.map.WebMap`."""

    def gaussian_splats(
        self,
        centers: Any,
        scales: Any,
        *,
        at: tuple[float, float],
        altitude: float = 0.0,
        crs: Any = 4326,
        rotations: Any = None,
        colors: Any = None,
        opacities: Any = None,
        transform: Any = None,
        name: str | None = None,
        visible: bool = True,
    ) -> Self:
        """Draw Gaussian splats: soft blobs that together show a scanned scene.

        Each is solid in its middle and fades outwards. They are sorted by distance as the view turns, so that the
        nearer ones cover the others. Tilt the map to see a scan from the side: `WebMap(pitch=60)`.

        Args:
            centers: The `(N, 3)` places, in metres east, north and up from `at`.
            scales: How large each is, in metres: `(N, 3)` standard deviations along its own axes, one number per splat,
                or one for all of them.
            at: The place on the map that the scan is measured from, as `(x, y)`.
            altitude: How high that place is, in metres.
            crs: What `at` is measured in; longitude and latitude by default.
            rotations: Which way each is turned, as `(N, 4)` quaternions `(w, x, y, z)`. `None` leaves their axes along
                east, north and up.
            colors: Their `(N, 3)` colours, from 0 to 1, or as bytes or other whole numbers up to 255. `None` is white.
            opacities: How solid each is in its middle, from 0 to 1; one number per splat, or one for all. `None` is 1.
            transform: The 4 by 4 matrix from the scan's own coordinates to metres east, north and up. It may move, turn
                and scale them, the same in every direction.
            name: What a layer switcher calls this layer; `None` uses its generated id.
            visible: Whether the layer starts visible.

        Returns:
            The same map instance, so builder calls chain.

        Raises:
            ValueError: for numbers that do not fit the splats or are out of range, or a matrix that does more than
                move, turn and scale.

        Note:
            The page carries every splat, at about 43 characters each: a scan of 100,000 makes it 4 MB larger.

            A map with no view of its own opens on the scan: the box around the splats, three standard
            deviations out, is noted for this layer, and goes with it when the layer is removed.

        Examples:
            - Two blobs in Utrecht, the second three metres wide:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap(pitch=60).gaussian_splats(
                ...     [[0, 0, 1], [5, 0, 1]],
                ...     [[1, 1, 1], [3, 1, 1]],
                ...     at=(5.1214, 52.0907),
                ...     colors=[[1, 0, 0], [0, 0, 1]],
                ...     name="scan",
                ... )
                >>> m.layer_ids
                ['scan']

                ```
            - The map frames on the scan, a little beyond its two blobs:
                ```python
                >>> from digitalearth.web import WebMap
                >>> m = WebMap().gaussian_splats([[0, 0, 0], [100, 50, 10]], [1, 2], at=(5.12, 52.09))
                >>> [round(edge, 4) for edge in m.set_bounds().viewport.bounds.as_bbox()]
                [5.12, 52.09, 5.1215, 52.0905]

                ```
            - Once the scan is removed, the map frames on the layer that is left:
                ```python
                >>> import geopandas as gpd
                >>> from shapely.geometry import Point
                >>> from digitalearth.web import WebMap
                >>> wells = gpd.GeoDataFrame(geometry=[Point(0, 0), Point(1, 1)], crs=4326)
                >>> m = WebMap().gaussian_splats([[0, 0, 0], [100, 50, 10]], [1, 2], at=(5.12, 52.09), name="scan")
                >>> m = m.points(wells, name="wells")
                >>> m.remove_layer("scan").set_bounds().viewport.bounds.as_bbox()
                [0.0, 0.0, 1.0, 1.0]

                ```

        See Also:
            digitalearth.three_d.scene3d.Scene3D.gaussian_splats: the same on the desktop.
        """
        call = "WebMap.gaussian_splats()"
        _require_layer_api()
        splats = Splats.read(
            centers,
            scales,
            rotations=rotations,
            colors=colors,
            opacities=opacities,
            transform=transform,
        )
        east, north = (as_finite(value, "at", call) for value in at)
        lon, lat = self._as_display_point(east, north, crs)
        altitude = as_finite(altitude, "altitude", call)
        layer_id = self._layer_id("splats", name)
        self._index_layer(
            layer_id,
            name,
            kind="gaussian_splats",
            visible=visible,
            source=splats,
            placed=splats,
            symbology=Symbology(
                props={"at": (float(lon), float(lat)), "altitude": altitude}
            ),
        )
        held = splats.known()
        if len(held.places):
            reach = 3 * held.sizes.max(axis=1, keepdims=True)
            low = (held.places - reach).min(axis=0)
            high = (held.places + reach).max(axis=0)
            wide = _DEGREE * max(np.cos(np.radians(lat)), 1e-6)
            self._note_bounds(
                [
                    lon + low[0] / wide,
                    lat + low[1] / _DEGREE,
                    lon + high[0] / wide,
                    lat + high[1] / _DEGREE,
                ],
                already_lonlat=True,
            )
            # Noted once the layer is on the map, so it is filed here and not with the next layer's own notes.
            self._file_extent(layer_id)
        self._last_layer_id = layer_id
        return self
