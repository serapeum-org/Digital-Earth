"""NavigationMixin — pointing the camera at a place on the map, on a flat scene or a globe."""

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.camera_path import CameraPath, orientation, oriented
from digitalearth.base.guards import did_you_mean
from digitalearth.base.spec import Camera
from digitalearth.three_d.core.placement import vertical_unit_scale

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["NavigationMixin", "camera_path"]

#: What a keyframe of a tour can say. `duration` is in milliseconds, as on the web tier.
_KEYFRAME_FIELDS = ("center", "distance", "bearing", "pitch", "duration")
#: The ways :meth:`NavigationMixin.navigation` knows of moving the view.
_STYLES = ("trackball", "terrain", "fly")
#: How long a leg takes when its keyframe does not say, in milliseconds. The same as the web tier's.
_LEG_MILLISECONDS = 2000.0
#: How far above the globe the camera stands when nothing says otherwise, in radii: all of it is in view.
_GLOBE_DISTANCE = 3.0


class NavigationMixin(_MixinBase):
    """Adds :meth:`look_at`, :meth:`navigation` and :meth:`orientation_cube` to a :class:`Scene3D`."""

    def navigation(self, style: str = "trackball") -> Self:
        """Choose how the mouse moves the view in the window.

        Args:
            style: `"trackball"` turns the scene freely in any direction, which is how a window opens; `"terrain"` turns
                it like a map on a table, with the horizon always level, the wheel to zoom and Shift to pan; `"fly"`
                flies forwards towards the pointer while the left button is held, and backwards with the right.

        Returns:
            This scene.

        Raises:
            ValueError: for another style.
        """
        if style not in _STYLES:
            raise ValueError(did_you_mean("navigation style", style, _STYLES))
        if style == "terrain":
            self.plotter.enable_terrain_style(mouse_wheel_zooms=True, shift_pans=True)
        elif style == "fly":
            from vtkmodules.vtkInteractionStyle import vtkInteractorStyleFlight

            flight = vtkInteractorStyleFlight()
            # Its speed is a share of the scene's size, so it is the same flight over a valley and over a country.
            flight.SetMotionStepSize(self.plotter.length / 500)
            flight.SetMotionAccelerationFactor(10)
            self.plotter.iren.style = flight
        else:
            self.plotter.enable_trackball_style()
        return self

    def orientation_cube(self, *, animate: bool = True) -> Self:
        """Add axes in the corner of the window that turn the view when clicked.

        Clicking an end of an axis looks along it, so a click on Z looks straight down.

        Args:
            animate: Whether the camera moves there smoothly instead of at once.

        Returns:
            This scene.

        See Also:
            digitalearth.three_d.decoration.decoration.DecorationMixin.orientation_axes: The same axes without clicks.
        """
        self.plotter.add_camera_orientation_widget(animate=animate)
        return self

    def look_at(
        self,
        lon: float,
        lat: float,
        *,
        distance: float | None = None,
        bearing: float | None = None,
        pitch: float | None = None,
        crs: Any = 4326,
    ) -> Self:
        """Point the camera at a place, given the way a map gives it.

        On a flat scene the camera looks at the ground there: the terrain if there is one. On a globe the place is
        brought to the middle of the picture.

        Args:
            lon: Longitude, or x in `crs`.
            lat: Latitude, or y in `crs`.
            distance: How far from the place to stand: metres, or radii on a globe. `None` keeps the current distance.
            bearing: The compass direction at the top of the picture, in degrees. `None` keeps the current one.
            pitch: How far to tilt up from looking straight down, from 0 to 180 degrees; 90 is level with the ground.
                `None` keeps the current one. A globe is always seen from straight above the place.
            crs: What `lon` and `lat` are in.

        Returns:
            This scene.

        Raises:
            ValueError: for a distance that is not above 0, a pitch out of range or on a globe, or a place that the
                scene's CRS does not reach.

        Examples:
            - Bring Cairo to the middle of a globe:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.globe_points([31.2], [30.0])
                >>> camera = scene.look_at(31.2, 30.0, distance=2).camera
                >>> x, y, z = camera.position
                >>> round(float(np.degrees(np.arctan2(y, x))), 3), round(camera.distance, 3)
                (31.2, 3.0)
                >>> scene.close()

                ```
        """
        self.camera = _camera_over(
            self,
            self.camera,
            center=(lon, lat),
            distance=distance,
            bearing=bearing,
            pitch=pitch,
            crs=crs,
        )
        self.plotter.renderer.ResetCameraClippingRange()
        return self


def _camera_over(
    scene: Any,
    camera: Camera,
    *,
    center: Any = None,
    distance: float | None = None,
    bearing: float | None = None,
    pitch: float | None = None,
    crs: Any = 4326,
) -> Camera:
    """Return a camera moved over a place, keeping whatever is not given.

    Args:
        scene: The scene it looks at.
        camera: Where it is now.
        center: The `(lon, lat)` to look at.
        distance: How far from it to stand: metres, or radii on a globe.
        bearing: The compass direction at the top of the picture.
        pitch: The tilt up from looking straight down.
        crs: What `center` is in.

    Returns:
        The moved camera.

    Raises:
        ValueError: as :meth:`NavigationMixin.look_at` says.
    """
    from digitalearth.three_d.decoration.decoration import _display_point

    if distance is not None and not distance > 0:
        raise ValueError(f"a camera stands some distance away, got {distance!r}")
    place = None
    if center is not None:
        place = _display_point(scene, float(center[0]), float(center[1]), crs)
        if place is None:
            raise ValueError(f"{tuple(center)} is nowhere in the scene's CRS")
    azimuth, elevation, roll = orientation(camera)
    if scene.renderer.on_globe:
        if pitch:
            raise ValueError(
                f"a globe is seen from straight above, so pitch={pitch!r} has no meaning on it"
            )
        if place is not None:
            azimuth, elevation = 90.0 - place[0], place[1]
        around = np.allclose(camera.focal_point, 0.0)
        if distance is None:
            distance = camera.distance - 1.0 if around else _GLOBE_DISTANCE
        turned = (roll if around else 0.0) if bearing is None else bearing
        return oriented(
            camera, (0.0, 0.0, 0.0), 1.0 + distance, azimuth, elevation, turned
        )
    if pitch is not None:
        if not 0 <= pitch <= 180:
            raise ValueError(f"pitch is from 0 to 180 degrees, got {pitch!r}")
        elevation = 90.0 - pitch
    if bearing is not None:
        azimuth = bearing + 180.0
    away = (
        camera.distance
        if distance is None
        else distance * vertical_unit_scale(scene.display_crs)
    )
    focus = (
        camera.focal_point
        if place is None
        else (*place, scene.renderer.ground_height(*place))
    )
    return oriented(camera, focus, away, azimuth, elevation)


def camera_path(
    scene: Any, keyframes: Sequence[Any], *, loop: bool = False, crs: Any = 4326
) -> CameraPath:
    """Turn a tour's keyframes into a flight over a scene.

    Args:
        scene: The scene flown over.
        keyframes: Each a :class:`~digitalearth.base.spec.Camera`, or a mapping with any of `center` (`[lon, lat]`),
            `distance`, `bearing` and `pitch`, as :meth:`NavigationMixin.look_at` takes them, and `duration`, the
            milliseconds it takes to get there. What a keyframe leaves out stays as it was.
        loop: Whether to fly back to the first at the end.
        crs: What every `center` is in.

    Returns:
        The flight.

    Raises:
        ValueError: for fewer than two keyframes, or one that says something else.
    """
    camera, cameras, legs = scene.camera, [], []
    for keyframe in keyframes:
        said: dict[str, Any] = {}
        if isinstance(keyframe, Camera):
            camera = keyframe
        elif isinstance(keyframe, Mapping):
            said = dict(keyframe)
            if "zoom" in said:
                raise ValueError(
                    "a 3-D tour has no zoom levels; say how far away to stand with 'distance'"
                )
            for field in said:
                if field not in _KEYFRAME_FIELDS:
                    raise ValueError(
                        did_you_mean("keyframe field", field, _KEYFRAME_FIELDS)
                    )
            moves = {k: v for k, v in said.items() if k != "duration"}
            camera = _camera_over(scene, camera, crs=crs, **moves)
        else:
            raise ValueError(
                f"a keyframe is a Camera or a mapping, got {type(keyframe).__name__}"
            )
        cameras.append(camera)
        legs.append(float(said.get("duration", _LEG_MILLISECONDS)) / 1000.0)
    # The first keyframe is where the flight starts, so its duration is that of the way back to it.
    return CameraPath.through(cameras, legs[1:] + (legs[:1] if loop else []), loop=loop)
