"""SplatMixin — a scanned scene drawn as Gaussian splats.

A capture of a building or a landscape can be kept as a cloud of soft coloured blobs, each with a size, a direction and
an opacity, instead of a surface. Drawn over each other from back to front they look like a photograph. This draws them
from arrays; reading the files they come in is not done here.
"""

from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.spec import LayerSpec
from digitalearth.base.splats import Splats
from digitalearth.three_d.core.layer import drawing_props

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["SplatMixin"]

#: The arrays the splats carry.
_SIZE, _TURN, _COLOUR = "size", "rotation", "colour"
#: How far the view has to turn before the splats are sorted again, as the cosine of the angle: about a degree.
_TURNED = 0.9998


class SplatMixin(_MixinBase):
    """Adds :meth:`gaussian_splats` to a :class:`~digitalearth.three_d.scene3d.Scene3D`."""

    def gaussian_splats(
        self,
        centers: Any,
        scales: Any,
        *,
        rotations: Any = None,
        colors: Any = None,
        opacities: Any = None,
        transform: Any = None,
        name: Any = None,
        visible: bool = True,
    ) -> Self:
        """Draw Gaussian splats: soft blobs that together show a scanned scene.

        Each is solid in its middle and fades outwards. They are sorted by distance as the view turns, so that the
        nearer ones cover the others. See-through layers in the same scene are then drawn in the order they were added.

        A page the browser draws, which is what `save("page.html")` writes, leaves them out and logs a warning.
        Pictures, films, and a page the server draws (`serve(mode="server")`)
        show them. A model file such as `.glb` holds them as points.

        Args:
            centers: The `(N, 3)` places.
            scales: How large each is: `(N, 3)` standard deviations along its own axes, one number per splat, or one for
                all of them.
            rotations: Which way each is turned, as `(N, 4)` quaternions `(w, x, y, z)`. `None` leaves their axes along
                the scene's.
            colors: Their `(N, 3)` colours, from 0 to 1, or as bytes or other whole numbers up to 255. `None` is white.
            opacities: How solid each is in its middle, from 0 to 1; one number per splat, or one for all. `None` is 1.
            transform: The 4 by 4 matrix from the splats' own coordinates to the scene's, which puts a scan on the map.
                It may move, turn and scale them, the same in every direction.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.

        Returns:
            This scene.

        Raises:
            ValueError: for numbers that do not fit the splats or are out of range, or a matrix that does more than
                move, turn and scale.

        Examples:
            - Two blobs, the second stretched along x:
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.gaussian_splats(
                ...     [[0, 0, 0], [5, 0, 0]],
                ...     [[1, 1, 1], [3, 1, 1]],
                ...     colors=[[1, 0, 0], [0, 0, 1]],
                ...     name="scan",
                ... )
                >>> scene.mesh_of("scan").n_points
                2
                >>> scene.close()

                ```
        """
        splats = Splats.read(
            centers,
            scales,
            rotations=rotations,
            colors=colors,
            opacities=opacities,
            transform=transform,
        )
        self._add_described_layer(
            kind="gaussian_splats",
            data=splats.places,
            name=name,
            visible=visible,
            sizes=splats.sizes,
            rotations=splats.rotations,
            colours=splats.colours,
        )
        return self


def draw_gaussian_splats(
    scene: Any, data: Any, layer: LayerSpec
) -> tuple[Any, Any] | None:
    """Draw the splats a `gaussian_splats` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the centres.
        layer: The layer's description, whose props carry the sizes, the rotations and the colours.

    Returns:
        The `(points, actor)` pair, or `None` when there are no splats and the scene is not `strict`.
    """
    import pyvista as pv
    import vtk

    props = drawing_props(layer.symbology.props)
    places = np.asarray(data, dtype="float64")
    held = {
        _SIZE: np.asarray(props["sizes"], dtype="float32"),
        _TURN: np.asarray(props["rotations"], dtype="float32"),
        _COLOUR: np.asarray(props["colours"], dtype="uint8"),
    }
    known = np.isfinite(places).all(axis=1)
    for name in (_SIZE, _TURN):
        known &= np.isfinite(held[name]).all(axis=1)
    if not known.any():
        scene._skip_empty("gaussian_splats", "there are no splats")
        return None
    cloud = pv.PolyData(places[known])
    for name, values in held.items():
        cloud.point_data[name] = values[known]
    mapper = vtk.vtkPointGaussianMapper()
    mapper.SetInputData(cloud)
    mapper.EmissiveOff()
    mapper.AnisotropicOn()
    mapper.SetScaleFactor(1.0)
    mapper.SetScaleArray(_SIZE)
    mapper.SetRotationArray(_TURN)
    mapper.SetScalarModeToUsePointFieldData()
    mapper.SelectColorArray(_COLOUR)
    mapper.SetColorModeToDirectScalars()
    actor = vtk.vtkActor()
    actor.SetMapper(mapper)
    actor.ForceTranslucentOn()
    scene.plotter.add_actor(actor, reset_camera=None, render=False)
    _keep_sorted(scene.plotter.renderer, cloud, actor)
    return cloud, actor


def _holds_splats(renderer: Any) -> bool:
    """Return whether anything a renderer draws is a cloud of splats.

    Args:
        renderer: The renderer.
    """
    parts = renderer.GetActors()
    mappers = [
        parts.GetItemAsObject(index).GetMapper()
        for index in range(parts.GetNumberOfItems())
    ]
    return any(
        mapper is not None and mapper.IsA("vtkPointGaussianMapper")
        for mapper in mappers
    )


def _keep_sorted(renderer: Any, cloud: Any, actor: Any) -> None:
    """Put the splats in order from back to front before each picture whose view has turned.

    Args:
        renderer: The renderer they are drawn by.
        cloud: The splats, sorted in place.
        actor: Their actor, which says whether they are still in the scene.
    """
    # VTK would otherwise mix see-through things without regard to which is in front.
    renderer.SetUseOIT(False)
    last: list[Any] = [None]

    def _sort(_renderer: Any, _event: str) -> None:
        if not renderer.HasViewProp(actor):
            renderer.RemoveObserver(watch)
            if not _holds_splats(renderer):
                renderer.SetUseOIT(True)
                smoothing = renderer.GetPass()
                if smoothing is not None:
                    # It keeps its last frame when there is nothing left to draw, which would show the splats still.
                    smoothing.ReleaseGraphicsResources(renderer.GetRenderWindow())
            return
        view = np.array(renderer.GetActiveCamera().GetDirectionOfProjection())
        # Heights are drawn stretched by the scene's vertical exaggeration.
        view = view * np.array(actor.GetScale())
        view /= np.linalg.norm(view)
        if last[0] is not None and view @ last[0] > _TURNED:
            return
        last[0] = view
        order = np.argsort(-(np.asarray(cloud.points) @ view), kind="stable")
        cloud.points = np.asarray(cloud.points)[order]
        for name in (_SIZE, _TURN, _COLOUR):
            cloud.point_data[name] = np.asarray(cloud.point_data[name])[order]
        cloud.Modified()

    watch = renderer.AddObserver("StartEvent", _sort)
