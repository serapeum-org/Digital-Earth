"""CuttingMixin — cutting a layer with a sphere, a map polygon or a line drawn by hand.

They stand beside the plane, box and threshold tools of :class:`~digitalearth.three_d.app.interaction.InteractionMixin`
and work the same way: the layer is hidden and its cut copy drawn in its place, and the figure's description is left
alone.
"""

from typing import TYPE_CHECKING, Any

import numpy as np

from digitalearth.three_d.core.actors import without_gaps
from digitalearth.three_d.decoration.furniture import handles_beside_data

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["CuttingMixin"]


class CuttingMixin(_MixinBase):
    """Adds :meth:`clip_sphere`, :meth:`clip_to` and :meth:`slice_path` to a :class:`Scene3D`."""

    def clip_sphere(
        self,
        layer_id: str,
        *,
        center: Any = None,
        radius: float | None = None,
        inside: bool = False,
        **kwargs: Any,
    ) -> Any:
        """Cut a layer with a sphere the viewer can drag, to look into it or to keep only a ball of it.

        Args:
            layer_id: The layer to cut.
            center: Where the sphere starts, in the scene's coordinates. `None` is the middle of the layer.
            radius: How big it is. `None` is a quarter of the layer's size.
            inside: Whether to keep what is inside the sphere rather than what is outside.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh` for the cut copy.

        Returns:
            The cut copy's actor. It is drawn again each time the sphere is let go.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer drew nothing.
        """
        lift = self.renderer.lift_of(layer_id)
        mesh = without_gaps(self._cut_mesh(layer_id, kwargs, lift))
        stretch = np.array([1.0, 1.0, self.vertical_exaggeration])
        middle = np.array(mesh.center if center is None else center, dtype="float64")
        if center is not None:
            middle[2] += lift
        size = mesh.length / 4 if radius is None else float(radius)
        name = f"{layer_id}-clip-sphere"
        whole = mesh.cell_data_to_point_data(pass_cell_data=True)

        def _cut(at: Any, _widget: Any = None) -> None:
            away = np.linalg.norm(np.asarray(mesh.points) * stretch - at, axis=1)
            whole.point_data["away"] = away - size
            cut = whole.clip_scalar(scalars="away", value=0.0, invert=inside)
            self._draw_cut(cut, mesh, layer_id, name, kwargs, lift)

        with handles_beside_data(self.plotter):
            self.plotter.add_sphere_widget(
                _cut,
                center=middle * stretch,
                radius=size,
                style="wireframe",
                color="grey",
            )
        return self.plotter.actors.get(name)

    def clip_to(
        self,
        layer_id: str,
        area: Any = None,
        *,
        inside: bool = True,
        area_crs: Any = None,
        surface: str | None = None,
        keep: str = "below",
        **kwargs: Any,
    ) -> Any:
        """Cut a layer along the outline of a map polygon, straight down, or along a terrain.

        The outline can be that of a catchment or a country. A terrain takes away the part of a volume that sticks out
        of the ground.

        Args:
            layer_id: The layer to cut.
            area: The polygon: a `FeatureCollection`, all of whose features are used, or the `(N, 2)` corners of one.
            inside: Whether to keep what is inside the outline rather than what is outside.
            area_crs: What the corners are in, when the area does not say. `None` is the scene's CRS.
            surface: The id of the terrain or mesh to cut along instead of an area. What lies beside it is cut away,
                since nothing says how high the ground is there.
            keep: Which side of the surface to keep: `"below"` or `"above"`.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh` for the cut copy.

        Returns:
            The cut copy's actor, or `None` when nothing is left.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer or the surface drew nothing, the area has no polygon, the scene is a globe, there
                is not one of `area` and `surface`, or `keep` is neither side.

        Examples:
            - Keep the left half of a relief:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.terrain(np.zeros((9, 9)), name="ground")
                >>> half = scene.clip_to("ground", [(-1, -1), (4, -1), (4, 9), (-1, 9)])
                >>> round(half.bounds[1], 3)
                4.0
                >>> scene.close()

                ```
        """
        from digitalearth.three_d.builders.vector import _polygon_parts
        from digitalearth.three_d.builders.volume import reprojected_path

        if self.renderer.on_globe:
            raise ValueError("clip_to() cuts a flat map, and this scene is a globe")
        if (area is None) == (surface is None):
            raise ValueError("clip_to() cuts along an area or a surface, and needs one")
        if surface is not None:
            return self._clip_to_surface(layer_id, surface, keep, kwargs)
        if hasattr(area, "geometry"):
            placed = self._place(area, layer="clip_to")
            parts = [
                part for shape in placed.geometry for part in _polygon_parts(shape)
            ]
        else:
            corners = np.asarray(area, dtype="float64")
            if corners.ndim != 2 or len(corners) < 3:
                raise ValueError("clip_to() needs an area with at least 3 corners")
            parts = [(reprojected_path(self, corners, area_crs), [])]
        if not parts:
            raise ValueError("clip_to() needs an area, and there is no polygon in it")
        mesh = without_gaps(self._cut_mesh(layer_id, kwargs))
        outside = np.full(mesh.n_points, np.inf)
        for exterior, holes in parts:
            away = _beyond(mesh, exterior)
            for hole in holes:
                away = np.maximum(away, -_beyond(mesh, hole))
            outside = np.minimum(outside, away)
        whole = mesh.cell_data_to_point_data(pass_cell_data=True)
        whole.point_data["away"] = outside
        cut = whole.clip_scalar(scalars="away", value=0.0, invert=inside)
        name = f"{layer_id}-clip-to"
        self._draw_cut(cut, mesh, layer_id, name, kwargs)
        return self.plotter.actors.get(name)

    def _clip_to_surface(
        self, layer_id: str, surface: str, keep: str, style: dict[str, Any]
    ) -> Any:
        """Cut a layer along another one that is a surface.

        Args:
            layer_id: The layer to cut.
            surface: The layer it is cut along.
            keep: The side to keep.
            style: The cut copy's keywords.

        Raises:
            ValueError: for a side there is not, or a surface that drew nothing.
        """
        from digitalearth.three_d.core.placement import DrapePlacement

        if keep not in ("below", "above"):
            raise ValueError(f"clip_to(keep=) is 'below' or 'above', got {keep!r}")
        ground = self.mesh_of(surface)
        if ground is None or getattr(ground, "area", 0.0) <= 0:
            raise ValueError(f"layer {surface!r} has no surface to cut along")
        mesh = without_gaps(self._cut_mesh(layer_id, style))
        points = np.asarray(mesh.points, dtype="float64")
        level = DrapePlacement.on(ground, 0.0).points(points)[:, 2]
        known = np.isfinite(level)
        whole = mesh.cell_data_to_point_data(pass_cell_data=True)
        side = 1.0 if keep == "below" else -1.0
        whole.point_data["away"] = np.where(known, side * (points[:, 2] - level), 0.0)
        if not known.all():
            whole = whole.extract_points(known, adjacent_cells=False)
        name = f"{layer_id}-clip-to"
        cut = (
            whole.clip_scalar(scalars="away", value=0.0, invert=True)
            if whole.n_cells
            else whole
        )
        self._draw_cut(cut, mesh, layer_id, name, style)
        return self.plotter.actors.get(name)

    def slice_path(self, layer_id: str, **kwargs: Any) -> Any:
        """Slice a volume along a curve the viewer can bend, as a fence through a geological model.

        Args:
            layer_id: The volume to slice.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh_slice_spline`, such as `n_handles` and
                `initial_points`.

        Returns:
            The slice's actor.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer drew nothing.
        """
        # VTK takes the widget's spline for a plain object if the module that defines it is not loaded yet, and goes on
        # doing so for every spline after it, such as the next cross_section().
        from vtkmodules import vtkCommonComputationalGeometry  # noqa: F401

        if kwargs.get("initial_points") is not None:
            kwargs.setdefault("n_handles", len(kwargs["initial_points"]))
        lift = self.renderer.lift_of(layer_id)
        mesh = self._cut_mesh(layer_id, kwargs, lift)
        with handles_beside_data(self.plotter):
            actor = self.plotter.add_mesh_slice_spline(mesh, **kwargs)
        return self.renderer.follow(layer_id, None, actor, lift)

    def _cut_mesh(self, layer_id: str, style: dict[str, Any], lift: float = 0.0) -> Any:
        """Hide a layer and return its mesh, having settled how its cut copy is lit.

        Args:
            layer_id: The layer to cut.
            style: The copy's keywords, changed in place.
            lift: How far to raise the mesh, for a tool the viewer drags to it. A cut along the map works on the layer's
                own heights.
        """
        # The set-up of the tools in `InteractionMixin`, which is composed beside this mixin.
        scene: Any = self
        scene._unlit_if_volume(layer_id, style)
        return scene._widget_mesh(layer_id, lift)

    def _draw_cut(
        self,
        cut: Any,
        mesh: Any,
        layer_id: str,
        name: str,
        style: dict[str, Any],
        lift: float = 0.0,
    ) -> None:
        """Draw a cut copy in place of the last one.

        Args:
            cut: What is left of the layer.
            mesh: The whole layer, whose active array the copy is coloured by.
            layer_id: The layer.
            name: The copy's name on the plotter.
            style: Its keywords.
            lift: How far above the layer's place it was cut.
        """
        if not cut.n_cells:
            self.plotter.remove_actor(name)
            return
        copy = self.plotter.add_mesh(
            cut,
            name=name,
            reset_camera=False,
            **{"scalars": mesh.active_scalars_name, **style},
        )
        self.renderer.follow(layer_id, name, copy, lift)


def _beyond(mesh: Any, ring: np.ndarray) -> np.ndarray:
    """Return how far each point of a mesh is outside a ring on the map, negative inside it.

    Args:
        mesh: The mesh.
        ring: The ring's `(N, 2)` corners.
    """
    from digitalearth.three_d.builders.vector import _extrude_ring

    # A wall tall enough to go clean through, whatever the relief.
    low, high = mesh.bounds[4:]
    reach = max(high - low, mesh.length) + 1.0
    wall = _extrude_ring(np.asarray(ring, dtype="float64")[:, :2], 3 * reach)
    wall = wall.triangulate().translate((0.0, 0.0, low - reach))
    wall = wall.compute_normals(auto_orient_normals=True)
    return np.asarray(mesh.compute_implicit_distance(wall)["implicit_distance"])
