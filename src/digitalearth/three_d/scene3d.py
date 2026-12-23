"""Scene3D — the public 3-D scene: :class:`Scene3DBase` composed with the capability mixins.

``Scene3D`` is the true-3D counterpart of :class:`digitalearth.static.map.Map`. It owns one
:class:`pyvista.Plotter` (via :class:`~digitalearth.three_d.core.base.Scene3DBase`) and gains its geospatial plot
verbs from mixins — exactly mirroring the 2-D ``Map(GeoLayerBase, RasterMixin, …)`` composition:

- :class:`~digitalearth.three_d.builders.terrain.TerrainMixin` → :meth:`terrain` (DEM/raster → 3-D relief).
- :class:`~digitalearth.three_d.builders.point_cloud.PointCloudMixin` → :meth:`point_cloud` (scattered points / LiDAR).
- :class:`~digitalearth.three_d.builders.flat.FlatMixin` → :meth:`points` / :meth:`polygons` / :meth:`choropleth` (the
  flat Core features, drawn on the ground plane under the 3-D scene).
- :class:`~digitalearth.three_d.builders.mesh.MeshMixin` → :meth:`trimesh` (an unstructured UGRID ``Mesh2d`` drawn as
  one PyVista surface — the unstructured counterpart of :meth:`terrain`).
- :class:`~digitalearth.three_d.builders.volume.VolumeMixin` → :meth:`volume` / :meth:`isosurface` (3-D scalar fields).
- :class:`~digitalearth.three_d.builders.sections.SectionMixin` → :meth:`contours` / :meth:`blocks` / :meth:`slices` /
  :meth:`curtain` (lines, cells and sheets that show what is on or inside the ground).
- :class:`~digitalearth.three_d.builders.vector.VectorMixin` → :meth:`vectors` / :meth:`extruded_polygons`.
- :class:`~digitalearth.three_d.builders.flow.FlowMixin` → :meth:`streamlines` / :meth:`vector_slices` (a flow through a
  cube).
- :class:`~digitalearth.three_d.builders.trajectories.TrajectoryMixin` → :meth:`trajectories` (paths as tubes) /
  :meth:`boreholes` (wells from a table) /
  :meth:`trips` / :meth:`set_time` (things moving along them).
- :class:`~digitalearth.three_d.builders.glyphs.GlyphMixin` → :meth:`columns` / :meth:`tensors` (a solid per place).
- :class:`~digitalearth.three_d.builders.splats.SplatMixin` → :meth:`gaussian_splats` (a scanned scene).
- :class:`~digitalearth.three_d.builders.globe.GlobeMixin` → :meth:`globe` (global field on a textured sphere, via the
  optional, lazily-imported geovista).
- :class:`~digitalearth.three_d.decoration.decoration.DecorationMixin` → :meth:`set_title` / :meth:`text` / :meth:`axes` /
  :meth:`orientation_axes` (what the scene says about itself, rather than what it draws).
- :class:`~digitalearth.three_d.decoration.look.LookMixin` → :meth:`light` / :meth:`inset` /
  :meth:`spread_layers` (lamps, a scene in a corner, layers drawn apart).
- :class:`~digitalearth.three_d.legends.legend.GuideMixin` → :meth:`colorbar` / :meth:`legend` (the colour key, as a
  guide on the layer's own encoding rather than figure decoration a tier draws and forgets).
- :class:`~digitalearth.three_d.app.interaction.InteractionMixin` → :meth:`clip_plane` / :meth:`slice_planes` /
  :meth:`threshold` / :meth:`isovalue` / :meth:`slider` / :meth:`enable_picking` (live widgets and picking —
  below the description seam, so they return a handle rather than recording a layer).
- :class:`~digitalearth.three_d.app.cutting.CuttingMixin` → :meth:`clip_sphere` / :meth:`clip_to` /
  :meth:`slice_path` (more ways to cut a layer).
- :class:`~digitalearth.three_d.app.measuring.MeasureMixin` → :meth:`measure` / :meth:`profile` (metres of
  ground, in code or with the pointer).
- :class:`~digitalearth.three_d.app.selection.SelectionMixin` → :meth:`enable_hover` / :meth:`features_in` (what is
  where in the window).
- :class:`~digitalearth.three_d.app.serve.ServeMixin` → :meth:`serve` (a live, streaming trame view — the
  alternative to the frozen page :meth:`export_html` writes) / :meth:`dashboard` (the same view with controls for
  the scene's layers, exaggeration and time beside it).
- :class:`~digitalearth.three_d.app.window.WindowMixin` → :meth:`window` (a desktop window that does not block).
- :class:`~digitalearth.three_d.temporal.animation.AnimationMixin` → :meth:`orbit` / :meth:`tour` /
  :meth:`record` / :meth:`jupyter`.
- :class:`~digitalearth.three_d.view.navigation.NavigationMixin` → :meth:`look_at` (the camera, over a place) /
  :meth:`navigation` (what the mouse does).
- :class:`~digitalearth.three_d.photoreal.PhotorealMixin` → :meth:`photoreal` (a path-traced photorealistic still
  via Mitsuba 3 + Intel OIDN — the second renderer beside PyVista, the ``#496`` spike's option B).

Every layer is built from pyramids-sourced numpy + geometry — **never** xarray/rasterio/pyvista-xarray (enforced
by ``tests/test_no_competitor_imports.py``); all CRS/reproject work stays in pyramids.
"""

from digitalearth.three_d.app.cutting import CuttingMixin
from digitalearth.three_d.app.interaction import InteractionMixin
from digitalearth.three_d.app.measuring import MeasureMixin
from digitalearth.three_d.app.selection import SelectionMixin
from digitalearth.three_d.app.serve import ServeMixin
from digitalearth.three_d.app.window import WindowMixin
from digitalearth.three_d.builders.flat import FlatMixin
from digitalearth.three_d.builders.flow import FlowMixin
from digitalearth.three_d.builders.globe import GlobeMixin
from digitalearth.three_d.builders.glyphs import GlyphMixin
from digitalearth.three_d.builders.mesh import MeshMixin
from digitalearth.three_d.builders.point_cloud import PointCloudMixin
from digitalearth.three_d.builders.sections import SectionMixin
from digitalearth.three_d.builders.splats import SplatMixin
from digitalearth.three_d.builders.terrain import TerrainMixin
from digitalearth.three_d.builders.trajectories import TrajectoryMixin
from digitalearth.three_d.builders.vector import VectorMixin
from digitalearth.three_d.builders.volume import VolumeMixin
from digitalearth.three_d.core.base import Scene3DBase, house_theme
from digitalearth.three_d.decoration.decoration import DecorationMixin
from digitalearth.three_d.decoration.look import LookMixin
from digitalearth.three_d.legends.legend import GuideMixin
from digitalearth.three_d.photoreal import PhotorealMixin
from digitalearth.three_d.temporal.animation import AnimationMixin
from digitalearth.three_d.view.navigation import NavigationMixin

__all__ = ["Scene3D", "house_theme"]


class Scene3D(
    TerrainMixin,
    PointCloudMixin,
    FlatMixin,
    MeshMixin,
    VolumeMixin,
    SectionMixin,
    VectorMixin,
    FlowMixin,
    TrajectoryMixin,
    GlyphMixin,
    SplatMixin,
    GlobeMixin,
    DecorationMixin,
    LookMixin,
    GuideMixin,
    CuttingMixin,
    InteractionMixin,
    MeasureMixin,
    SelectionMixin,
    ServeMixin,
    WindowMixin,
    AnimationMixin,
    NavigationMixin,
    PhotorealMixin,
    Scene3DBase,
):
    """A single-:class:`pyvista.Plotter` 3-D scene with geospatial plot verbs.

    Inherits the plotter/layer/render lifecycle from :class:`~digitalearth.three_d.core.base.Scene3DBase` and the
    plot methods from the capability mixins (:meth:`terrain`, :meth:`point_cloud`, :meth:`volume`,
    :meth:`isosurface`, :meth:`vectors`, :meth:`extruded_polygons`, :meth:`globe`, :meth:`set_title`,
    :meth:`text`, :meth:`axes`, :meth:`orientation_axes`, :meth:`colorbar`, :meth:`legend`, :meth:`orbit`,
    :meth:`record`). See those classes for the full surface.

    Examples:
        - Create a headless scene, render a DEM as 3-D relief, screenshot it:
            ```python
            >>> import numpy as np
            >>> from digitalearth.three_d import Scene3D
            >>> from digitalearth.base.sources import get_source
            >>> dem = np.add.outer(np.linspace(0, 1, 8), np.linspace(0, 1, 8))
            >>> scene = Scene3D(off_screen=True)
            >>> _ = scene.terrain(get_source(dem), z_exaggeration=3.0)
            >>> img = scene.screenshot()
            >>> img.shape[-1], bool(img.any())
            (3, True)
            >>> scene.close()

            ```
    """
