"""The 3-D tier's layer kinds, each described once.

A kind used to be spelled in the renderer's drawer table, in its list of drawn kinds, in the size-reduction tables and
in the tier's capabilities, and tests existed to keep the four in step. Here a kind is one :class:`LayerKind3D`, and
those four are read off this table.

Nothing here imports a renderer: a drawer is named, and loaded when a layer of its kind is first drawn.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from importlib import import_module
from types import MappingProxyType
from typing import Any

from digitalearth.base.registry import DrawerTable

__all__ = ["KINDS", "TABLE", "Ground", "LayerKind3D"]


class Ground(Enum):
    """What a kind of layer can be drawn on."""

    #: A flat map only.
    FLAT = "flat"
    #: The globe only; drawing one makes the scene a globe.
    GLOBE = "globe"
    #: Whichever of the two the scene is.
    EITHER = "either"
    #: Wherever the caller put it: a mesh built outside the tier.
    ANY = "any"


@dataclass(frozen=True)
class LayerKind3D:
    """One kind of layer: how it is drawn, on what, and what happens when it is too big.

    Attributes:
        name: The kind's registered name.
        drawer: The function that draws it, as `"module:function"`.
        ground: What it can be drawn on.
        reduction: The PyVista filter that shrinks it above the size budget, or `None`.
        unreduced: Why it is drawn whole instead, when there is no `reduction`.
        carries: Whether other layers can be draped on it.
        hangs: Whether it can be measured from a terrain although it is drawn on a flat map only, as a well is. What can
            be drawn on either ground can always be draped.
        paged: Whether a page the browser draws can show it.
    """

    name: str
    drawer: str
    ground: Ground
    reduction: str | None = None
    unreduced: str | None = None
    carries: bool = False
    hangs: bool = False
    paged: bool = True

    @property
    def drapes(self) -> bool:
        """Whether a layer of this kind takes its height from a terrain when it asks to."""
        return self.hangs or self.ground is Ground.EITHER

    def load(self) -> Any:
        """Import and return the drawer.

        Returns:
            A callable `draw(scene, data, layer) -> (mesh, actor) | None`.

        Examples:
            - The drawer is imported when it is asked for:
                ```python
                >>> from digitalearth.three_d.render.kinds import KINDS
                >>> KINDS["terrain"].load().__name__
                'draw_terrain'

                ```
        """
        module, function = self.drawer.split(":")
        return getattr(import_module(module), function)


_DECLARED: tuple[LayerKind3D, ...] = (
    LayerKind3D(
        "terrain",
        "digitalearth.three_d.builders.terrain:draw_terrain",
        Ground.FLAT,
        reduction="extract_subset",
        carries=True,
    ),
    LayerKind3D(
        "point_cloud",
        "digitalearth.three_d.builders.point_cloud:draw_point_cloud",
        Ground.FLAT,
        reduction="extract_points",
    ),
    LayerKind3D(
        "points",
        "digitalearth.three_d.builders.flat:draw_points",
        Ground.EITHER,
        reduction="extract_points",
    ),
    LayerKind3D(
        "polygons",
        "digitalearth.three_d.builders.flat:draw_polygons",
        Ground.EITHER,
        unreduced=(
            "flat filled footprints are combined into an UnstructuredGrid, which PyVista gives no "
            "decimate_pro at all, and simplifying them would weld separate footprints together; coarsen the "
            "geometry upstream in pyramids instead"
        ),
    ),
    LayerKind3D(
        "choropleth",
        "digitalearth.three_d.builders.flat:draw_polygons",
        Ground.EITHER,
        unreduced=(
            "a choropleth is the polygons fill coloured by a column, so it reduces — or does not — exactly as "
            "polygons does: welding footprints would merge separate areas into one"
        ),
    ),
    LayerKind3D(
        "mesh",
        "digitalearth.three_d.builders.mesh:draw_trimesh",
        Ground.FLAT,
        unreduced=(
            "a UGRID mesh is drawn as its own faces (pyramids' fan triangles), and decimate_pro would weld "
            "neighbouring faces together and lose the connectivity the mesh exists to show; a coarser mesh "
            "comes from the model upstream, not from simplifying the surface after the fact"
        ),
        carries=True,
    ),
    LayerKind3D(
        "volume",
        "digitalearth.three_d.builders.volume:draw_volume",
        Ground.FLAT,
        reduction="resample",
    ),
    LayerKind3D(
        "isosurface",
        "digitalearth.three_d.builders.volume:draw_isosurface",
        Ground.FLAT,
        reduction="decimate_pro",
    ),
    LayerKind3D(
        "cross_section",
        "digitalearth.three_d.builders.volume:draw_cross_section",
        Ground.FLAT,
        unreduced=(
            "a cross-section is a single thin slice through a volume (one curtain along the transect), not a "
            "sampled surface or a dense cube; its size is set by the transect's resolution at build time, so "
            "there is nothing to simplify after the fact"
        ),
    ),
    LayerKind3D(
        "contours",
        "digitalearth.three_d.builders.sections:draw_contours",
        Ground.EITHER,
        unreduced=(
            "contour lines are traced at the levels the caller chose; fewer lines come from fewer levels"
        ),
    ),
    LayerKind3D(
        "blocks",
        "digitalearth.three_d.builders.sections:draw_blocks",
        Ground.FLAT,
        unreduced=(
            "only the outside of the shown cells is drawn, and simplifying it would round off the blocks the "
            "layer exists to show; a coarser model comes from resampling the cube upstream"
        ),
    ),
    LayerKind3D(
        "slices",
        "digitalearth.three_d.builders.sections:draw_slices",
        Ground.FLAT,
        unreduced=(
            "a few thin sheets cut from a cube, whose number the caller chose, are not a dense surface to "
            "simplify"
        ),
    ),
    LayerKind3D(
        "curtain",
        "digitalearth.three_d.builders.sections:draw_curtain",
        Ground.FLAT,
        unreduced=(
            "a curtain has one column per column of its section, so a smaller one comes from a smaller "
            "section"
        ),
    ),
    LayerKind3D(
        "vectors",
        "digitalearth.three_d.builders.vector:draw_vectors",
        Ground.FLAT,
        unreduced=(
            "arrow glyphs are one small solid per sample rather than one sampled surface, so simplifying the "
            "block merges neighbouring arrows into shapes that are no longer arrows; the field is thinned by "
            "passing fewer samples"
        ),
    ),
    LayerKind3D(
        "trajectories",
        "digitalearth.three_d.builders.trajectories:draw_trajectories",
        Ground.FLAT,
        unreduced=(
            "a tube has as many rings as its path has vertices, and decimate_pro would flatten its round "
            "sides; fewer sides= makes a lighter one"
        ),
    ),
    LayerKind3D(
        "boreholes",
        "digitalearth.three_d.builders.trajectories:draw_boreholes",
        Ground.FLAT,
        unreduced=(
            "a well is one small solid per layer of rock, which simplifying would cave in; fewer sides= makes "
            "lighter ones"
        ),
        hangs=True,
    ),
    LayerKind3D(
        "trips",
        "digitalearth.three_d.builders.trajectories:draw_trips",
        Ground.EITHER,
        unreduced="a trail is a line through a fixed number of places, however long the trip behind it is",
    ),
    LayerKind3D(
        "columns",
        "digitalearth.three_d.builders.glyphs:draw_columns",
        Ground.EITHER,
        unreduced=(
            "columns are one small solid per feature, which simplifying would merge or cave in; fewer sides= "
            "makes lighter ones"
        ),
    ),
    LayerKind3D(
        "tensors",
        "digitalearth.three_d.builders.glyphs:draw_tensors",
        Ground.FLAT,
        unreduced=(
            "ellipsoids are one small solid per point, which simplifying would turn into other shapes; pass "
            "fewer points"
        ),
    ),
    LayerKind3D(
        "gaussian_splats",
        "digitalearth.three_d.builders.splats:draw_gaussian_splats",
        Ground.FLAT,
        unreduced=(
            "splats are fitted together, so leaving some out makes holes in what they show; a lighter scan comes from "
            "the program that made it"
        ),
        paged=False,
    ),
    LayerKind3D(
        "extrusion",
        "digitalearth.three_d.builders.vector:draw_extruded_polygons",
        Ground.FLAT,
        unreduced=(
            "prisms are combined into an UnstructuredGrid, which PyVista gives no decimate_pro at all, and "
            "simplifying their outer surface would merge separate footprints into one building"
        ),
    ),
    LayerKind3D(
        "buildings",
        "digitalearth.three_d.builders.vector:draw_buildings",
        Ground.FLAT,
        unreduced=(
            "LOD2 surfaces are triangulated per face and merged into one mesh, where decimate_pro would weld "
            "separate façades and roofs together and collapse the real roof shape; a coarser city model comes "
            "from a lower LOD upstream, not from simplifying the surfaces after the fact"
        ),
    ),
    LayerKind3D(
        "gltf",
        "digitalearth.three_d.builders.mesh:draw_gltf",
        Ground.FLAT,
        unreduced=(
            "a glTF/GLB model is imported whole with its own materials and textures; a coarser model comes "
            "from a lower-LOD or decimated export upstream, not from simplifying the imported actors after "
            "the fact (and decimate_pro would discard the materials the import exists to keep)"
        ),
    ),
    LayerKind3D(
        "lines",
        "digitalearth.three_d.builders.vector:draw_lines",
        Ground.EITHER,
        unreduced=(
            "a line is a path of segments, not a sampled surface, and decimate_pro refuses a mesh that is not "
            "all triangles; simplifying a block of polylines would weld separate features together, so lines "
            "are thinned by dropping vertices or whole features before they are drawn, which is #207's "
            "remaining ask"
        ),
    ),
    LayerKind3D(
        "streamlines",
        "digitalearth.three_d.builders.flow:draw_streamlines",
        Ground.FLAT,
        unreduced=(
            "a streamline is an integrated path already bounded by its seed count and integration time; fewer "
            "or shorter lines come from seeding fewer points (n_points) or a smaller max_length, not from "
            "simplifying the traced geometry after the fact"
        ),
    ),
    LayerKind3D(
        "vector_slices",
        "digitalearth.three_d.builders.flow:draw_vector_slices",
        Ground.FLAT,
        unreduced=(
            "the arrows are placed in even rows, however fine the field is; fewer come from a smaller density="
        ),
    ),
    LayerKind3D(
        "raster",
        "digitalearth.three_d.builders.globe:draw_globe",
        Ground.GLOBE,
        unreduced=(
            "geovista builds the sphere and owns its resolution; decimating a sphere's quads flattens the "
            "curvature the globe exists to show"
        ),
    ),
    LayerKind3D(
        "coastlines",
        "digitalearth.three_d.builders.globe:draw_coastlines",
        Ground.GLOBE,
        unreduced=(
            "a coastline is lines rather than a surface, and geovista already takes the resolution to load "
            "them at"
        ),
    ),
    LayerKind3D(
        "geodesic_line",
        "digitalearth.three_d.builders.globe:draw_geodesic_line",
        Ground.GLOBE,
        unreduced=(
            "a geodesic line is a densified great-circle path, not a sampled surface; its point count is set "
            "by its vertices and the npts sampling at build time, so there is nothing to simplify after the "
            "fact (and decimate_pro refuses a non-triangle mesh anyway)"
        ),
    ),
    LayerKind3D(
        "globe_points",
        "digitalearth.three_d.builders.globe:draw_globe_points",
        Ground.GLOBE,
        unreduced=(
            "globe markers are an explicit, caller-sized set of points (one per lon/lat), not a scanned "
            "cloud; there is no even-stride thinning to apply — pass fewer points instead"
        ),
    ),
    LayerKind3D(
        "globe_base",
        "digitalearth.three_d.builders.globe:draw_globe_base",
        Ground.GLOBE,
        unreduced=(
            "the base-imagery sphere is built at a fixed, chosen lon/lat density as a textured backdrop; its "
            "size is set at build time, not scanned, so there is nothing to simplify after the fact"
        ),
    ),
    LayerKind3D(
        "globe_mesh",
        "digitalearth.three_d.builders.globe:draw_globe_mesh",
        Ground.GLOBE,
        unreduced=(
            "a globe mesh is draped by geovista, which owns the sphere topology (node order, wrapping, "
            "poles); decimate_pro would break that tessellation, so it is drawn whole — thin the source grid "
            "upstream instead"
        ),
    ),
    LayerKind3D(
        "reference_lines",
        "digitalearth.three_d.decoration.decoration:draw_reference_lines",
        Ground.EITHER,
        unreduced=(
            "Natural-Earth coastlines and borders are lines, not a surface, and are already loaded at the "
            "resolution the caller chose (110m/50m/10m); pick a coarser resolution for fewer vertices"
        ),
    ),
    LayerKind3D(
        "reference_fill",
        "digitalearth.three_d.decoration.decoration:draw_reference_fill",
        Ground.EITHER,
        unreduced=(
            "Natural-Earth land/ocean/lake fills are already loaded at the resolution the caller chose "
            "(110m/50m/10m), and thinning a filled area polygon would distort its boundary; pick a coarser "
            "resolution for fewer vertices"
        ),
    ),
    LayerKind3D(
        "text",
        "digitalearth.three_d.decoration.decoration:draw_text",
        Ground.EITHER,
        unreduced=(
            "a label is one anchor point and one string, so there is never anything to reduce; a scene with "
            "too many labels to read is a composition the caller chose rather than data to thin"
        ),
    ),
    LayerKind3D(
        "basemap",
        "digitalearth.three_d.decoration.decoration:draw_basemap",
        Ground.FLAT,
        unreduced=(
            "a basemap is one four-corner plane carrying a stitched tile image, so its geometry is already "
            "two triangles; detail comes from the tile zoom level, which the caller chooses, not from mesh "
            "resolution there is anything to thin"
        ),
    ),
    LayerKind3D(
        "graticule",
        "digitalearth.three_d.decoration.decoration:draw_graticule",
        Ground.EITHER,
        unreduced=(
            "a graticule is a handful of reference lines generated from the box and the step, not sampled "
            "data; fewer lines come from a coarser step, not from thinning the geometry after the fact"
        ),
    ),
    LayerKind3D(
        "labels",
        "digitalearth.three_d.decoration.decoration:draw_labels",
        Ground.EITHER,
        unreduced=(
            "labels are one anchor point and one string each, so there is nothing to reduce; a scene with too "
            "many labels to read is a composition the caller chose rather than data to thin"
        ),
    ),
    LayerKind3D(
        "flow_texture",
        "digitalearth.three_d.builders.terrain:draw_flow_texture",
        Ground.FLAT,
        unreduced=(
            "a flow's grain is a picture on the grid it was given; a coarser one comes from a coarser grid, or a "
            "smaller detail="
        ),
        carries=True,
    ),
    LayerKind3D(
        "bivariate",
        "digitalearth.three_d.builders.terrain:draw_bivariate",
        Ground.FLAT,
        unreduced=(
            "a bivariate raster is one four-corner plane carrying a classified RGBA image, so its geometry is "
            "already two triangles; detail is the raster's own resolution, chosen upstream, not mesh density"
        ),
    ),
    LayerKind3D(
        "custom:pyvista",
        "digitalearth.three_d.render.renderer:draw_custom",
        Ground.ANY,
        unreduced=(
            "the caller built the object and chose what it is made of, so reducing it here would overrule "
            "that silently; reduce it before handing it over"
        ),
    ),
)

#: Every kind the tier draws, by name.
KINDS: Mapping[str, LayerKind3D] = MappingProxyType(
    {kind.name: kind for kind in _DECLARED}
)

#: The same kinds in the form the tiers share: the names that are drawn and declared, and the refusal of any other.
TABLE: DrawerTable = DrawerTable.by_kind(
    "3-D", {kind.name: kind.drawer for kind in _DECLARED}
)
