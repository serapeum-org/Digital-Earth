"""VolumeMixin — ray-cast a 3-D scalar cube (NetCDF / datacube) and extract isosurfaces.

Turns a 3-D numpy field into a PyVista ``ImageData`` for either **volume rendering** (``add_volume``, a depth-cued
ray-cast of the whole field) or **isosurfaces** (``contour``, shells of constant value). The cube comes from
pyramids — a ``DatasetCollection`` (its ``.values`` stack) or a 3-D array read via the pyramids ``NetCDF`` reader —
**never** xarray (the HARD RULE / ``test_no_competitor_imports`` guard); a ``DatasetCollection`` is duck-typed via
``hasattr(data, "values")`` so nothing GIS is imported.

Where the cube lands on the map, and which way round its rows go, is worked out by
:class:`~digitalearth.three_d.builders.cubes.FieldCube`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import replace as with_fields
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.compare import compared
from digitalearth.base.opacity import OpacityCurve
from digitalearth.base.spec import Encoding
from digitalearth.three_d.builders.bigdata import (
    DEFAULT_CELL_BUDGET,
    reduce_cube,
    reduce_surface,
    reduce_volume,
)
from digitalearth.three_d.builders.cubes import (
    FIELD,
    FieldCube,
    in_scene_crs,
    written_levels,
)

#: The blending modes :meth:`pyvista.Plotter.add_volume` accepts — how samples along a ray are combined.
#: ``"composite"`` is front-to-back alpha compositing (the default); ``"maximum"``/``"minimum"`` are
#: maximum/minimum-intensity projection; ``"average"`` and ``"additive"`` sum. Validated here so an unknown
#: mode is a clear error naming the choices rather than a VTK failure deep in the renderer.
VOLUME_BLENDING: frozenset[str] = frozenset(
    {"composite", "maximum", "minimum", "average", "additive"}
)


#: How far apart two cubes may be and still cover the same cells, as a share of a cell.
_SAME_PLACE = 0.01


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


from digitalearth.base.spec import LayerSpec  # noqa: E402
from digitalearth.three_d.core.layer import drawing_props  # noqa: E402


class VolumeMixin(_MixinBase):
    """Adds :meth:`volume` and :meth:`isosurface` — render a 3-D scalar field — to a :class:`Scene3D`.

    A capability mixin of :class:`~digitalearth.three_d.scene3d.Scene3D`: it is only ever composed into that scene
    class, never instantiated or subclassed on its own. Its methods reach the wrapped ``pyvista.Plotter``, the layer
    registry and the render/export lifecycle — and the sibling mixins' methods — through ``self``, and only the
    composition supplies those.

    The ``if TYPE_CHECKING`` base declared above the class is what records that contract for a type checker: it
    resolves each ``self.<attr>`` against :class:`~digitalearth.three_d.core.base.Scene3DBase`, the state ``Scene3D``
    inherits. At runtime that base is plain ``object``, so composing this mixin leaves the ``Scene3D`` MRO exactly
    what it was before the annotation.

    See Also:
        digitalearth.three_d.scene3d.Scene3D: the composition that supplies the state these methods use.
        digitalearth.three_d.core.base.Scene3DBase: the typing-only base declared above the class.
    """

    def volume(
        self,
        data: Any,
        *,
        name: Any = None,
        cmap: str = "viridis",
        opacity: Any = "sigmoid",
        blending: str = "composite",
        clim: tuple[float, float] | None = None,
        shade: bool = False,
        origin: tuple[float, float, float] | None = None,
        spacing: tuple[float, float, float] | None = None,
        levels: Any = None,
        big_data_threshold: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Ray-cast a 3-D scalar field as a volume and register it as a layer.

        Args:
            data: A 3-D numpy cube, or a pyramids ``DatasetCollection`` whose ``.values`` is a 3-D stack.
            cmap: Colormap for the field.
            opacity: Opacity transfer function — a named ramp (``"sigmoid"``, ``"linear"``, ``"geom"`` …), a
                scalar, an array, or an :class:`~digitalearth.base.opacity.OpacityCurve` saying how solid each
                value is. Controls how much of the field is see-through. A ray-cast volume with the
                wrong ramp shows a fog bank or nothing, so this is the control that most decides whether the
                render reads at all.
            blending: How samples along each ray are combined — one of :data:`VOLUME_BLENDING`:
                ``"composite"`` (front-to-back alpha, the default), ``"maximum"``/``"minimum"`` (intensity
                projection), ``"average"`` or ``"additive"``.
            clim: Fixed ``(low, high)`` colour range for the field. ``None`` lets the lookup table span the
                data's own range; pinning it is what keeps the colours steady across the frames of an
                :meth:`~digitalearth.three_d.temporal.animation.AnimationMixin.record` so a time stack does not flicker.
            shade: Whether the volume is lit (gradient shading). Off by default — shading a smooth field can
                read as noise — but on it gives solid-looking structure a surface-like relief.
            origin: World `(x, y, z)` of the cube's south-west-bottom corner. `None` derives it from the data's
                pyramids `geotransform`, or from a collection's first raster, so the cube shares a scene with a
                terrain. A bare array is placed at the world origin. Any part may be `None` on its own.
            spacing: World cell size `(dx, dy, dz)`, derived the same way. A geotransform says nothing about
                levels, so a level is as thick as a cell is wide unless you give it:
                `spacing=(None, None, 50.0)`.
            levels: Where the levels are, in metres, when they are not evenly spaced: the height of each one's middle,
                or of the boundaries between them, of which there is one more. Give one number per level, or a height
                for every cell of each when the levels follow the ground. Depths are negative.
            big_data_threshold: Voxels above which the cube is resampled to fewer per axis before it is
                ray-cast (#207). ``None`` (the default) uses the scene's
                :attr:`~digitalearth.three_d.core.base.Scene3DBase.big_data_threshold`; a cube at or under the budget
                is drawn at full resolution. Resampling is output-driven, so it costs the same fraction of a
                second whatever it is given — see :mod:`digitalearth.three_d.builders.bigdata`.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_volume`.

        Returns:
            The registered volume actor.

        Raises:
            ValueError: if ``blending`` is not one of :data:`VOLUME_BLENDING`, or if ``big_data_threshold``
                is negative or not a whole number of cells.

        Examples:
            - Volume-render a synthetic 3-D Gaussian blob:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> ax = np.linspace(-2, 2, 12)
                >>> xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
                >>> cube = np.exp(-(xx**2 + yy**2 + zz**2))
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.volume(cube, blending="maximum", clim=(0.0, 1.0))
                >>> len(scene.layers)
                1
                >>> scene.close()

                ```
        """
        if blending not in VOLUME_BLENDING:
            raise ValueError(
                f"volume() got blending={blending!r}; choose one of {sorted(VOLUME_BLENDING)}"
            )
        return self._add_described_layer(
            kind="volume",
            data=data,
            name=name,
            # The cube's colour is driven by the array :data:`FIELD` the grid carries it under, so a key
            # over this layer explains that field and is titled after it (order 24). No scale: VTK maps
            # the array's own range through its lookup table, which is what `scale=None` means.
            encodings={"color": Encoding.by_field("color", FIELD)},
            cmap=cmap,
            opacity=_written_opacity(opacity),
            blending=blending,
            clim=clim,
            shade=shade,
            origin=origin,
            spacing=spacing,
            levels=written_levels(levels),
            big_data_threshold=self._resolve_big_data_threshold(
                big_data_threshold, caller="Scene3D.volume()"
            ),
            **kwargs,
        )

    def compare_volumes(
        self,
        first: Any,
        second: Any,
        *,
        mode: str = "checkerboard",
        share: float = 0.5,
        tiles: int = 4,
        origin: tuple[float, float, float] | None = None,
        spacing: tuple[float, float, float] | None = None,
        levels: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Draw two volumes as one, to see where they differ: two model runs, or a model and what was measured.

        Args:
            first: The first cube, as :meth:`volume` takes it.
            second: The second, with the same cells.
            mode: `"checkerboard"` shows them in turns, block by block, so an edge that does not run on is a difference;
                `"blend"` mixes them; `"difference"` draws the second less the first, in colours centred on 0.
            share: How much of a blend is the second, from 0 to 1.
            tiles: How many blocks a checkerboard has along each axis.
            origin: World `(x, y, z)` of the cubes' corner, as :meth:`volume`.
            spacing: World cell size `(dx, dy, dz)`, as :meth:`volume`.
            levels: Where the levels are, in metres, when they are not evenly spaced, as :meth:`volume`.
            **kwargs: Anything else :meth:`volume` takes, such as `name`, `cmap` and `opacity`.

        Returns:
            The registered volume actor.

        Raises:
            ValueError: for cubes that do not cover the same cells, another mode, a `share` outside 0 to 1, or fewer
                than 1 tile.

        Examples:
            - What changed between two runs:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> before, after = np.zeros((4, 4, 4)), np.full((4, 4, 4), 3.0)
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.compare_volumes(before, after, mode="difference", name="change")
                >>> [float(v) for v in scene.actor_of("change").mapper.lookup_table.scalar_range]
                [-3.0, 3.0]
                >>> scene.close()

                ```
        """
        cubes = [
            FieldCube.of(
                in_scene_crs(self, data, "compare_volumes", levels),
                origin=origin,
                spacing=spacing,
                levels=levels,
            )
            for data in (first, second)
        ]
        values = compared(
            cubes[0].values, cubes[1].values, mode, share=share, tiles=int(tiles)
        )
        cell = np.array(cubes[0].spacing)
        apart = np.subtract(cubes[0].origin, cubes[1].origin) / cell
        # How far the last cells have drifted from each other, for cells that are not quite the same size.
        drift = (np.array(cubes[1].spacing) / cell - 1) * values.shape[::-1]
        if np.abs([apart, drift]).max() > _SAME_PLACE:
            raise ValueError(
                "compare_volumes() needs two cubes in the same place with the same cells; align one to the other in "
                f"pyramids first. They have origins {cubes[0].origin} and {cubes[1].origin}, and cells of "
                f"{cubes[0].spacing} and {cubes[1].spacing}"
            )
        if mode == "difference":
            most = float(np.nanmax(np.abs(values), initial=0.0)) or 1.0
            kwargs = {"cmap": "RdBu_r", "clim": (-most, most), **kwargs}
        return self.volume(with_fields(cubes[0], values=values), **kwargs)

    def restyle_volume(
        self, layer_id: str, *, opacity: Any = None, cmap: Any = None
    ) -> Self:
        """Change how solid each value of a volume is, or its colours, without casting it again from the start.

        Args:
            layer_id: The volume.
            opacity: The new :class:`~digitalearth.base.opacity.OpacityCurve`, or its points. `None` keeps the old one.
            cmap: The new colormap. `None` keeps the old one.

        Returns:
            This scene.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer is not a volume, or the curve is not one.

        Examples:
            - Show only the core of a cloud:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.volume(np.random.default_rng(0).random((5, 5, 5)), name="cloud")
                >>> _ = scene.restyle_volume("cloud", opacity=[(0.7, 0.0), (1.0, 0.9)])
                >>> scene.get_layer("cloud").symbology.props["opacity"]
                {'curve': ((0.7, 0.0), (1.0, 0.9))}
                >>> scene.close()

                ```
        """
        layer = self.get_layer(layer_id)
        if layer.kind != "volume":
            raise ValueError(
                f"restyle_volume() changes a volume, and layer {layer_id!r} is a {layer.kind!r}"
            )
        props = dict(layer.symbology.props)
        if opacity is not None:
            if not isinstance(opacity, OpacityCurve):
                opacity = OpacityCurve(tuple(opacity))
            props["opacity"] = _written_opacity(opacity)
        if cmap is not None:
            props["cmap"] = cmap
        styled = with_fields(layer, symbology=with_fields(layer.symbology, props=props))
        # Written down without the redraw a changed layer gets: the lookup table is all that differs.
        self._figure = self._figure_with(layers=self._figure.layers.replace(styled))
        actor = self.actor_of(layer_id)
        if cmap is not None:
            actor.mapper.lookup_table.cmap = cmap
        _apply_opacity(actor, props["opacity"])
        self.plotter.render()
        return self

    def isosurface(
        self,
        data: Any,
        *,
        name: Any = None,
        isosurfaces: Sequence[float] | None = None,
        cmap: str = "viridis",
        origin: tuple[float, float, float] | None = None,
        spacing: tuple[float, float, float] | None = None,
        levels: Any = None,
        big_data_threshold: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Extract and render isosurfaces (shells of constant value) from a 3-D field as a layer.

        Args:
            data: A 3-D numpy cube, or a pyramids ``DatasetCollection`` whose ``.values`` is a 3-D stack.
            isosurfaces: Iso-values to extract; ``None`` lets PyVista pick 10 levels across the data range.
            cmap: Colormap for the extracted surfaces.
            origin: World `(x, y, z)` of the cube's south-west-bottom corner, as :meth:`volume`.
            spacing: World cell size `(dx, dy, dz)`, as :meth:`volume`.
            levels: Where the levels are, in metres, when they are not evenly spaced, as :meth:`volume`.
            big_data_threshold: Cells above which the extracted shells are simplified with ``decimate_pro``
                before they are drawn (#207). ``None`` (the default) uses the scene's
                :attr:`~digitalearth.three_d.core.base.Scene3DBase.big_data_threshold`. The budget applies to the
                **shells**, which is what reaches the plotter; the contour is still extracted from the full
                cube, so this bounds what is carried rather than what the extraction costs.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered :class:`pyvista.Actor` for the isosurface mesh.

        Raises:
            ValueError: if ``big_data_threshold`` is negative or not a whole number of cells.

        Examples:
            - Two iso-shells of a Gaussian blob:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> ax = np.linspace(-2, 2, 16)
                >>> xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
                >>> cube = np.exp(-(xx**2 + yy**2 + zz**2))
                >>> scene = Scene3D(off_screen=True)
                >>> actor = scene.isosurface(cube, isosurfaces=[0.3, 0.6])
                >>> scene.layers[0][0].n_points > 0
                True
                >>> scene.close()

                ```
        """
        return self._add_described_layer(
            kind="isosurface",
            data=data,
            name=name,
            # The cube's colour is driven by the array :data:`FIELD` the grid carries it under, so a key
            # over this layer explains that field and is titled after it (order 24). No scale: VTK maps
            # the array's own range through its lookup table, which is what `scale=None` means.
            encodings={"color": Encoding.by_field("color", FIELD)},
            isosurfaces=isosurfaces,
            cmap=cmap,
            origin=origin,
            spacing=spacing,
            levels=written_levels(levels),
            big_data_threshold=self._resolve_big_data_threshold(
                big_data_threshold, caller="Scene3D.isosurface()"
            ),
            **kwargs,
        )

    def cross_section(
        self,
        data: Any,
        line: Any,
        *,
        name: Any = None,
        cmap: str = "viridis",
        line_crs: Any = None,
        resolution: int = 100,
        origin: tuple[float, float, float] | None = None,
        spacing: tuple[float, float, float] | None = None,
        levels: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Slice a 3-D field along a transect and draw the vertical cross-section as a layer (PV7).

        The volume stays unseen; what is drawn is the "curtain" where a vertical surface along ``line`` cuts
        through the field (PyVista's :meth:`pyvista.DataSet.slice_along_line`). The slice carries the field, so
        it reads as a coloured section — a bathymetry/geology transect, or an atmospheric profile.

        Args:
            data: The 3-D field to slice — a numpy cube or a pyramids ``DatasetCollection`` (as
                :meth:`volume`/:meth:`isosurface` take).
            line: The transect, either an ``(N, 2)``/``(N, 3)`` sequence of coordinates (in the field's own
                world placement, or in ``line_crs``) or a pyramids ``FeatureCollection`` whose first line
                geometry gives the path; the collection's CRS is used unless ``line_crs`` overrides it.
            name: The layer's name; ``None`` numbers it by kind.
            cmap: Colormap the section is coloured by.
            line_crs: The CRS ``line`` is in, reprojected into the scene's display CRS when they differ (through
                pyramids). ``None`` takes a ``FeatureCollection``'s own CRS, or treats raw coordinates as already
                in the field's placement.
            resolution: How many points the transect is sampled into before slicing.
            origin: World `(x, y, z)` of the cube's corner, as :meth:`volume`.
            spacing: World cell size `(dx, dy, dz)`, as :meth:`volume`.
            levels: Where the levels are, in metres, when they are not evenly spaced, as :meth:`volume`.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered cross-section actor, or ``None`` when the transect falls clear of the volume (so
            the slice is empty) and the scene is not ``strict``.

        Raises:
            ValueError: when the transect — whether coordinates or a ``FeatureCollection`` geometry — has
                fewer than two points of ``(x, y)``.

        Examples:
            - Slice a Gaussian blob along a straight transect:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> ax = np.linspace(-2, 2, 12)
                >>> xx, yy, zz = np.meshgrid(ax, ax, ax, indexing="ij")
                >>> cube = np.exp(-(xx**2 + yy**2 + zz**2))
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.cross_section(cube, [[0, 5], [11, 5]], name="xs")
                >>> scene.get_layer("xs").kind
                'cross_section'
                >>> scene.close()

                ```
        """
        coords, resolved_line_crs = _transect_coords(line, line_crs)
        return self._add_described_layer(
            kind="cross_section",
            data=data,
            name=name,
            encodings={"color": Encoding.by_field("color", FIELD)},
            cmap=cmap,
            line=coords,
            line_crs=resolved_line_crs,
            resolution=resolution,
            origin=origin,
            spacing=spacing,
            levels=written_levels(levels),
            **kwargs,
        )


def _transect_coords(
    line: Any, line_crs: Any, caller: str = "cross_section"
) -> tuple[np.ndarray, Any]:
    """Resolve a transect's coordinates and CRS from coordinates or a ``FeatureCollection`` (PV7).

    Args:
        line: An ``(N, 2)``/``(N, 3)`` coordinate sequence, or a pyramids ``FeatureCollection`` whose first line
            geometry gives the path.
        line_crs: The caller's CRS override, or ``None``.
        caller: The verb the line was given to, named in the refusal.

    Returns:
        A ``(coords, crs)`` pair: an ``(N, >=2)`` float array and the CRS to reproject it from (``line_crs``,
        else a collection's own CRS, else ``None``).

    Raises:
        ValueError: when the resolved coordinates (from either input shape) are not at least two points of
            ``(x, y)``.
    """
    if hasattr(line, "geometry") and hasattr(line, "crs"):
        # A pyramids FeatureCollection: take its first geometry's coordinates and (unless overridden) its CRS.
        coords = np.asarray(line.geometry.iloc[0].coords, dtype="float64")
        held = line_crs if line_crs is not None else getattr(line, "crs", None)
        crs = None if held is None else str(held)
    else:
        coords = np.asarray(line, dtype="float64")
        crs = line_crs
    # Validate after extracting coordinates, so both input shapes — raw coordinates and a FeatureCollection
    # geometry — are held to the same rule (a one-point Point / degenerate line is refused either way).
    if coords.ndim != 2 or coords.shape[1] < 2 or len(coords) < 2:
        raise ValueError(
            f"{caller} line must be at least two points of (x, y); got shape {coords.shape}"
        )
    return coords, crs


def _written_opacity(opacity: Any) -> Any:
    """Return an opacity as a layer stores it: a curve as its points, and anything else as it is.

    Args:
        opacity: What the caller gave.
    """
    if isinstance(opacity, OpacityCurve):
        return {"curve": [list(point) for point in opacity.points]}
    return opacity


def _apply_opacity(actor: Any, opacity: Any) -> None:
    """Set how solid a drawn volume's values are.

    Args:
        actor: The volume's actor.
        opacity: The opacity, as :func:`_written_opacity` returns it.
    """
    table = actor.mapper.lookup_table
    if isinstance(opacity, Mapping):
        curve = OpacityCurve(tuple(map(tuple, opacity["curve"])))
        low, high = (float(v) for v in table.scalar_range)
        solid = curve.at(np.linspace(low, high, table.n_values))
        table.values[:, -1] = np.round(solid * 255).astype("uint8")
    else:
        table.apply_opacity(opacity)
    actor.prop.apply_lookup_table(table)


def draw_volume(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Ray-cast the cube a `volume` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: a 3-D cube, or a pyramids collection holding one.
        layer: The layer's description, whose props carry the colormap and the opacity ramp.

    Returns:
        The `(grid, actor)` pair.
    """
    props = drawing_props(layer.symbology.props)
    budget = int(props.pop("big_data_threshold", DEFAULT_CELL_BUDGET))
    props.pop("origin", None)
    props.pop("spacing", None)
    props.pop("levels", None)
    # SSAA (the house theme's anti-aliasing) supersamples the frame, which washes a ray-cast volume out to
    # near-invisibility; disable AA so the volume renders at full intensity (geometry layers keep their AA
    # on other scenes — this only affects a plotter that's actually showing a volume).
    scene.plotter.disable_anti_aliasing()
    cube = FieldCube.for_layer(scene, data, layer)
    if cube.levels is None:
        grid = reduce_volume(
            cube.cells(), budget, kind="volume", scalars=FIELD, preference="cell"
        )
    else:
        grid = reduce_cube(cube, budget).cells()
    curve = props.get("opacity")
    if isinstance(curve, Mapping):
        props["opacity"] = "linear"
    actor = scene.plotter.add_volume(grid, **props)
    if isinstance(curve, Mapping):
        _apply_opacity(actor, curve)
    return grid, actor


def draw_isosurface(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Extract and draw the surfaces an `isosurface` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: a 3-D cube, or a pyramids collection holding one.
        layer: The layer's description, whose props carry the iso-values and the colormap.

    Returns:
        The `(mesh, actor)` pair.
    """
    props = drawing_props(layer.symbology.props)
    isosurfaces = props.pop("isosurfaces", None)
    budget = int(props.pop("big_data_threshold", DEFAULT_CELL_BUDGET))
    props.pop("origin", None)
    props.pop("spacing", None)
    props.pop("levels", None)
    grid = FieldCube.for_layer(scene, data, layer).nodes()
    contour_kwargs = {} if isosurfaces is None else {"isosurfaces": list(isosurfaces)}
    mesh = reduce_surface(
        grid.contour(scalars=FIELD, **contour_kwargs), budget, kind="isosurface"
    )
    return mesh, scene.plotter.add_mesh(mesh, scalars=FIELD, **props)


def reprojected_path(scene: Any, coords: np.ndarray, crs: Any) -> np.ndarray:
    """Return a path's `(N, 2)` corners in the scene's CRS, reprojected through pyramids when they are in another.

    Args:
        scene: The scene being drawn into.
        coords: The path's `(N, >=2)` coordinates.
        crs: What they are in, or `None` to take them as already in the scene's CRS.

    Returns:
        The `(N, 2)` corners.
    """
    from digitalearth.base.spec.bounds import same_crs

    xy = coords[:, :2]
    if (
        crs is not None
        and scene.display_crs is not None
        and not same_crs(crs, scene.display_crs)
    ):
        from pyramids.base.crs import reproject_coordinates

        xs, ys = reproject_coordinates(
            list(xy[:, 0]), list(xy[:, 1]), from_crs=crs, to_crs=scene.display_crs
        )
        xy = np.column_stack(
            [np.asarray(xs, dtype="float64"), np.asarray(ys, dtype="float64")]
        )
    return xy


def _transect_polyline(
    scene: Any, grid: Any, coords: np.ndarray, line_crs: Any, resolution: int
) -> Any:
    """Build the sampled transect polyline the cross-section is cut along (PV7).

    The polyline is laid at the volume's mid-height so :meth:`pyvista.DataSet.slice_along_line` cuts a vertical
    curtain through the full field along it. Its ``x`` / ``y`` are reprojected into the scene's display CRS when
    the transect declares another — through pyramids, the only reprojection path (no competitor GIS).

    Args:
        scene: The scene being drawn into, whose ``display_crs`` the transect is placed in.
        grid: The ``pyvista.ImageData`` being sliced — its z-bounds set the polyline's height.
        coords: The transect's ``(N, >=2)`` coordinates, ``x`` / ``y`` in the leading two columns.
        line_crs: The CRS ``coords`` are in, or ``None`` to take them as already in the display CRS.
        resolution: How many points the transect is sampled into.

    Returns:
        A ``pyvista.PolyData`` line (a spline through the transect) at the volume's mid-height.
    """
    import pyvista as pv

    xy = reprojected_path(scene, coords, line_crs)
    z_mid = 0.5 * (grid.bounds[4] + grid.bounds[5])
    points = np.column_stack([xy[:, 0], xy[:, 1], np.full(len(xy), z_mid)])
    return pv.Spline(points, resolution)


def draw_cross_section(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Slice the volume a `cross_section` layer describes along its transect and draw the section (PV7).

    The 3-D drawer counterpart of :meth:`VolumeMixin.cross_section`. It builds the same point-data grid the
    isosurface path does, samples the transect into a polyline (reprojected into the display CRS), and cuts the
    grid along it with :meth:`pyvista.DataSet.slice_along_line` — a vertical curtain carrying the field, drawn
    coloured by it.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: a 3-D cube, or a pyramids collection holding one.
        layer: The layer's description, whose props carry the transect, its CRS, the sampling and the colormap.

    Returns:
        The `(section, actor)` pair, or `None` when the transect slices nothing and the scene is not `strict`.
    """
    props = drawing_props(layer.symbology.props)
    coords = np.asarray(props.pop("line"), dtype="float64")
    line_crs = props.pop("line_crs", None)
    resolution = int(props.pop("resolution", 100))
    props.pop("origin", None)
    props.pop("spacing", None)
    props.pop("levels", None)
    cmap = props.pop("cmap", "viridis")
    grid = FieldCube.for_layer(scene, data, layer).nodes()
    polyline = _transect_polyline(scene, grid, coords, line_crs, resolution)
    section = grid.slice_along_line(polyline)
    if section.n_points == 0:
        # A transect that falls clear of the volume slices nothing, and PyVista refuses to plot an empty mesh;
        # skip it (a warning, or a raise under `strict`) rather than crash the whole scene — the same policy a
        # terrain with no finite cell follows.
        scene._skip_empty(
            "cross_section",
            "the transect does not cross the volume, so there is nothing to slice",
        )
        return None
    return section, scene.plotter.add_mesh(section, scalars=FIELD, cmap=cmap, **props)
