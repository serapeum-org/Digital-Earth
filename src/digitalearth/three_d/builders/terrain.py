"""TerrainMixin — render a raster/DEM as 3-D relief on a :class:`Scene3D`.

Turns a pyramids raster into a PyVista ``StructuredGrid`` whose z is the elevation, so a DEM becomes a true 3-D
surface. Built from the uniform :class:`~digitalearth.base.sources.Source` (numpy z + 1-D x/y coordinate vectors
+ CRS) — **no xarray/rasterio**; CRS/reproject stays in pyramids. Vertical *exaggeration* is deliberately not
baked into those points: it is a scene-wide view scale
(:attr:`~digitalearth.three_d.core.base.Scene3DBase.vertical_exaggeration`), so layers cannot disagree about it and
it can be changed without rebuilding a mesh. The only vertical factor the geometry carries is the CRS unit
conversion (:func:`vertical_unit_scale`).

Using a ``StructuredGrid`` from pyramids' real x/y cell-centre coordinates (rather than an axis-aligned
``ImageData``) keeps the surface correctly oriented for north→south-descending rasters and naturally supports
non-uniform spacing. The one subtlety VTK imposes: scalars/elevation attach in **Fortran order**
(``ravel(order="F")``) to line up with the structured point ordering — C-order silently mirrors the terrain.
"""

import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Self

import numpy as np

from digitalearth.base.crs import declared_crs
from digitalearth.base.display import needs_reproject
from digitalearth.base.sources import Source, get_source
from digitalearth.base.spec import DEFAULT_BAND, Encoding, LayerSpec, Selection
from digitalearth.three_d.builders.bigdata import DEFAULT_CELL_BUDGET, reduce_surface
from digitalearth.three_d.core.actors import without_gaps
from digitalearth.three_d.core.layer import drawing_props
from digitalearth.three_d.core.placement import vertical_unit_scale

#: Attribute name the elevation scalar is stored under on the generated mesh.
ELEVATION = "elevation"


def _terrain_mesh(
    z: np.ndarray, x: np.ndarray, y: np.ndarray, vertical_scale: float
) -> "pv.StructuredGrid":
    """Build a ``StructuredGrid`` surface from a 2-D elevation array and 1-D coordinate vectors.

    Args:
        z: 2-D elevation array of shape ``(ny, nx)`` (may contain ``NaN`` for masked nodata).
        x: 1-D x/longitude cell-centre coordinates, length ``nx``.
        y: 1-D y/latitude cell-centre coordinates, length ``ny`` (descending for north→south rasters is fine).
        vertical_scale: Unit conversion applied to the elevation before it becomes geometry — see
            :func:`vertical_unit_scale`. Vertical *exaggeration* is not applied here: it is a view scale
            (:attr:`~digitalearth.three_d.core.base.Scene3DBase.vertical_exaggeration`), so the points keep the
            elevation the data actually carries.

    Returns:
        pyvista.StructuredGrid: a surface mesh carrying the elevation under the :data:`ELEVATION` scalar.
    """
    z = np.asarray(z, dtype="float64")
    xx, yy = np.meshgrid(np.asarray(x, dtype="float64"), np.asarray(y, dtype="float64"))
    nodata = ~np.isfinite(z)
    # A nodata node still needs a finite coordinate or VTK cannot build the structured grid at all; it is
    # given the surface floor so the geometry is well-formed, then **blanked** below so it is never drawn.
    # The floor is only read when at least one cell is finite — `draw_terrain` skips an all-nodata raster
    # before it reaches here — but the guard is kept so the helper is safe to call directly.
    floor = float(np.nanmin(z)) if np.isfinite(z).any() else 0.0
    zz = np.where(nodata, floor, z) * vertical_scale
    import pyvista as pv

    grid = pv.StructuredGrid(xx, yy, zz)
    # VTK structured points are Fortran-ordered: ravel(order="F") keeps the terrain right-side up (see module docs).
    grid.point_data[ELEVATION] = z.ravel(order="F")
    if nodata.any():
        # #200: nodata is a **gap**, not fabricated ground at the floor. Blanking the nodata nodes hides every
        # cell that touches one — the VTK equivalent of geovista's `extract_points(adjacent_cells=False)` — so
        # the surface has a hole there rather than a flat sheet at `floor`, while the mesh stays a
        # `StructuredGrid` (the shape `bigdata.reduce_surface` counts without triangulating). The mask is
        # ravelled in the same Fortran order as the points and the elevation scalar, so it lines up with both.
        grid.hide_points(nodata.ravel(order="F"))
    return grid


def _in_bands(surface: "pv.PolyData", scalar_name: str, bands: int) -> "pv.PolyData":
    """Cut a surface into bands of equal height.

    Args:
        surface: The surface, without missing values: VTK's filter ends the Python process on a NaN.
        scalar_name: The point array to cut by.
        bands: How many bands.

    Returns:
        The surface with the lower edge of each cell's band in the cell array `Scalars`. A flat surface is one band.
    """
    # In the precision of the bands. Of values that are the same in it, the filter draws nothing, or only a part.
    values = np.asarray(surface[scalar_name], dtype="float32")
    if values.min() == values.max():
        surface.cell_data["Scalars"] = np.full(surface.n_cells, values[0])
        return surface
    # `contour_banded` counts contour *lines*, which bound one fewer band than there are lines, so `bands` filled
    # bands need `bands + 1` contours. This also keeps `bands=1` valid: it asks for two contours and one band, where
    # `n_contours=1` would yield zero bands and crash PyVista with a cryptic reduction error.
    banded, _edges = surface.contour_banded(bands + 1, scalars=scalar_name)
    return banded


def _as_texture(image: Any) -> "pv.Texture":
    """Turn an image into a :class:`pyvista.Texture` to drape on the relief (#202).

    Args:
        image: The imagery to drape — a path to an image file (read through PyVista/VTK, image I/O rather than
            GIS), a numpy ``(H, W, 3)``/``(H, W, 4)`` RGB(A) array, or a band-first ``(3|4, H, W)`` array as
            pyramids hands a multi-band raster's ``values`` (transposed to band-last here). A non-``uint8``
            array is scaled into ``0-255`` by its own range.

    Returns:
        pyvista.Texture: the texture to pass to ``add_mesh(texture=...)``.

    Raises:
        ValueError: if an array is not 3-D with 3 or 4 colour channels.
    """
    import pyvista as pv

    if isinstance(image, (str, os.PathLike)):
        return pv.read_texture(str(image))
    arr = np.asarray(image.values if hasattr(image, "values") else image)
    # Band-first (bands, rows, cols), as a pyramids raster's `.values` is → band-last for an RGB image.
    if arr.ndim == 3 and arr.shape[0] in (3, 4) and arr.shape[2] not in (3, 4):
        arr = np.transpose(arr, (1, 2, 0))
    if arr.ndim != 3 or arr.shape[2] not in (3, 4):
        raise ValueError(
            f"terrain(texture=) expects an (H, W, 3|4) RGB(A) image, got shape {arr.shape}"
        )
    if arr.dtype != np.uint8:
        values = arr.astype("float64")
        low, high = float(np.nanmin(values)), float(np.nanmax(values))
        scaled = (values - low) / (high - low) if high > low else np.zeros_like(values)
        arr = (scaled * 255.0).astype("uint8")
    return pv.Texture(arr)


def _drape_uv(mesh: "pv.StructuredGrid") -> None:
    """Attach planar ``(u, v)`` texture coordinates to ``mesh`` from its own x/y extent (#202).

    Each node's ``u``/``v`` is its x/y position normalised into ``[0, 1]`` across the surface's bounding box,
    so an image drapes orthographically over the relief — the planar case; the spherical/antimeridian case is
    left to a later pass (`three_d-missing-functionality.md` item 7).

    Args:
        mesh: The terrain surface to texture, modified in place.
    """
    points = mesh.points

    def _normalise(axis: np.ndarray) -> np.ndarray:
        low, high = float(axis.min()), float(axis.max())
        return (axis - low) / (high - low) if high > low else np.zeros_like(axis)

    mesh.active_texture_coordinates = np.column_stack(
        [_normalise(points[:, 0]), _normalise(points[:, 1])]
    )


def _color_encoding(scalars: Any, kwargs: dict[str, Any]) -> dict[str, Encoding] | None:
    """Return the colour encoding a terrain publishes, or `None` for a genuinely flat surface.

    Args:
        scalars: The `scalars` the builder was given.
        kwargs: The builder's remaining keywords, read for the one that turns scalar mapping off.

    Returns:
        `{"color": Encoding}` naming the array the surface is coloured by, or `None` when it is coloured
        flat — in which case a key over it is refused rather than drawn over nothing.

        **`scalars=None` is not a flat surface on its own.** :meth:`pyvista.Plotter.add_mesh` falls back to
        the mesh's active scalars, which is always the elevation :func:`_terrain_mesh` binds, and draws its own
        bar titled `elevation` for it — measured on PyVista 0.48.4. The surface is flat only when `color=` is
        given as well, which is the keyword that switches scalar mapping off; `color=` on its own is ignored
        while scalars are active. A `scalars` that is neither a name nor `None` publishes nothing either:
        there is no name for a key to be titled after.
    """
    if isinstance(scalars, str) and scalars:
        return {"color": Encoding.by_field("color", scalars)}
    if scalars is not None or "color" in kwargs:
        return None
    return {"color": Encoding.by_field("color", ELEVATION)}


#: About how many pixels wide a flow's texture is made, whatever the size of its grid.
_FLOW_PIXELS = 1000


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    import pyvista as pv

    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


class TerrainMixin(_MixinBase):
    """Adds :meth:`terrain` — render a DEM/raster as 3-D relief — to a :class:`Scene3D`.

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

    def terrain(
        self,
        data: Any,
        *,
        name: Any = None,
        band: int = DEFAULT_BAND,
        z_exaggeration: float | None = None,
        cmap: str | None = None,
        scalars: str | None = ELEVATION,
        bands: int | None = None,
        base: float | None = None,
        base_color: Any = "#9a8f80",
        texture: Any = None,
        big_data_threshold: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Render a raster/DEM as a 3-D relief surface and register it as a layer.

        The raster is read through pyramids (via :func:`~digitalearth.base.sources.get_source` — numpy + coords +
        CRS, no xarray), turned into a ``StructuredGrid``, and added to the plotter. Colour by elevation
        (default) or pass ``scalars=None`` to colour by something else / a uniform colour.

        The raster is placed in the scene's display CRS: it sets that CRS when the scene has none, and is
        reprojected through pyramids when it is in another.

        **The surface spans the cell centres, not the cell edges.** One height is set per node, at the middle
        of each cell, which is what a surface through sampled elevations means — so the mesh is half a cell
        narrower than the raster's own extent on each side. The 2-D tiers draw the cells themselves and cover
        that extent (#301); whether a draped surface should too is decided with draping (#202).

        Metre elevations over a geographic scene are converted to degrees by the scene's CRS, not the
        raster's.

        **Vertical exaggeration is a property of the scene, not of this layer.** ``z_exaggeration`` sets
        :attr:`~digitalearth.three_d.core.base.Scene3DBase.vertical_exaggeration`, a PyVista view scale that applies
        to every actor — so two terrains in one scene cannot disagree about it, the value can be read back off
        the scene, and changing it needs no mesh rebuild. Leaving it ``None`` keeps whatever the scene is
        already set to (``1.0``, true scale, on a fresh scene). The ``exaggeration`` property of the web tier's
        MapLibre terrain behaves the same way.

        Args:
            data: A pyramids ``Dataset`` (or anything :func:`get_source` accepts), or an already-built
                :class:`~digitalearth.base.sources.Source`, holding the elevation raster.
            band: 1-based band index to read.
            z_exaggeration: Vertical exaggeration to render the **scene** at (``1.0`` = true scale; ``>1``
                accentuates relief). ``None`` leaves the scene's current exaggeration untouched.
            cmap: Matplotlib/colorcet colormap name for the elevation surface. ``None`` (the default) resolves
                it from the variable through :func:`~digitalearth.base.autostyle.auto_style` — the same lookup
                the static, interactive and web tiers use, so a DEM/field is drawn in the same colours on all
                four — falling back to ``"terrain"`` only when the lookup yields nothing.
            scalars: Scalar array to colour by (default the elevation); ``None`` for a flat colour. Ignored
                when ``texture`` is given — a draped image colours the surface instead of a scalar ramp.
            bands: Cut the surface into this many filled elevation bands with `PolyData.contour_banded` — the
                3-D filled-contour relief, so the DEM reads as discrete stepped bands rather than a continuous
                ramp. A missing cell leaves the same hole as in the ramp, and a flat raster is one band. `None`
                (default) draws the smooth ramp. Must be a positive count, and cannot be combined with `texture`
                (a draped image colours the surface instead of the band scalar); both are refused with a
                `ValueError` naming `bands`.
            base: Close the terrain down to this height, in metres, so it reads as a solid block of ground from the side
                rather than a sheet. It must be below all of the terrain. A missing cell is a shaft through the block.
            base_color: The colour of the block's sides and bottom. They are as see-through as the terrain, so an
                `opacity=` lets what is in the ground show from the side as well.
            texture: Imagery to drape over the relief (#202) — a path to an image file, a numpy
                ``(H, W, 3|4)`` RGB(A) array, or a band-first ``(3|4, H, W)`` array as a pyramids RGB raster's
                ``values``. The image is mapped orthographically from the surface's own x/y extent (planar
                draping); ``None`` (the default) colours by ``scalars`` as before. When given, no colour key
                is published, since the surface is coloured by the image rather than by a field.
            big_data_threshold: Cells above which the surface is coarsened before it is drawn (#207) — a
                terrain grid is strided to a coarser grid (#606), the way gdal builds overviews. ``None`` (the
                default) uses the scene's
                :attr:`~digitalearth.three_d.core.base.Scene3DBase.big_data_threshold`; a DEM at or under the budget
                is drawn exactly as it was built. Measured: a 708x708 DEM is drawn whole, a 709x709 one is
                reduced, and a 1000x1000 one goes from a 39.0 MB ``export_html`` page to a 12.3 MB one — see
                :mod:`digitalearth.three_d.builders.bigdata` for the table the budget comes from.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh` (``opacity``, ``show_edges``, ``pbr`` …).

        Returns:
            The registered :class:`pyvista.Actor` for the terrain surface, or `None` when the raster held
            no elevation to build a surface from, or no cell to cut into `bands` (see `strict` on
            :class:`~digitalearth.three_d.core.base.Scene3DBase`).

        Raises:
            OffLimbError: only when the scene was built with `strict=True` and the raster is empty or
                entirely nodata, or `bands` is given and every cell touches a missing one; by default that layer
                is skipped with a warning instead, so one blank tile does not cost a composed scene its other
                layers.
            ValueError: if `data` is a `Source` in a CRS other than the scene's — extracted coordinates cannot be
                reprojected; or if ``big_data_threshold`` is negative or not a whole number of cells.

        Examples:
            - A ramped DEM renders as a non-flat, correctly-oriented surface, and the exaggeration asked for is
              readable back off the scene:
                ```python
                >>> import numpy as np, pyvista as pv
                >>> from digitalearth.three_d import Scene3D
                >>> from digitalearth.base.sources import get_source
                >>> dem = np.add.outer(np.linspace(0, 1, 8), np.linspace(0, 1, 8))
                >>> scene = Scene3D(off_screen=True)
                >>> actor = scene.terrain(get_source(dem), z_exaggeration=3.0)
                >>> len(scene.layers)
                1
                >>> scene.vertical_exaggeration
                3.0
                >>> scene.close()

                ```
            - An all-nodata tile is skipped with a warning rather than rendered as a flat blank sheet; under
              ``strict=True`` it raises instead:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> from digitalearth.base.crs import OffLimbError
                >>> from digitalearth.base.sources import get_source
                >>> blank = get_source(np.full((4, 4), np.nan))
                >>> scene = Scene3D(off_screen=True)
                >>> scene.terrain(blank) is None, len(scene.layers)
                (True, 0)
                >>> scene.close()
                >>> strict = Scene3D(off_screen=True, strict=True)
                >>> try:
                ...     strict.terrain(blank)
                ... except OffLimbError as error:
                ...     print(error)
                ... finally:
                ...     strict.close()
                terrain: the raster holds no finite elevation

                ```
        """
        if z_exaggeration is not None:
            self.vertical_exaggeration = z_exaggeration
        if bands is not None:
            # Validated here, before the layer is built, so a bad request leaves the scene untouched. Banding
            # colours by the elevation band, so a draped `texture` (which colours by the image) has nothing to
            # band — the two are mutually exclusive rather than silently letting one win.
            if bands < 1:
                raise ValueError(f"bands must be a positive band count, got {bands}")
            if texture is not None:
                raise ValueError(
                    "bands colours the surface by its elevation band, so it cannot be combined with a draped "
                    "texture; pass one or the other"
                )
        return self._add_described_layer(
            kind="terrain",
            data=data,
            name=name,
            selection=Selection(band=(band,)),
            # The array the surface's colour comes from, so a key over this layer explains that array and is
            # titled after it (order 24). No scale: VTK holds the mapping from the array's own range through
            # its lookup table, which is what `scale=None` means. A draped image is not a field, so a textured
            # terrain publishes no colour encoding — a key over it would label nothing.
            encodings=None if texture is not None else _color_encoding(scalars, kwargs),
            cmap=cmap,
            scalars=scalars,
            bands=bands,
            **({} if base is None else {"base": float(base), "base_color": base_color}),
            texture=texture,
            big_data_threshold=self._resolve_big_data_threshold(
                big_data_threshold, caller="Scene3D.terrain()"
            ),
            **kwargs,
        )

    def flow_texture(
        self,
        u: Any,
        v: Any,
        *,
        elevation: Any = None,
        cmap: Any = "viridis",
        clim: tuple[float, float] | None = None,
        contrast: float = 0.6,
        length: int = 24,
        detail: int | None = None,
        name: Any = None,
        visible: bool = True,
        **kwargs: Any,
    ) -> Self:
        """Show the direction of a flow everywhere at once, as a streaky grain on a surface coloured by its speed.

        For wind, currents or water running over a relief, where arrows would have to be placed and would hide what is
        under them.

        Args:
            u: The part of the flow to the east: a pyramids `Dataset`, a path, a `Source` or a 2-D array.
            v: The part to the north, on the same grid.
            elevation: The relief to paint, on the same grid. `None` paints flat ground.
            cmap: Colours of the speed.
            clim: The speeds the colours start and end at. `None` is the slowest and fastest.
            contrast: How strong the grain is, from 0 to 1.
            length: How many pixels a streak reaches each way.
            detail: How many pixels to make of each cell. `None` picks a fine enough grain for the size of the grid.
            name: The layer's name; `None` numbers it by kind.
            visible: Whether the layer is drawn when added.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            This scene.

        Raises:
            ValueError: when the grids differ, the flow is in another CRS than the scene, or `contrast` is out of range.

        Examples:
            - A whirl:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> y, x = np.mgrid[-1:1:30j, -1:1:30j]
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.flow_texture(-y, x, name="whirl")
                >>> scene.get_layer("whirl").kind
                'flow_texture'
                >>> scene.close()

                ```

        See Also:
            digitalearth.three_d.builders.vector.VectorMixin.vectors: Arrows, which show how strong it is at each place.
        """
        if not 0 <= contrast <= 1:
            raise ValueError(
                f"flow_texture(contrast=) is from 0 to 1, got {contrast!r}"
            )
        self._add_described_layer(
            kind="flow_texture",
            data=u,
            name=name,
            visible=visible,
            v=v,
            elevation=elevation,
            cmap=cmap,
            clim=None if clim is None else [float(part) for part in clim],
            contrast=float(contrast),
            length=int(length),
            detail=detail,
            **kwargs,
        )
        return self

    def bivariate(
        self,
        a: Any,
        b: Any,
        *,
        scheme: str = "quantiles",
        n: int = 3,
        matrix: Any = None,
        bbox: Any = None,
        z: float = 0.0,
        name: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Drape a bivariate raster — two variables encoded as one colour from an n×n matrix (#492).

        A bivariate raster style: each of two rasters is cut into ``n`` classes by the shared
        classifier, and the ``(class_a, class_b)`` pair picks a colour from an ``n×n`` matrix. The colour
        computation is engine-neutral (:func:`digitalearth.base.bivariate.bivariate_rgba`), and this tier drapes
        the resulting RGBA image on a flat ground plane, the same texture path
        :meth:`terrain` and :meth:`~digitalearth.three_d.decoration.decoration.DecorationMixin.basemap` use.

        Args:
            a: The first variable, a 2-D array.
            b: The second variable, a 2-D array of the same shape as `a`.
            scheme: The classification scheme both variables are cut with (one of the shared schemes), so one
                ``scheme``/``n`` pair cuts the same classes here as on any tier.
            n: The number of classes per variable, and the side length of `matrix`.
            matrix: The ``n×n`` colour matrix as rows of hex strings; ``None`` uses the default 3×3 palette
                (which requires ``n == 3``).
            bbox: The ``(west, south, east, north)`` extent to drape the image over, in the scene's display
                CRS. ``None`` uses the array's own ``(0, 0, cols, rows)`` index extent.
            z: The ground-plane height the image is draped at.
            name: The layer id; ``None`` numbers it ``bivariate``.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered :class:`pyvista.Actor`, or ``None`` when nothing was drawn and the scene is not
            ``strict``.

        Raises:
            ValueError: when `bbox` is not four numbers, `matrix` is not ``n×n``, or `a` and `b` are not 2-D
                arrays of the same shape (the last two raised when the layer is drawn).

        Examples:
            - Drape two variables as one bivariate colour:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> a = np.add.outer(np.arange(6.0), np.arange(6.0))
                >>> b = np.add.outer(np.arange(6.0)[::-1], np.arange(6.0))
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.bivariate(a, b)
                >>> scene.get_layer(scene.layer_ids[-1]).kind
                'bivariate'
                >>> scene.close()

                ```
        """
        call = "Scene3D.bivariate()"
        extra: dict[str, Any] = {}
        if bbox is not None:
            edges = tuple(bbox)
            if len(edges) != 4:
                raise ValueError(
                    f"{call} bbox must be (west, south, east, north); got {bbox!r}"
                )
            extra["bbox"] = tuple(float(value) for value in edges)
        return self._add_described_layer(
            kind="bivariate",
            data=a,
            name=name,
            b=b,
            scheme=scheme,
            n=int(n),
            matrix=(
                tuple(tuple(row) for row in matrix) if matrix is not None else None
            ),
            z=float(z),
            **extra,
            **kwargs,
        )


def draw_bivariate(scene: Any, data: Any, layer: LayerSpec) -> tuple[Any, Any] | None:
    """Drape the bivariate-classified RGBA image a `bivariate` layer describes on a ground plane.

    The two variables are classified engine-neutrally
    (:func:`~digitalearth.base.bivariate.bivariate_rgba`), and the resulting ``(rows, cols, 4)`` RGBA image is
    draped on a flat :class:`pyvista.StructuredGrid` at the layer's ``z`` with the same texture path
    :func:`draw_terrain` uses for imagery — so the bivariate colour is pixels on a plane, not a per-cell mesh.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the first variable's 2-D array.
        layer: The layer's description, whose props carry the second variable, the scheme, the class count,
            the matrix, the extent and the ground-plane height.

    Returns:
        The ``(plane, actor)`` pair.

    Raises:
        ValueError: when the matrix is not ``n×n``, or the two arrays are not 2-D and the same shape.
    """
    props = drawing_props(layer.symbology.props)
    b = props.pop("b")
    scheme = props.pop("scheme", "quantiles")
    n = int(props.pop("n", 3))
    matrix = props.pop("matrix", None)
    bbox = props.pop("bbox", None)
    z = float(props.pop("z", 0.0))

    from digitalearth.base.bivariate import bivariate_rgba

    a_arr = np.asarray(data, dtype="float64")
    b_arr = np.asarray(b, dtype="float64")
    if a_arr.ndim != 2 or a_arr.shape != b_arr.shape:
        raise ValueError(
            f"bivariate expects two 2-D arrays of the same shape; got {a_arr.shape} and {b_arr.shape}"
        )
    classes = bivariate_rgba(a_arr, b_arr, scheme=scheme, n=n, matrix=matrix)
    image = classes.rgba.reshape(a_arr.shape[0], a_arr.shape[1], 4)
    rows, cols = a_arr.shape
    if bbox is not None:
        west, south, east, north = (float(value) for value in bbox)
    else:
        west, south, east, north = 0.0, 0.0, float(cols), float(rows)

    import pyvista as pv

    xx, yy = np.meshgrid(
        np.array([west, east], dtype="float64"),
        np.array([south, north], dtype="float64"),
    )
    plane = pv.StructuredGrid(xx, yy, np.full(xx.shape, z, dtype="float64"))
    _drape_uv(plane)
    return plane, scene.plotter.add_mesh(plane, texture=_as_texture(image), **props)


def _stand_on(
    scene: Any,
    layer: LayerSpec,
    relief: Any,
    base: float,
    metres: float,
    look: dict[str, Any],
) -> None:
    """Close a relief down to a flat base, as a second mesh that comes and goes with it.

    The relief stays a surface of its own, so that its colours, and what is draped on it, are not changed.

    Args:
        scene: The scene being drawn into.
        layer: The terrain's layer.
        relief: Its mesh.
        base: The height of the base, in metres.
        metres: What a height is multiplied by to draw it.
        look: The colour of the sides and the bottom, and how solid they are.

    Raises:
        ValueError: when the base is not below the relief.
    """
    import pyvista as pv

    ground = without_gaps(relief).extract_surface(algorithm="dataset_surface")
    if not ground.n_cells:
        return
    floor = base * metres
    if floor >= ground.bounds[4]:
        raise ValueError(
            f"terrain(base={base:g}) must be below the terrain, whose lowest point is at {ground.bounds[4] / metres:g}"
        )
    ground.clear_data()
    edge = ground.extract_feature_edges(
        boundary_edges=True,
        feature_edges=False,
        manifold_edges=False,
        non_manifold_edges=False,
    )
    top = np.asarray(edge.points, dtype="float64")
    foot = np.column_stack([top[:, :2], np.full(len(top), floor)])
    ends = edge.lines.reshape(-1, 3)[:, 1:]
    walls = pv.PolyData.from_regular_faces(
        np.vstack([top, foot]), np.hstack([ends, ends[:, ::-1] + len(top)])
    )
    bottom = ground.copy()
    bottom.points = np.column_stack(
        [
            np.asarray(ground.points, dtype="float64")[:, :2],
            np.full(ground.n_points, floor),
        ]
    )
    actor = scene.plotter.add_mesh(
        pv.merge([walls, bottom]), pickable=False, **look, reset_camera=False
    )
    scene.renderer.accompany(layer, actor)


def draw_terrain(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the surface a `terrain` layer describes and add it to the scene's plotter.

    Args:
        scene: The scene being drawn into — its display CRS places the raster and its `strict` policy decides
            what an empty one does.
        data: The layer's source object: a pyramids raster, a `Source`, or a 2-D array.
        layer: The layer's description. Its selection names the band; its symbology's props carry `cmap`,
            `scalars` and whatever else was passed to PyVista.

    Returns:
        The `(mesh, actor)` pair, or `None` when the raster held no finite elevation, or bands were asked for and
        every cell touches a missing one, and the scene is not `strict`.

    Raises:
        OffLimbError: when the raster holds nothing to draw and the scene is `strict`.
        ValueError: if `data` is a `Source` in a CRS other than the scene's.
    """
    props = drawing_props(layer.symbology.props)
    cmap = props.pop("cmap", None)
    texture = props.pop("texture", None)
    bands = props.pop("bands", None)
    base, base_color = props.pop("base", None), props.pop("base_color", None)
    budget = int(props.pop("big_data_threshold", DEFAULT_CELL_BUDGET))
    band = layer.selection.band[0] if layer.selection.band else 1
    placed = scene._place(data, layer="terrain")
    src = placed if isinstance(placed, Source) else get_source(placed, band=band)
    elevation = np.asarray(src.z.values, dtype="float64")
    if elevation.size == 0 or not np.isfinite(elevation).any():
        # A grid with no finite cell has no surface: PyVista would still build a mesh from it and render
        # a blank sheet at z=0, which reads as "the terrain is flat here" rather than "there is no data".
        scene._skip_empty("terrain", "the raster holds no finite elevation")
        return None
    # Geographic DEMs carry lon/lat (degrees) horizontally but metre elevation vertically; rescale the
    # vertical so true scale is a faithful, *visible* surface rather than a needle. That is a unit
    # conversion the scene's CRS dictates — the horizontal units every layer is drawn in — and the
    # layer's own only when the scene has none; exaggeration is the view scale, kept on the camera.
    units_crs = src.crs if scene.display_crs is None else scene.display_crs
    surface = _terrain_mesh(
        src.z.values, src.x.values, src.y.values, vertical_unit_scale(units_crs)
    )
    if texture is not None:
        # Attach the planar UV before the big-data reduction, so a reduced surface still carries its texture
        # coordinates (a strided terrain grid keeps them as its active TCoords). A draped image colours the
        # surface, so the elevation scalar is dropped.
        _drape_uv(surface)
    mesh = reduce_surface(surface, budget, kind="terrain")
    if base is not None:
        look = {"color": base_color, "opacity": props.get("opacity")}
        _stand_on(scene, layer, mesh, base, vertical_unit_scale(units_crs), look)
    if texture is not None:
        props.pop("scalars", None)
        return mesh, scene.plotter.add_mesh(mesh, texture=_as_texture(texture), **props)
    if bands is not None:
        # Filled banded contours (PV6): cut the surface into `bands` elevation bands with
        # `contour_banded`, a PolyData filter — so the StructuredGrid is first turned into a PolyData
        # (keeping its ELEVATION point scalar). The banded body carries a per-cell band index ("Scalars"),
        # which is what colours the stepped fill; the original scalar is replaced by it.
        scalar_name = props.pop("scalars", None) or ELEVATION
        # The missing cells are only hidden in the mesh, and `contour_banded` ends the process on their NaN. The
        # extractor is named so that the deprecation of its default does not fire.
        known = without_gaps(mesh).extract_surface(algorithm="dataset_surface")
        if known.n_cells == 0:
            scene._skip_empty("terrain", "every cell touches a missing elevation")
            return None
        banded = _in_bands(known, scalar_name, bands)
        return banded, scene.plotter.add_mesh(
            banded,
            scalars="Scalars",
            cmap=scene._auto_cmap(src, cmap, fallback="terrain"),
            **props,
        )
    return mesh, scene.plotter.add_mesh(
        mesh, cmap=scene._auto_cmap(src, cmap, fallback="terrain"), **props
    )


def draw_flow_texture(
    scene: Any, data: Any, layer: LayerSpec
) -> tuple[Any, Any] | None:
    """Paint the surface a `flow_texture` layer describes.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: the part of the flow to the east.
        layer: The layer's description, whose props carry the other part, the relief and the look.

    Returns:
        The `(surface, actor)` pair, or `None` when the flow has no value and the scene is not `strict`.
    """
    props = drawing_props(layer.symbology.props)
    flow = _Flow.on(scene, data, props.pop("v"), props.pop("elevation", None))
    look = {
        "cmap": props.pop("cmap", "viridis"),
        "clim": props.pop("clim", None),
        "contrast": props.pop("contrast", 0.6),
        "length": props.pop("length", 24),
        "detail": props.pop("detail", None),
    }
    if not np.isfinite(flow.speed).any():
        scene._skip_empty("flow_texture", "the flow has no value anywhere")
        return None
    units_crs = flow.crs if scene.display_crs is None else scene.display_crs
    ground = np.zeros_like(flow.u) if flow.heights is None else flow.heights
    surface = _terrain_mesh(
        np.where(np.isfinite(flow.speed), ground, np.nan),
        flow.x,
        flow.y,
        vertical_unit_scale(units_crs),
    )
    _drape_uv(surface)
    # The grain and the colours are the picture; light would only muddy them, unless there is a relief to show.
    props.setdefault("lighting", flow.heights is not None)
    texture = _as_texture((flow.picture(**look) * 255).astype("uint8"))
    return surface, scene.plotter.add_mesh(surface, texture=texture, **props)


@dataclass(frozen=True)
class _Flow:
    """A flow on one grid, and the relief it runs over.

    Attributes:
        u: How fast it goes east.
        v: How fast it goes north.
        heights: The relief, or `None` for a flat map.
        x: The columns' coordinates.
        y: The rows' coordinates.
        crs: What they are in.
    """

    u: np.ndarray
    v: np.ndarray
    heights: np.ndarray | None
    x: np.ndarray
    y: np.ndarray
    crs: Any

    @classmethod
    def on(cls, scene: Any, eastward: Any, northward: Any, relief: Any) -> "_Flow":
        """Read a flow for a scene.

        Args:
            scene: The scene.
            eastward: The raster of its part to the east.
            northward: The one of its part to the north.
            relief: The raster of heights, or `None`.

        Raises:
            ValueError: when the flow is in another CRS than the scene, or the rasters are not on one grid.
        """
        # Turned to another CRS, east would no longer be to the right, so a flow is only drawn where it is.
        placeable = scene.display_crs is None or declared_crs(eastward) is None
        if not placeable and needs_reproject(eastward, scene.display_crs):
            raise ValueError(
                "flow_texture() draws a flow in its own CRS, and this scene is in another; reproject the flow's "
                "parts first, or draw it in a scene of its own"
            )
        placed = scene._place(eastward, layer="flow_texture")
        source = placed if isinstance(placed, Source) else get_source(placed)
        assert source.x is not None  # a raster always has coordinates
        assert source.y is not None
        u, v = _grid_of(source), _grid_of(northward)
        heights = None if relief is None else _grid_of(relief)
        shapes = [grid.shape for grid in (u, v, heights) if grid is not None]
        if len(set(shapes)) > 1:
            raise ValueError(
                "flow_texture() needs its parts and its relief on one grid, got "
                + ", ".join(map(str, shapes))
            )
        x, y = (np.asarray(d.values, dtype="float64") for d in (source.x, source.y))
        return cls(u, v, heights, x, y, source.crs)

    @property
    def speed(self) -> np.ndarray:
        """How fast it goes, NaN where it has no value."""
        return np.asarray(np.hypot(self.u, self.v))

    def picture(
        self, *, cmap: Any, clim: Any, contrast: float, length: int, detail: int | None
    ) -> np.ndarray:
        """Return the flow as a picture: its speed in colour, its direction as grain.

        Args:
            cmap: The colours, slow to fast.
            clim: The speeds at both ends of them, or `None` for the slowest and the fastest.
            contrast: How much the grain darkens and lightens them.
            length: How far the grain is drawn out.
            detail: How many pixels a cell gets on each side, or `None` to choose.

        Returns:
            The `(rows, columns, 3)` picture, from 0 to 1.
        """
        from matplotlib import colormaps

        from digitalearth.base.flow_texture import flow_texture

        if detail is None:
            detail = int(np.clip(_FLOW_PIXELS // max(self.u.shape), 1, 8))
        # Rows run south in a raster and may run north in a bare array; the texture is worked out as it will be seen.
        south = 1.0 if self.y[0] > self.y[-1] else -1.0
        grain = flow_texture(self.u, south * self.v, detail=detail, length=length)
        low, high = clim or (np.nanmin(self.speed), np.nanmax(self.speed))
        share = np.clip((np.nan_to_num(self.speed) - low) / ((high - low) or 1.0), 0, 1)
        table = colormaps[cmap] if isinstance(cmap, str) else cmap
        fine = np.repeat(np.repeat(share, detail, axis=0), detail, axis=1)
        shade = 1.0 + contrast * (np.nan_to_num(grain, nan=0.5) * 2 - 1)
        picture = np.clip(table(fine)[..., :3] * shade[..., None], 0, 1)
        return np.asarray(picture if south > 0 else picture[::-1])


def _grid_of(data: Any) -> np.ndarray:
    """Return a raster's values as numbers, NaN where there are none.

    Args:
        data: A `Source`, or what one can be made from.
    """
    source = data if isinstance(data, Source) else get_source(data)
    assert source.z is not None  # a raster always has values
    return np.asarray(source.z.values, dtype="float64")
