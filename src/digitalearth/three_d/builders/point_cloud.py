"""PointCloudMixin — render scattered points (LiDAR / observations / raster cells) in 3-D.

Turns a point table into a PyVista ``PolyData`` and renders it with optional per-point colour, sphere markers,
and **eye-dome lighting** (the depth-cueing shading that makes dense point clouds legible). Inputs come from
pyramids — a numpy ``(N, 3)``/``(N, 2)`` table (e.g. ``Dataset.to_xyz()`` / LiDAR), or a GeoDataFrame of points
(e.g. ``Dataset.vector.to_geodataframe(geometry="point")`` or a pyramids ``FeatureCollection``, which *is* a
GeoDataFrame) — or a **LAS/LAZ file path**, read through the optional ``pointclouds`` dependency (#206).

The GeoDataFrame is **duck-typed** (``hasattr(data, "geometry")``) and only its coordinates are read — so this
module imports neither geopandas nor shapely (the HARD RULE / ``test_no_competitor_imports`` guard); pyramids does
all CRS work upstream. A LAS/LAZ path is decoded by ``pointclouds`` (the stack's point-cloud engine) into a
CRS-carrying :class:`~digitalearth.base.points.PointArrays` — this module never imports ``laspy`` itself, exactly
as it never imports geopandas: reading a point-cloud file is point-cloud I/O, which lives upstream.
"""

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from digitalearth.base.points import PointArrays
from digitalearth.three_d.builders.bigdata import DEFAULT_CELL_BUDGET, reduce_points
from digitalearth.three_d.builders.symbols import (
    asked_symbols,
    draw_symbols,
    sizes_for,
    symbol_props,
)
from digitalearth.three_d.core.base import classified_scalars

#: Attribute name the per-point colour scalar is stored under on the generated cloud.
SCALAR = "scalar"


def _coords_from_geodataframe(
    data: Any, value_column: str | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read ``(N, 3)`` coordinates (and an optional value column) off a points GeoDataFrame.

    Args:
        data: A GeoDataFrame of ``Point`` geometries (duck-typed; never imported as a GIS engine).
        value_column: Optional attribute column to colour by; ``None`` for an uncoloured cloud.

    Returns:
        tuple: ``(points, values)`` where ``points`` is an ``(N, 3)`` float array (z filled with 0 when the
        geometries are 2-D) and ``values`` is the column array or ``None``.
    """
    # The x/y/z read, the float64 coercion and the "zeros when the geometry is 2-D" rule are all
    # PointArrays' now — this tier wrote out its own copy of each.
    # centroids=False keeps the error this site has always raised: a point cloud of polygon centroids is
    # a plausible-looking picture of data the caller never asked to reduce.
    points = PointArrays.from_features(data, centroids=False).as_columns()
    values = (
        np.asarray(data[value_column].to_numpy(), dtype="float64")
        if value_column
        else None
    )
    return points, values


def _coords_from_array(data: Any) -> np.ndarray:
    """Coerce a numpy ``(N, 2)``/``(N, 3)`` point table to an ``(N, 3)`` float array (z=0 when 2-D).

    Args:
        data: An ``(N, 3)`` (x, y, z) or ``(N, 2)`` (x, y) array-like.

    Returns:
        numpy.ndarray: the ``(N, 3)`` float coordinate array.

    Raises:
        ValueError: if ``data`` is not 2-D with 2 or 3 columns.
    """
    arr = np.asarray(data, dtype="float64")
    if arr.ndim != 2 or arr.shape[1] not in (2, 3):
        raise ValueError(
            f"point_cloud expects an (N, 3) or (N, 2) table, got shape {arr.shape}"
        )
    if arr.shape[1] == 2:
        arr = np.column_stack([arr, np.zeros(len(arr))])
    return arr


def _placed_coords(
    placed: Any, value_column: str | None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Return ``(points, gdf_values)`` for a placed point source, dispatching on its shape.

    The three inputs the draw step can receive after :meth:`Scene3DBase._place`: a GeoDataFrame of points
    (duck-typed by ``geometry``, which also yields a value column), a CRS-carrying
    :class:`~digitalearth.base.points.PointArrays` (e.g. a decoded LAS/LAZ file — its colour field rode along
    as ``values``, so there is none here), or a bare ``(N, 2)``/``(N, 3)`` array.

    Args:
        placed: The placed source: a points GeoDataFrame, a `PointArrays`, or an array-like table.
        value_column: The column to read off a GeoDataFrame; ignored for the other two shapes.

    Returns:
        tuple: ``(points, gdf_values)`` — an ``(N, 3)`` float coordinate array and the GeoDataFrame value
        column (or ``None`` for the non-GeoDataFrame shapes).
    """
    if hasattr(placed, "geometry"):
        return _coords_from_geodataframe(placed, value_column)
    if isinstance(placed, PointArrays):
        return placed.as_columns(), None
    return _coords_from_array(placed), None


#: LAS/LAZ per-point fields a cloud may be coloured by via ``value_column=`` (the `pointclouds` accessors).
LAS_COLOUR_FIELDS = ("classification", "intensity", "return_number", "x", "y", "z")


def _require_pointclouds():
    """Import and return the `pointclouds` package, or raise a clear, actionable error when it is missing.

    Returns:
        module: the imported ``pointclouds`` package.

    Raises:
        ImportError: when ``pointclouds`` is not installed, naming the exact install command — the same shape
            :func:`~digitalearth.three_d.builders.globe._require_geovista` uses, so a bare install fails loudly
            at the call rather than at import time.
    """
    try:
        import pointclouds
    except ImportError as exc:
        raise ImportError(
            "Scene3D.point_cloud() needs the optional dependency 'pointclouds' to read a LAS/LAZ file. "
            "Install it with:  pip install 'digitalearth[3d]'"
        ) from exc
    return pointclouds


def _las_colour(cloud: Any, value_column: str) -> np.ndarray:
    """Pull the per-point field a LAS/LAZ cloud is coloured by off a `pointclouds.PointCloud`.

    Args:
        cloud: A ``pointclouds.PointCloud``.
        value_column: The field name to colour by, one of :data:`LAS_COLOUR_FIELDS` (case-insensitive).

    Returns:
        numpy.ndarray: the ``(N,)`` field as float64.

    Raises:
        ValueError: when ``value_column`` is not a field the reader exposes.
    """
    key = str(value_column).lower()
    if key not in LAS_COLOUR_FIELDS:
        raise ValueError(
            f"point_cloud() cannot colour a LAS/LAZ cloud by {value_column!r}; "
            f"choose one of {', '.join(LAS_COLOUR_FIELDS)}"
        )
    return np.asarray(getattr(cloud, key), dtype="float64")


#: ``read_options`` keys passed to ``pointclouds.PointCloud.read_file`` — the windowed/level-of-detail read
#: (``bbox``/``resolution``/``level`` select an area or a COPC octree level without decoding the whole tile).
_READ_WINDOW_KEYS = ("bbox", "resolution", "level")
#: ``read_options`` keys applied as ``PointCloud`` ops after the read, each a ``{kwarg: value}`` mapping, in
#: this fixed order (narrow, then thin, then clip to the final AOI).
_READ_OP_KEYS = ("filter", "decimate", "clip")


def _apply_read_options(
    cloud_cls: Any, path: str | Path, read_options: Mapping[str, Any] | None
) -> Any:
    """Read a cloud through `pointclouds`, applying the windowed read and the filter/decimate/clip pipeline.

    Args:
        cloud_cls: The ``pointclouds.PointCloud`` class whose ``read_file`` opens the tile.
        path: The LAS/LAZ/COPC path to read.
        read_options: ``bbox``/``resolution``/``level`` forwarded to ``read_file`` (a windowed COPC read), and
            ``filter``/``decimate``/``clip`` applied as ops in that order, each a mapping of keyword arguments.
            ``None`` reads the whole tile.

    Returns:
        The ``pointclouds.PointCloud`` after the window and the ops.

    Raises:
        ValueError: when ``read_options`` carries a key that is neither a window key nor an op.
    """
    options = dict(read_options or {})
    unknown = sorted(set(options) - set(_READ_WINDOW_KEYS) - set(_READ_OP_KEYS))
    if unknown:
        accepted = ", ".join(_READ_WINDOW_KEYS + _READ_OP_KEYS)
        raise ValueError(
            f"read_options got unknown key(s) {unknown}; accepted keys are {accepted}"
        )
    window = {key: options[key] for key in _READ_WINDOW_KEYS if key in options}
    cloud = cloud_cls.read_file(str(path), **window)
    for op in _READ_OP_KEYS:
        if op in options:
            cloud = getattr(cloud, op)(**options[op])
    return cloud


def _read_las_path(
    path: str | Path,
    value_column: str | None,
    read_options: Mapping[str, Any] | None = None,
) -> tuple[PointArrays, np.ndarray | None]:
    """Read a LAS/LAZ file into CRS-carrying coordinates and an optional colour field, through `pointclouds`.

    Reading a point-cloud file is point-cloud I/O, which lives in ``pointclouds`` (the stack's point-cloud
    engine), not here: this consumes its public reader and never touches ``laspy``. The coordinates come back
    scaled (``pointclouds`` applies the LAS scale/offset) and tagged with the file's CRS, so the scene adopts or
    reprojects them exactly as it does a GeoDataFrame — all through :meth:`Scene3DBase._place`.

    Args:
        path: A ``.las`` or ``.laz`` file path.
        value_column: A per-point field to colour by (see :data:`LAS_COLOUR_FIELDS`), or ``None`` for an
            uncoloured cloud.

    Returns:
        tuple: ``(coords, values)`` — a :class:`~digitalearth.base.points.PointArrays` of the scaled ``x/y/z``
        carrying the file's CRS, and the chosen colour field as a float array (or ``None``).

    Raises:
        ImportError: when ``pointclouds`` is not installed.
        ValueError: when ``path`` is not a ``.las``/``.laz`` file, or ``value_column`` names an unknown field.
    """
    suffix = Path(path).suffix.lower()
    if suffix not in (".las", ".laz"):
        raise ValueError(
            f"point_cloud() reads a file only as LAS/LAZ, got {Path(path).name!r}; pass a .las/.laz path, or "
            "decode other formats to an (N, 3) array first"
        )
    pointclouds = _require_pointclouds()
    cloud = _apply_read_options(pointclouds.PointCloud, path, read_options)
    # `cloud.crs` is a pyproj.CRS; carry it as its EPSG code when it has one, so the scene's display CRS and any
    # reproject-refusal message read as `28992` rather than the multi-line pyproj repr. A CRS with no authority
    # code (rare for LAS) is carried verbatim — still correct, just verbose.
    epsg = cloud.crs.to_epsg() if cloud.crs is not None else None
    coords = PointArrays.of(
        cloud.x, cloud.y, cloud.z, crs=epsg if epsg is not None else cloud.crs
    )
    values = _las_colour(cloud, value_column) if value_column else None
    return coords, values


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


from digitalearth.base.spec import Encoding, LayerSpec  # noqa: E402
from digitalearth.three_d.core.layer import drawing_props  # noqa: E402


class PointCloudMixin(_MixinBase):
    """Adds :meth:`point_cloud` — render scattered 3-D points — to a :class:`Scene3D`.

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

    def point_cloud(
        self,
        data: Any,
        *,
        name: Any = None,
        values: np.ndarray | None = None,
        value_column: str | None = None,
        read_options: Mapping[str, Any] | None = None,
        size: float = 5.0,
        scheme: Any | None = None,
        k: int = 5,
        render_points_as_spheres: bool = True,
        eye_dome_lighting: bool = True,
        cmap: str = "viridis",
        big_data_threshold: int | None = None,
        **kwargs: Any,
    ) -> Any:
        """Render a point cloud (LiDAR / observations / raster cells) and register it as a layer.

        A GeoDataFrame is placed in the scene's display CRS — setting it when the scene has none, reprojected
        through pyramids when it is in another. A numpy point table declares no CRS and is placed as given.

        Args:
            data: A numpy ``(N, 3)``/``(N, 2)`` point table (e.g. ``Dataset.to_xyz()`` or LiDAR xyz), a
                GeoDataFrame of ``Point`` geometries (e.g. ``Dataset.vector.to_geodataframe(geometry="point")``), or a
                path to a **LAS/LAZ file** (``str``/``Path``), read through the optional ``pointclouds``
                dependency: coordinates come back scaled (its LAS scale/offset applied) and the file's CRS sets
                or reprojects the scene exactly as a GeoDataFrame's does.
            values: Explicit per-point scalar array to colour by (overrides ``value_column``).
            value_column: Column name to colour by when ``data`` is a GeoDataFrame; for a LAS/LAZ path, a
                per-point field — one of ``classification``, ``intensity``, ``return_number`` (or ``x``/``y``/
                ``z``). ``None`` for no colour.
            read_options: A `pointclouds` read pipeline applied **only when `data` is a file path**; passing it
                with an in-memory table is refused. ``bbox``/``resolution``/``level`` go to
                ``PointCloud.read_file`` for a windowed, level-of-detail COPC read; then ``filter``,
                ``decimate`` and ``clip`` — each a ``{keyword: value}`` mapping — apply the matching
                ``PointCloud`` ops in that order (e.g. ``{"filter": {"classification": [2]}, "decimate":
                {"fraction": 0.5, "method": "random", "seed": 0}, "clip": {"bbox": (xmin, ymin, xmax, ymax)}}``).
                ``None`` reads the whole file.
            size: Marker size in pixels (default ``5.0``). Named ``size`` on every tier, so one number means
                one visual marker size whichever backend drew it.
            scheme: How the colour values are classified, when the cloud is coloured at all. ``None`` (the
                default) is a continuous ramp over the raw values; ``"categorical"`` gives every distinct
                value its own colour; any other ``cleopatra.styling.styles.classify`` scheme name
                (``"quantiles"``, ``"equal_interval"``, ``"fisher_jenks"``, …) colours ``k`` graduated
                classes. The classes are computed exactly as the 2-D tiers compute them.
            k: Number of classes for a graduated ``scheme``; ignored otherwise.
            render_points_as_spheres: Draw points as shaded spheres (cleaner than flat dots).
            eye_dome_lighting: Enable depth-cueing eye-dome lighting (recommended for dense clouds).
            cmap: Colormap used when the cloud is coloured by a scalar.
            big_data_threshold: Points above which the cloud is subsampled (an even stride over the points)
                before it is drawn (#207). ``None`` (the default) uses the scene's
                :attr:`~digitalearth.three_d.core.base.Scene3DBase.big_data_threshold`; a cloud at or under the
                budget keeps every point. The subsample is deterministic, so the render repeats, and the
                colour scalar is carried through.
            **kwargs: `size_column` is the column that says how big each point is, such as an earthquake's magnitude,
                or one number per point. The points are drawn as spheres of that size, centred where they are, and
                `size` is not used. A point whose size is missing, 0 or less is left out. `symbol_size` is what each
                value of it is multiplied by to give the width of its sphere, in metres. `None` picks widths that can
                be seen.

                The rest is forwarded to :meth:`pyvista.Plotter.add_points`. A coloured cloud derives `scalars`,
                `clim` and `n_colors`, so pinning one of those beside `values=`/`value_column=` is a `TypeError`
                naming the keyword. `nan_color` is honoured instead of refused: the colour missing data is drawn in
                is a choice the colouring only fills a default for.

        Returns:
            The registered :class:`pyvista.Actor` for the point cloud, or ``None`` when the cloud held no
            points (see ``strict`` on :class:`~digitalearth.three_d.core.base.Scene3DBase`).

        Raises:
            ValueError: if ``values`` does not have one entry per point, if ``scheme`` cannot classify
                the values, or if `data` declares a CRS other than the scene's and cannot be reprojected (a
                `PointArrays`). Also — only when the scene was built with ``strict=True`` —
                :class:`~digitalearth.base.crs.OffLimbError` for an empty cloud, which is otherwise skipped
                with a warning.

        Examples:
            - Render a coloured LiDAR-style xyz table:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> pts = np.column_stack([np.arange(50.0), np.arange(50.0), np.linspace(0, 9, 50)])
                >>> scene = Scene3D(off_screen=True)
                >>> actor = scene.point_cloud(pts, values=pts[:, 2])
                >>> len(scene.layers)
                1
                >>> scene.close()

                ```
            - A 2-D table is lifted to z=0 and rendered uncoloured:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.point_cloud(np.random.default_rng(0).random((30, 2)))
                >>> scene.layers[0][0].n_points
                30
                >>> scene.close()

                ```
            - Classify the colours into quantile classes instead of a continuous ramp:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> pts = np.column_stack([np.arange(20.0), np.arange(20.0), np.zeros(20)])
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.point_cloud(pts, values=pts[:, 0], scheme="quantiles", k=4)
                >>> sorted(set(int(v) for v in scene.layers[0][0]["scalar"]))
                [0, 1, 2, 3]
                >>> scene.close()

                ```
            - Read a LAS/LAZ survey from disk and colour it by ASPRS classification (needs the `3d` extra):
                ```python
                >>> from digitalearth.three_d import Scene3D  # doctest: +SKIP
                >>> scene = Scene3D(off_screen=True)  # doctest: +SKIP
                >>> _ = scene.point_cloud(  # doctest: +SKIP
                ...     "survey.laz", value_column="classification", scheme="categorical"
                ... )
                >>> scene.display_crs  # adopted from the file's header  # doctest: +SKIP
                28992
                >>> scene.close()  # doctest: +SKIP

                ```
        """
        if read_options is not None and not isinstance(data, (str, Path)):
            raise ValueError(
                "point_cloud() read_options applies only to a LAS/LAZ/COPC file path, not an in-memory "
                "table or GeoDataFrame; drop read_options"
            )
        if isinstance(data, (str, Path)):
            # A LAS/LAZ path is decoded by pointclouds into CRS-carrying coordinates plus the chosen field.
            # The field becomes an explicit `values` array (so the drawer never re-reads the file), while
            # `value_column` is kept only to title the colour key after the field.
            if values is not None:
                # An explicit values= array colours the cloud and overrides any file field, so drop
                # value_column — otherwise the colour key is titled after a field that was never read (L3).
                value_column = None
            data, las_values = _read_las_path(data, value_column, read_options)
            if values is None:
                values = las_values
                # Title the key by the field's canonical lower-case name, matching the field actually read,
                # since the lookup itself is case-insensitive (N2).
                if value_column is not None:
                    value_column = value_column.lower()
        symbol_size = kwargs.pop("symbol_size", None)
        size_column = kwargs.pop("size_column", None)
        return self._add_described_layer(
            kind="point_cloud",
            data=data,
            name=name,
            encodings=_color_encoding(data, values, value_column, scheme, k, cmap),
            values=values,
            value_column=value_column,
            size=size,
            **symbol_props(None, symbol_size, size_column),
            scheme=scheme,
            k=k,
            render_points_as_spheres=render_points_as_spheres,
            eye_dome_lighting=eye_dome_lighting,
            cmap=cmap,
            big_data_threshold=self._resolve_big_data_threshold(
                big_data_threshold, caller="Scene3D.point_cloud()"
            ),
            **kwargs,
        )

    def point_cloud_surface(
        self,
        data: Any,
        *,
        cell_size: float,
        aggregate: str = "mean",
        read_options: Mapping[str, Any] | None = None,
        nodata: float = float("nan"),
        name: Any = None,
        **kwargs: Any,
    ) -> Any:
        """Rasterize a LAS/LAZ/COPC cloud to a DSM/DTM and drape it as a relief surface.

        Reads the file through ``pointclouds`` (optionally narrowing it with ``read_options``, exactly as
        :meth:`point_cloud` does), grids it with ``PointCloud.to_grid``, builds a pyramids ``Dataset`` from the
        returned ``(array, geotransform, crs)``, and draws it through :meth:`terrain` — so the surface is a
        ``terrain`` layer, no new kind, and the gridding/CRS stay in ``pointclouds``/pyramids. The surface is
        placed in the file's CRS, setting the scene's when it has none.

        Args:
            data: A path to a ``.las``/``.laz``/COPC file. An in-memory table is refused — gridding is a
                ``pointclouds`` operation on a read cloud.
            cell_size: The DSM/DTM cell size, in the cloud's own units, passed to ``PointCloud.to_grid``.
            aggregate: How points in a cell combine into its value (``"mean"``, ``"min"``, ``"max"``, …),
                passed to ``to_grid``. ``"min"`` gives a bare-earth-leaning DTM, ``"max"`` a canopy/roof DSM.
            read_options: The same read pipeline :meth:`point_cloud` accepts, applied to the cloud **before**
                it is gridded (a windowed read, then ``filter``/``decimate``/``clip``). ``None`` grids the
                whole file.
            nodata: The value empty cells carry, passed to ``to_grid`` and set as the ``Dataset`` no-data value;
                ``nan`` by default.
            name: The layer's name; ``None`` numbers it by kind.
            **kwargs: Forwarded to :meth:`terrain` (e.g. ``z_exaggeration``, ``cmap``, ``texture``).

        Returns:
            The registered surface actor, as :meth:`terrain` returns it.

        Raises:
            ImportError: when the optional ``pointclouds`` dependency is not installed.
            ValueError: when ``data`` is not a file path, or ``read_options`` carries an unknown key.
        """
        if not isinstance(data, (str, Path)):
            raise ValueError(
                "point_cloud_surface() rasterizes a LAS/LAZ/COPC file, so data must be a file path, not an "
                "in-memory table; grid it with pointclouds.PointCloud.to_grid yourself and pass the Dataset "
                "to terrain() instead"
            )
        from pyramids.base.georeference import GeoReference
        from pyramids.dataset import Dataset

        pointclouds = _require_pointclouds()
        cloud = _apply_read_options(pointclouds.PointCloud, data, read_options)
        array, geotransform, crs = cloud.to_grid(
            cell_size=cell_size, aggregate=aggregate, nodata=nodata
        )
        epsg = crs.to_epsg() if crs is not None else None
        dataset = Dataset.from_array(
            array,
            geo_ref=GeoReference(geo=geotransform, epsg=epsg),
            no_data_value=nodata,
        )
        # terrain() is a sibling capability mixin's method, present only on the composed Scene3D (as legend()
        # is reached from decoration): resolved at runtime through self, invisible to the per-mixin type view.
        return self.terrain(dataset, name=name, **kwargs)  # type: ignore[attr-defined]


def _color_encoding(
    data: Any,
    values: Any,
    value_column: Any,
    scheme: Any,
    k: int,
    cmap: Any,
) -> dict[str, Encoding] | None:
    """Return the colour encoding a coloured cloud publishes, or `None` for an uncoloured one.

    The cloud's colour comes from a value per point, so a key over it explains that column — which is what
    order 24 needs recorded on the layer rather than rebuilt from whatever was drawn last.

    Args:
        data: The builder's input, read for `value_column` when one was named.
        values: The explicit per-point value array, or `None`.
        value_column: The attribute column to colour by, or `None`.
        scheme: How the values are classified, or `None` for a continuous ramp.
        k: How many classes a graduated scheme cuts.
        cmap: The colormap the classes come from.

    Returns:
        `{"color": Encoding}` naming :data:`SCALAR` — the array the drawer binds on the cloud — with the scale
        the values are cut into, or `None` when the cloud colours by nothing at all. The **field** is the
        column's name when one was given, since that is what a reader wants a key titled after; the array
        name is what PyVista titles its own bar with, and the two agree for the unnamed case.

        The scale is `None` when the values cannot be reached or cannot be classified: the drawer classifies
        the same column moments later and raises the tier's own message for it (see
        :func:`~digitalearth.three_d.legends.legend.color_scale`).
    """
    from digitalearth.three_d.legends.legend import color_scale

    column = np.asarray(values) if values is not None else None
    if column is None and value_column:
        try:
            column = np.asarray(data[value_column])
        # A column this input does not carry, or an input that cannot be subscripted at all. The drawer
        # reaches the same column through the placed data and raises there; publishing no encoding leaves
        # the layer under-described rather than moving a caller's error to another call.
        except Exception:  # noqa: BLE001
            return None
    if column is None:
        return None
    return {
        "color": Encoding.by_field(
            "color",
            value_column or SCALAR,
            scale=color_scale(column, scheme=scheme, k=k, cmap=cmap),
        )
    }


def _refuse_folded_marker_size(props: dict[str, Any]) -> None:
    """Refuse ``point_size=``, the deleted spelling this drawer folds ``size=`` onto.

    ``point_size`` is a real :meth:`pyvista.Plotter.add_points` keyword, so PyVista's own unknown-keyword
    guard never sees it: it arrived through the builder's ``**kwargs``, and the size fold on the next line
    then overwrote it. ``point_cloud(point_size=40)`` therefore drew at the ``size`` default of 5.0 — it
    neither worked nor refused, while every other tier refuses the spelling outright because the parameter is
    gone from the signature (review H4).

    Args:
        props: The layer's drawing properties, before the ``size`` → ``point_size`` fold.

    Raises:
        TypeError: when ``point_size`` is among them.
    """
    if "point_size" in props:
        raise TypeError(
            "point_cloud() got point_size=, which is the deleted spelling of size=: the marker size is "
            "size= on every tier, and point_size= is the PyVista keyword size= is folded onto here, so "
            "passing it is overwritten — pass size= instead"
        )


def _refuse_derived_colours(
    props: Mapping[str, Any], style: Mapping[str, Any], *, scheme: Any
) -> None:
    """Refuse a colour keyword the cloud's own colouring derives, naming it.

    The style :func:`~digitalearth.three_d.core.base.classified_scalars` builds is splatted over ``props``, so a
    caller pinning ``clim=`` on a coloured cloud silently lost it to the class-index range — the same clash
    :func:`~digitalearth.three_d.builders.vector._classify_or_refuse` already refuses for an extruded polygon, which
    this drawer did not (review H4). ``scalars`` is in the same position: the cloud binds its own array name.

    What is refused is a *consequence* of the classification, not a choice inside it. ``clim`` and ``n_colors``
    are the class-index range and the class count, and overriding either re-colours the wrong classes;
    ``scalars`` is the array name the cloud binds. ``nan_color`` is neither — it is the colour missing data is
    drawn in, which the classifier fills from
    :data:`~digitalearth.base.symbology.MISSING_COLOR` as a **default** — so it is honoured where the caller
    gave one, the way ``cmap`` already is. Refusing it left no way to choose a missing-data colour on a coloured
    cloud at all, since the advice "drop it, or drop values=" means giving up the colouring (review R2-L2).

    Args:
        props: The caller's remaining keywords, with any ``nan_color`` already taken out by the drawer.
        style: The colour keywords the classification derived, ``scalars`` already taken out.
        scheme: How the values were classified, named in the message so the caller can drop one side.

    Raises:
        TypeError: when a keyword the colouring derives was also passed by the caller.
    """
    clashing = sorted((set(style) | {"scalars"}) & set(props))
    if not clashing:
        return
    names = ", ".join(f"{name}=" for name in clashing)
    # "(scheme=None)" read as a scheme named None on the continuous path, where there is no classification to
    # speak of — the values reach the engine as they are and the ramp is what owns the range (review R2-L2).
    colouring = (
        "the continuous ramp it colours the values by"
        if scheme is None
        else f"the values it colours by (scheme={scheme!r})"
    )
    raise TypeError(
        f"point_cloud() got {names} together with {colouring}, which sets {names} itself; drop it, or drop "
        "values=/value_column="
    )


def draw_point_cloud(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Build the cloud a `point_cloud` layer describes and add it to the scene's plotter.

    Args:
        scene: The scene being drawn into.
        data: The layer's source object: a point table, or a GeoDataFrame of points.
        layer: The layer's description, whose props carry the values, the classification and the point style.

    Returns:
        The `(cloud, actor)` pair, or `None` when the table held no points and the scene is not `strict`.

    Raises:
        ValueError: if the values do not have one entry per point, or the scheme cannot classify them.
        OffLimbError: when the table is empty and the scene is `strict`.
    """
    props = drawing_props(layer.symbology.props)
    values = props.pop("values", None)
    value_column = props.pop("value_column", None)
    scheme = props.pop("scheme", None)
    k = props.pop("k", 5)
    cmap = props.pop("cmap", "viridis")
    eye_dome_lighting = props.pop("eye_dome_lighting", True)
    budget = int(props.pop("big_data_threshold", DEFAULT_CELL_BUDGET))
    _refuse_folded_marker_size(props)
    props["point_size"] = props.pop("size", None)
    placed = scene._place(data, layer="point_cloud")
    points, gdf_values = _placed_coords(placed, value_column)

    scalar = np.asarray(values) if values is not None else gdf_values
    asked = asked_symbols(props)
    if len(points) == 0:
        # Validate the scalar length first so an empty cloud paired with values is still a caller error,
        # not a silently skipped layer.
        if scalar is not None and len(scalar) != 0:
            raise ValueError(
                f"values length {len(scalar)} does not match {len(points)} points"
            )
        scene._skip_empty("point_cloud", "the point table is empty")
        return None
    import pyvista as pv

    cloud = pv.PolyData(points)
    if scalar is not None:
        if len(scalar) != len(points):
            raise ValueError(
                f"values length {len(scalar)} does not match {len(points)} points"
            )
        # The layer's own colour encoding carries the classification `_color_encoding` cut to describe this
        # cloud, from the same column with the same scheme and k. Handing it over is what makes that one
        # computation rather than two: a 50,000-point cloud scanned its values twice to draw once, whether
        # or not a key was ever asked for (review N4). A layer whose column could not be cut publishes no
        # scale, and the refusal a caller should see is still raised from here.
        encoding = layer.symbology.encoding("color")
        style = classified_scalars(
            scalar,
            scheme=scheme,
            k=k,
            cmap=cmap,
            scale=None if encoding is None else encoding.scale,
        )
        cloud[SCALAR] = style.pop("scalars")
        # Taken out before the clash check, as `cmap` is above: the classifier fills `nan_color` from the
        # shared missing-data colour as a default, so a caller who named one is choosing, not colliding
        # (review R2-L2).
        chosen_nan_color = props.pop("nan_color", None)
        _refuse_derived_colours(props, style, scheme=scheme)
        if chosen_nan_color is not None:
            style["nan_color"] = chosen_nan_color
        props.update(scalars=SCALAR, **style)

    if asked:
        sizes = sizes_for(placed, asked.get("size_column"), len(points))
        return _draw_balls(scene, asked, cloud, sizes, {**props, "budget": budget})

    # Thin the cloud to the budget last, once its colour scalar is attached, so `extract_points` carries the
    # scalar through and the subsample is of the finished cloud rather than of bare coordinates (#207).
    cloud = reduce_points(cloud, budget, kind="point_cloud")
    actor = scene.plotter.add_points(cloud, **props)
    if eye_dome_lighting:
        scene.plotter.enable_eye_dome_lighting()
    return cloud, actor


def _draw_balls(
    scene: Any,
    asked: dict[str, Any],
    cloud: Any,
    sizes: np.ndarray,
    props: dict[str, Any],
) -> Any:
    """Draw a cloud as balls of different sizes, centred on its points.

    Args:
        scene: The scene being drawn into.
        asked: What the layer says about its symbols.
        cloud: The points, with what they are coloured by.
        sizes: How big each is.
        props: The layer's drawing properties, some of which only markers have, and the size budget.

    Returns:
        The `(mesh, actor)` pair, or `None` when no point has a size and the scene is not `strict`.
    """
    for marker in ("point_size", "render_points_as_spheres", "scalars"):
        props.pop(marker, None)
    colours = cloud.point_data.get(SCALAR)
    style = None if colours is None else {"scalars": colours}
    drawn = draw_symbols(
        scene, asked, np.asarray(cloud.points), sizes, style=style, **props
    )
    if drawn is None:
        scene._skip_empty("point_cloud", "no point has a size above 0")
    return drawn
