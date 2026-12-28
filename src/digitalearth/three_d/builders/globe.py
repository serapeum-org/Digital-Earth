"""GlobeMixin — render a global field on a true textured 3-D sphere (via geovista).

Wraps a lon/lat field around an ellipsoidal Earth using **geovista** (the cartographic layer over PyVista), with
optional Natural-Earth coastlines. geovista is **optional and isolated**: it is imported *lazily inside*
:meth:`globe` (never at module import), so the rest of the 3-D tier works without it, and a missing install yields
a clear, actionable error rather than an import-time crash. CRS/reprojection stays in pyramids — projected input is
warped to EPSG:4326 via ``Dataset.spatial.to_crs`` before extraction, the same way every other tier reaches its display
CRS — and geovista is used only to drape the already-prepared lon/lat numpy field onto a sphere.

geovista pulls cartopy transitively — that is *its* dependency, never imported here (the HARD RULE /
``test_no_competitor_imports`` guard); this module imports only ``geovista`` itself, lazily.
"""

import re
from typing import TYPE_CHECKING, Any

import numpy as np

from digitalearth.base.crs import declared_crs, is_geographic, reproject
from digitalearth.base.engines import supports
from digitalearth.base.sources import Source, get_source
from digitalearth.base.sources.extractors import _any_netcdf_type
from digitalearth.base.sources.variable import default_variable
from digitalearth.base.spec.bounds import same_crs

#: Fallback scalar-array name ``geovista.Transform.from_1d`` assigns to the draped field (used only if the mesh
#: exposes no active scalars). Prefer ``mesh.active_scalars_name`` so the binding tracks geovista's own choice.
_GEOVISTA_DATA = "point_data"

#: The CRS a globe is drawn in. geovista drapes ``(lon, lat)`` onto a WGS84 sphere, so projected input is
#: warped to this through pyramids before it is extracted.
GEOGRAPHIC_EPSG = 4326

#: A coordinate this large marks a cell without a place: files fill such cells with 1e20 or 9.97e36.
_NO_PLACE = 1e15

#: geovista's base-imagery texture functions, by name. Each is fetched from geovista-data on first use and
#: cached locally; ``globe(imagery=<name>)`` resolves one of these, or takes a ready ``pyvista.Texture`` instead.
_GLOBE_TEXTURES = frozenset(
    {"natural_earth_1", "natural_earth_hypsometric", "blue_marble", "checkerboard"}
)


def _check_geographic(lon: np.ndarray, lat: np.ndarray) -> None:
    """Last-resort guard for input carrying **no CRS**: do its coordinates at least look like lon/lat?

    A pyramids ``Dataset`` never reaches here unreprojected (:meth:`GlobeMixin._to_geographic_source` warps it
    first), and a :class:`~digitalearth.base.sources.Source` that carries a projected CRS is rejected by that
    CRS, named outright. What is left is input with no CRS at all — a bare ``Source``, or a raw numpy array —
    for which the coordinate range is the only evidence available. geovista drapes ``(lon, lat)`` onto a WGS84
    sphere, so metre-scale coordinates would silently place the field in the wrong spot.

    Args:
        lon: Longitude coordinate vector.
        lat: Latitude coordinate vector.

    Raises:
        ValueError: if any coordinate falls outside geographic bounds (``|lon| > 360`` or ``|lat| > 90``).
    """
    if np.nanmax(np.abs(lon)) > 360.0 or np.nanmax(np.abs(lat)) > 90.0:
        raise ValueError(
            "globe() got data with no CRS whose coordinates look projected rather than lon/lat. Without a CRS "
            "there is nothing to reproject from, so reproject in pyramids first, e.g. dataset.spatial.to_crs(4326), "
            "then call globe()."
        )


#: What GDAL calls one variable of a NetCDF file: `NETCDF:"file.nc":name`, or `:/group/name` for one in a group.
_NETCDF_NAME = re.compile(
    r'NETCDF:(?P<path>"[^"]+"|..[^:"]*)(?::/?(?P<variable>[^:"]+))?'
)

#: What `globe_curvilinear` says about anything it cannot draw.
_NEEDS_A_CURVED_GRID = (
    "globe_curvilinear() needs 2-D lon2d, lat2d and field of one shape, or one variable on a curved grid; "
    "globe() draws a regular grid"
)


def _file_behind(data: Any) -> Any:
    """Return the NetCDF file, or the variable of one, that a plain raster was read from.

    A NetCDF file opened by its path is a plain raster, which has forgotten where each cell is. The file knows.

    Args:
        data: What a layer draws.

    Returns:
        The file or the variable. `None` for data that does not come from a NetCDF file.
    """
    if isinstance(data, _any_netcdf_type()):
        return data
    if getattr(data, "driver_type", None) != "netcdf":
        return None
    from pyramids.netcdf import NetCDF

    named = _NETCDF_NAME.fullmatch(data.file_name)
    file = NetCDF.read_file(named["path"].strip('"') if named else data.file_name)
    return file.get_variable(named["variable"]) if named and named["variable"] else file


def _curved_grid(data: Any) -> tuple[Any, np.ndarray, np.ndarray] | None:
    """Return the variable that is drawn from data on a curved grid, with the place of every cell.

    Each variable of a file has its own grid, so a whole file is asked through the variable that is drawn from it.

    Args:
        data: What a layer draws.

    Returns:
        The variable, the longitudes and the latitudes, the last two by row and column. `None` for a regular grid,
        whose rows and columns each have one coordinate, and for data that does not come from a NetCDF file.
    """
    variable = _file_behind(data)
    if variable is None:
        return None
    name = default_variable(variable)
    if name is not None:
        variable = variable.get_variable(name)
    # A variable without rows and columns comes back as a plain array, which has no grid to ask for.
    read = getattr(variable, "curvilinear_coords", None)
    places = None if read is None else read()
    return None if places is None else (variable, *places)


def _with_gaps(values: Any) -> np.ndarray:
    """Return numbers with a gap wherever they are masked.

    Args:
        values: An array, masked or not.
    """
    numbers = np.ma.asarray(values, dtype="float64")
    return np.asarray(numbers.filled(np.nan))


def _curved_surface(
    gv: Any, lon: np.ndarray, lat: np.ndarray, field: np.ndarray
) -> Any:
    """Return a curved grid as a surface on the globe, without its missing cells.

    Args:
        gv: The `geovista` package.
        lon: The longitude of each cell.
        lat: The latitude of each cell.
        field: The value of each cell.

    Returns:
        A `pyvista.PolyData` with one point per cell, and a square between every four neighbours that all have a
        value and a place. It has no squares when no such four exist.

    Raises:
        ValueError: when the coordinates are not degrees.
    """
    placed = (np.abs(lon) < _NO_PLACE) & (np.abs(lat) < _NO_PLACE)
    if np.any(np.abs(lon[placed]) > 360.0) or np.any(np.abs(lat[placed]) > 90.0):
        raise ValueError(
            "the 2-D coordinates of this grid are not longitudes and latitudes: they reach "
            f"{np.abs(lon[placed]).max():g} and {np.abs(lat[placed]).max():g}. Reproject them in pyramids first"
        )
    surface = gv.Transform.from_2d(
        np.where(placed, lon, 0.0), np.where(placed, lat, 0.0), data=field
    )
    missing = (~placed | np.isnan(field)).ravel()
    if missing.any():
        corners = np.asarray(surface.regular_faces)
        surface = surface.remove_cells(missing[corners].any(axis=1))
    return surface


def _name_crs(src: Source) -> str:
    """Name a source's CRS the way its owner spelled it, so the refusal quotes something recognisable.

    ``Source.crs`` may be an EPSG ``int``, an ``"EPSG:<code>"`` string or a proj4/WKT definition, so the code
    cannot simply be interpolated behind a hardcoded ``EPSG:`` prefix — that printed ``EPSG:EPSG:3857`` for
    the string spelling and ``EPSG:+proj=...`` for a definition.

    Args:
        src: The source whose CRS is being reported.

    Returns:
        ``"EPSG:<code>"`` when the CRS has an authority code, else the definition as given.
    """
    return f"EPSG:{src.epsg}" if src.epsg is not None else f"{src.crs!r}"


def _require_geographic(src: Source) -> None:
    """Raise unless ``src`` is a geographic lon/lat field, ready to drape on a sphere.

    Splits the two failure modes that used to be one coordinate-magnitude test: a source whose CRS pyramids
    can read is judged by that CRS (and a projected one is named by its code or definition), while a source
    with no CRS falls through to :func:`_check_geographic`, the only evidence left. The CRS is read by
    :func:`~digitalearth.base.crs.is_geographic`, which understands **every** spelling ``Source.crs`` may
    carry — a reader that understood only the ``int`` spelling called ``"EPSG:3857"`` "unknown" and let a
    Web-Mercator source through to the coordinate guard, which accepts small metre coordinates as lon/lat.

    Args:
        src: The extracted source about to be draped.

    Raises:
        ValueError: if the source carries a projected CRS, or carries none and its coordinates look projected.
    """
    geographic = is_geographic(src.crs)
    if geographic is True:
        return
    if geographic is False:
        raise ValueError(
            f"globe() expects geographic lon/lat data, but this source is in {_name_crs(src)}, a projected "
            "CRS. A pyramids Dataset is reprojected for you; a bare Source cannot be, so reproject it in "
            "pyramids first, e.g. dataset.spatial.to_crs(4326), then call globe()."
        )
    _check_geographic(
        np.asarray(src.x.values, dtype="float64"),
        np.asarray(src.y.values, dtype="float64"),
    )


def _require_geovista():
    """Import and return geovista, or raise a clear, actionable error when it is not installed.

    Returns:
        module: the imported ``geovista`` package.

    Raises:
        ImportError: when geovista is not installed, with the exact install command.
    """
    try:
        import geovista as gv
    except ImportError as exc:
        raise ImportError(
            "Scene3D.globe() needs the optional textured-globe dependency 'geovista'. "
            "Install it with:  pip install 'digitalearth[3d]'"
        ) from exc
    return gv


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


from digitalearth.base.spec import DEFAULT_BAND, LayerSpec, Selection  # noqa: E402
from digitalearth.three_d.core.layer import drawing_props  # noqa: E402
from digitalearth.three_d.core.placement import placement_props  # noqa: E402


class GlobeMixin(_MixinBase):
    """Adds :meth:`globe` — render a global lon/lat field on a textured sphere — to a :class:`Scene3D`.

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

    def _to_geographic_source(self, data: Any, *, band: int = DEFAULT_BAND) -> Source:
        """Reproject ``data`` to EPSG:4326 through pyramids and extract it as a lon/lat :class:`Source`.

        The globe's display-CRS choke point, mirroring the interactive tier's ``_to_display_source``: anything
        that exposes pyramids' ``to_crs`` and whose declared CRS
        (:func:`~digitalearth.base.crs.declared_crs`) is not already geographic is warped by
        :func:`digitalearth.base.crs.reproject` (i.e. ``Dataset.spatial.to_crs(4326)``, plus the shared
        :class:`~digitalearth.base.crs.OffLimbError` translation). **No reprojection is implemented here** — a
        CRS pyramids cannot read is left alone rather than guessed at, and validated by
        :func:`_require_geographic` instead.

        When the warp does run, the CRS it warped to is passed to ``get_source(..., crs=...)`` rather than
        re-derived from the result: the extracted source is then the globe's CRS by construction, which is
        exactly the contract :attr:`digitalearth.base.sources.Source.crs` states.

        Args:
            data: A pyramids ``Dataset`` (or anything :func:`~digitalearth.base.sources.get_source` accepts),
                or an already-built :class:`~digitalearth.base.sources.Source` (which cannot be reprojected,
                and so must already be geographic).
            band: 1-based band index to read.

        Returns:
            Source: the lon/lat view of ``data``.

        Raises:
            ValueError: if the result is not geographic — see :func:`_require_geographic`.
        """
        warped = False
        if (
            not isinstance(data, Source)
            and supports(data, "to_crs")
            and is_geographic(declared_crs(data)) is False
        ):
            data = reproject(data, GEOGRAPHIC_EPSG)
            warped = True
        if isinstance(data, Source):
            src = data
        else:
            # Name the CRS we warped to rather than re-deriving it from the warped dataset: this is the
            # caller the ``crs=`` contract is written for (a warp's own CRS is the one the coordinates are
            # in, and pyramids cannot always report a code for it).
            src = get_source(data, band=band, crs=GEOGRAPHIC_EPSG if warped else None)
        _require_geographic(src)
        return src

    def globe(
        self,
        data: Any,
        *,
        name: Any = None,
        band: int = DEFAULT_BAND,
        cmap: str | None = None,
        region: Any = None,
        imagery: Any = None,
        coastlines: bool = True,
        coastline_resolution: str = "110m",
        coastline_color: str = "black",
        offset: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Drape a global field onto a 3-D sphere and register it as a layer.

        Projected input is **reprojected, not refused**: a pyramids `Dataset` in any CRS is warped to
        EPSG:4326 through pyramids (`Dataset.spatial.to_crs`) on the way in, exactly as the static, interactive and
        web tiers do. Only input that cannot be reprojected — a bare
        :class:`~digitalearth.base.sources.Source` or raw array carrying a projected CRS or none at all — is
        rejected, with an error naming what is wrong.

        A globe draws in EPSG:4326, and declares that as the scene's display CRS when the scene has none.

        A NetCDF variable on a **curved grid**, which holds one longitude and one latitude for every cell, is
        drawn where those say, and its missing cells are left out. Give the variable, the file or its path: a
        :class:`~digitalearth.base.sources.Source` has only one coordinate per row and column, and a result such as
        `variable - 1` no longer holds the coordinates. For a result, :meth:`globe_curvilinear` takes the
        coordinates of the variable beside it.

        **The sphere spans the cell centres, not the cell edges**, as `terrain` does: geovista places one
        vertex per lon/lat pair, so a global field is drawn half a cell inside its own extent at each pole and
        meridian (#301).

        Args:
            data: A pyramids `Dataset` (or anything :func:`~digitalearth.base.sources.get_source` accepts), or an
                already-built :class:`~digitalearth.base.sources.Source` whose x/y are longitude/latitude and whose
                z is the field to drape.
            band: 1-based band index to read.
            cmap: Colormap for the draped field. `None` (the default) resolves it from the variable through
                :func:`~digitalearth.base.autostyle.auto_style` — the same lookup the other three tiers use, so
                a field is drawn in the same colours whichever tier renders it.
            region: Clip the draped field to a geodesic region before it is drawn. A great-circle bounding box
                `(lons, lats)` (two equal-length sequences of corner lon/lat), a longitudinal wedge
                `("wedge", lon1, lon2)`, or a named cubed-sphere panel `("panel", name)` such as
                `("panel", "asia")` (one of africa/americas/antarctic/arctic/asia/pacific) — via
                :mod:`geovista.geodesic`. `None` (default) draws the whole
                sphere. A spec that is none of these is refused, naming `region`.
            imagery: Drape base imagery on a sphere *under* the field. Either a geovista texture name —
                `"natural_earth_1"`, `"natural_earth_hypsometric"`, `"blue_marble"` or `"checkerboard"`
                (downloaded from geovista-data on first use and cached) — or a ready `pyvista.Texture` to use
                as-is (no download). `None` (default) draws no base. An unknown name is refused, naming the
                valid set.
            coastlines: Overlay Natural-Earth coastlines on the globe.
            coastline_resolution: Coastline detail (`"110m"`, `"50m"`, `"10m"`).
            coastline_color: Colour of the coastline lines.
            offset: How far above the globe to draw it, in radii, which stacks several levels of an atmosphere
                or an ocean over one another. `None` is on the surface.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh` for the field sphere.

        Returns:
            The registered :class:`pyvista.Actor` for the field sphere, or `None` when every cell of a curved
            grid is missing (see `strict`).

        Raises:
            ImportError: if the optional `geovista` dependency is not installed.
            ValueError: if `data` cannot be reprojected and is not geographic — a `Source` in a projected
                CRS, or one with no CRS whose coordinates are not lon/lat — or if the scene is already drawn in
                a CRS other than EPSG:4326.
            OffLimbError: if every cell of a curved grid is missing and the scene is `strict`; otherwise nothing
                is drawn, not even the coastlines, with a warning.

        Examples:
            - Drape a cosine-of-latitude field on a globe with coastlines (needs the `3d` extra / geovista):
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> from digitalearth.base.sources import get_source
                >>> lon = np.linspace(-180, 180, 37)
                >>> lat = np.linspace(-90, 90, 19)
                >>> field = np.add.outer(np.cos(np.deg2rad(lat)), np.zeros(len(lon)))
                >>> scene = Scene3D(off_screen=True)
                >>> actor = scene.globe(get_source(field, x=lon, y=lat), coastlines=False)
                >>> len(scene.layers)
                1
                >>> scene.close()

                ```
        """
        if isinstance(imagery, str) and imagery not in _GLOBE_TEXTURES:
            raise ValueError(
                f"globe() imagery={imagery!r} is not a geovista texture; choose one of "
                f"{sorted(_GLOBE_TEXTURES)}, or pass a ready pyvista.Texture"
            )
        actor = self._add_described_layer(
            kind="raster",
            data=data,
            name=name,
            selection=Selection(band=(band,)),
            cmap=cmap,
            region=region,
            **placement_props(False, offset),
            **kwargs,
        )
        if actor is None:
            return None
        if imagery is not None:
            # A base-imagery underlay is its own layer, drawn just inside the field sphere so the field reads
            # over it — the same two-layer shape `coastlines` uses. Added after the field so a field-validation
            # failure does not leave an orphan backdrop; the 0.999-radius scaling keeps it behind regardless of
            # draw order.
            self._add_described_layer(kind="globe_base", imagery=imagery)
        if coastlines:
            self._add_described_layer(
                kind="coastlines",
                resolution=coastline_resolution,
                color=coastline_color,
            )
        return actor

    def geodesic_line(
        self,
        lons: Any,
        lats: Any,
        *,
        name: Any = None,
        close: bool = False,
        npts: int | None = None,
        color: Any = "black",
        offset: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Draw a great-circle (geodesic) polyline on the globe sphere and register it as a layer.

        The curved counterpart of a flat reference line: :func:`geovista.geodesic.line` densifies the shortest
        great-circle path through the given ``(lon, lat)`` vertices and returns a ``pyvista.PolyData`` added on
        the scene's plain plotter (no ``GeoPlotter``). Draws on an EPSG:4326 sphere, adopting that as the
        scene's display CRS when the scene has none — so it composes with a :meth:`globe`.

        Args:
            lons: Longitudes of the line's vertices (degrees), any shape matching ``lats``.
            lats: Latitudes of the line's vertices (degrees), the same shape as ``lons``.
            name: The layer's name; ``None`` numbers it by kind.
            close: Join the final vertex back to the first, framing a closed region.
            npts: How many points each great-circle segment is sampled into; ``None`` uses geovista's default.
            color: Line colour — any PyVista colour.
            offset: How far above the globe to draw it, in radii, which stacks several levels of an atmosphere
                or an ocean over one another. `None` is on the surface.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered actor for the line.

        Raises:
            ValueError: when ``lons`` and ``lats`` are not the same shape.
            ImportError: when the optional ``geovista`` dependency is not installed.

        Examples:
            - Draw a great circle from the equator to (40, 40) (needs the ``3d`` extra / geovista):
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.geodesic_line([0, 40], [0, 40], name="gc")
                >>> scene.get_layer("gc").kind
                'geodesic_line'
                >>> scene.close()

                ```
        """
        lons_a = np.asarray(lons, dtype="float64")
        lats_a = np.asarray(lats, dtype="float64")
        if lons_a.shape != lats_a.shape:
            raise ValueError(
                f"geodesic_line() needs lons and lats of the same shape, got {lons_a.shape} and "
                f"{lats_a.shape}"
            )
        return self._add_described_layer(
            kind="geodesic_line",
            name=name,
            lons=lons_a,
            lats=lats_a,
            close=bool(close),
            npts=npts,
            color=color,
            **placement_props(False, offset),
            **kwargs,
        )

    def globe_points(
        self,
        lons: Any,
        lats: Any,
        *,
        name: Any = None,
        values: Any = None,
        cmap: str | None = None,
        offset: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Drape point markers on the globe sphere and register them as a layer.

        The sphere analogue of the flat point layers: :func:`geovista.Transform.from_points` places one vertex
        per ``(lon, lat)`` on a WGS84 sphere and returns a ``pyvista.PolyData`` added on the scene's plain
        plotter (no ``GeoPlotter``). An optional per-point ``values`` array colours the markers. Draws on an
        EPSG:4326 sphere, adopting that as the scene's display CRS when the scene has none.

        Args:
            lons: Longitudes of the markers (degrees), any shape matching ``lats``.
            lats: Latitudes of the markers (degrees), the same shape as ``lons``.
            name: The layer's name; ``None`` numbers it by kind.
            values: One value per point to colour the markers by; ``None`` draws plain markers.
            cmap: Colormap for ``values``; ignored when ``values`` is ``None``.
            offset: How far above the globe to draw it, in radii, which stacks several levels of an atmosphere
                or an ocean over one another. `None` is on the surface.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh` (e.g. ``point_size``, ``color``).

        Returns:
            The registered actor for the markers.

        Raises:
            ValueError: when ``lons`` and ``lats`` are not the same shape.
            ImportError: when the optional ``geovista`` dependency is not installed.

        Examples:
            - Drape four markers on the globe (needs the ``3d`` extra / geovista):
                ```python
                >>> from digitalearth.three_d import Scene3D
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.globe_points([-20, 0, 30, 60], [10, 40, -15, 50], name="pts")
                >>> scene.get_layer("pts").kind
                'globe_points'
                >>> scene.close()

                ```
        """
        lons_a = np.asarray(lons, dtype="float64")
        lats_a = np.asarray(lats, dtype="float64")
        if lons_a.shape != lats_a.shape:
            raise ValueError(
                f"globe_points() needs lons and lats of the same shape, got {lons_a.shape} and "
                f"{lats_a.shape}"
            )
        return self._add_described_layer(
            kind="globe_points",
            name=name,
            lons=lons_a,
            lats=lats_a,
            values=None if values is None else np.asarray(values, dtype="float64"),
            cmap=cmap,
            **placement_props(False, offset),
            **kwargs,
        )

    def globe_mesh(
        self,
        mesh: Any,
        *,
        name: Any = None,
        values: Any = None,
        source_crs: Any = None,
        cmap: str | None = None,
        offset: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Drape an unstructured UGRID mesh on the globe sphere and register it as a layer.

        The unstructured counterpart of :meth:`globe`: a pyramids UGRID ``Mesh2d`` (nodes + fan-triangle
        connectivity) is wrapped onto a WGS84 sphere with :func:`geovista.Transform.from_unstructured`. The
        node coordinates are reprojected to EPSG:4326 through pyramids when the mesh carries a projected CRS;
        geovista consumes the resulting numpy arrays. Drawn as the ``globe_mesh`` kind on the plain plotter
        (no ``GeoPlotter``).

        Args:
            mesh: A pyramids ``Mesh2d`` — anything exposing ``node_x`` / ``node_y`` / ``fan_triangles`` and an
                optional ``crs``, as :meth:`~digitalearth.three_d.builders.mesh.MeshMixin.trimesh` takes.
            name: The layer's name; ``None`` numbers it by kind.
            values: One value per node (or per fan-triangle) to colour the surface by; ``None`` draws it flat.
            source_crs: The CRS the mesh's nodes are in, so they reproject to EPSG:4326. A ``MeshDataset``
                carries its CRS on the wrapper, not on the bare ``Mesh2d``, so pass it here — the same way
                :meth:`~digitalearth.three_d.builders.mesh.MeshMixin.trimesh` takes ``source_crs``. ``None``
                falls back to the mesh's own ``crs`` and, failing that, treats the nodes as already lon/lat.
            cmap: Colormap for ``values``; ignored when ``values`` is ``None``.
            offset: How far above the globe to draw it, in radii, which stacks several levels of an atmosphere
                or an ocean over one another. `None` is on the surface.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered actor for the draped mesh.

        Raises:
            ImportError: when the optional ``geovista`` dependency is not installed.
        """
        return self._add_described_layer(
            kind="globe_mesh",
            data=mesh,
            name=name,
            construction="unstructured",
            values=None if values is None else np.asarray(values, dtype="float64"),
            source_crs=source_crs,
            cmap=cmap,
            **placement_props(False, offset),
            **kwargs,
        )

    def globe_curvilinear(
        self,
        lon2d: Any,
        lat2d: Any = None,
        field: Any = None,
        *,
        name: Any = None,
        band: int = DEFAULT_BAND,
        cmap: str | None = None,
        offset: float | None = None,
        **kwargs: Any,
    ) -> Any:
        """Drape a curvilinear (2-D coordinate) grid on the globe sphere and register it as a layer.

        For model grids whose longitude and latitude are themselves 2-D arrays (rotated-pole, ORCA tripolar,
        …): :func:`geovista.Transform.from_2d` wraps them onto a WGS84 sphere. Give the three arrays, or a
        pyramids NetCDF variable alone, which holds the coordinates of its cells. Drawn as the `globe_mesh` kind
        on the plain plotter (no `GeoPlotter`).

        A cell is left out when its value is missing or masked, or when its coordinates are: files mark those with
        a gap or a very large number.

        Args:
            lon2d: 2-D array of longitudes (degrees), one per cell; or the variable, without `lat2d` and `field`.
            lat2d: 2-D array of latitudes (degrees), the same shape as `lon2d`.
            field: 2-D field to drape, the same shape as `lon2d` / `lat2d`.
            name: The layer's name; `None` numbers it by kind.
            band: Which step of a variable to draw, counted from 1. Three arrays have no steps.
            cmap: Colormap for the field. `None` takes the one that suits the variable, or `"viridis"` for arrays.
            offset: How far above the globe to draw it, in radii, which stacks several levels of an atmosphere
                or an ocean over one another. `None` is on the surface.
            **kwargs: Forwarded to :meth:`pyvista.Plotter.add_mesh`.

        Returns:
            The registered actor for the draped grid, or `None` when every cell is missing (see `strict`).

        Raises:
            ValueError: when `lon2d` / `lat2d` / `field` are not 2-D arrays of one shape, or not degrees, and for
                a variable on a regular grid, which :meth:`globe` draws.
            ImportError: when the optional `geovista` dependency is not installed.
            OffLimbError: when every cell is missing and the scene is `strict`.

        Examples:
            - Twelve cells of a grid that is turned against the parallels:
                ```python
                >>> import numpy as np
                >>> from digitalearth.three_d import Scene3D
                >>> column, row = np.meshgrid(np.arange(4.0), np.arange(3.0))
                >>> scene = Scene3D(off_screen=True)
                >>> _ = scene.globe_curvilinear(5 * column + row, 50 + column - 4 * row, row, name="cells")
                >>> scene.mesh_of("cells").n_points, scene.mesh_of("cells").n_cells
                (12, 6)
                >>> scene.close()

                ```

        See Also:
            globe: Draws a variable on a regular or a curved grid, with coastlines.
        """
        if lat2d is None and field is None:
            curved = _curved_grid(lon2d)
            if curved is None:
                raise ValueError(_NEEDS_A_CURVED_GRID)
            variable, lon2d, lat2d = curved
            source = get_source(variable, band=band)
            cmap = self._auto_cmap(source, cmap)
            field = source.z.values
        lon_a, lat_a, field_a = map(_with_gaps, (lon2d, lat2d, field))
        if lon_a.ndim != 2 or not (lon_a.shape == lat_a.shape == field_a.shape):
            raise ValueError(
                f"{_NEEDS_A_CURVED_GRID}. The shapes are {lon_a.shape}, {lat_a.shape}, {field_a.shape}"
            )
        return self._add_described_layer(
            kind="globe_mesh",
            name=name,
            construction="curvilinear",
            lon2d=lon_a,
            lat2d=lat_a,
            field=field_a,
            cmap=cmap,
            **placement_props(False, offset),
            **kwargs,
        )


def _raised(mesh: Any, layer: LayerSpec) -> Any:
    """Return a mesh on the globe moved out to the height its layer asks for.

    Args:
        mesh: The mesh, on a globe of radius 1.
        layer: The layer, whose props may hold an `offset` in radii.
    """
    offset = layer.symbology.props.get("offset")
    if offset:
        mesh.points *= 1.0 + float(offset)
    return mesh


def draw_globe(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Drape the field a globe layer describes onto a sphere.

    Args:
        scene: The scene being drawn into. A globe draws in EPSG:4326 and declares it as the scene's CRS.
        data: The layer's source object: a global raster.
        layer: The layer's description, whose selection names the band and whose props carry the colormap.

    Returns:
        The `(mesh, actor)` pair.

    Raises:
        ImportError: when geovista is not installed.
        ValueError: when the scene is already drawn in another CRS, or the data cannot be made geographic.
        OffLimbError: when every cell of a curved grid is missing and the scene is `strict`.
    """
    gv = _require_geovista()
    if scene.display_crs is None:
        scene.display_crs = GEOGRAPHIC_EPSG
    elif not same_crs(scene.display_crs, GEOGRAPHIC_EPSG):
        # geovista wraps lon/lat onto a sphere; the scene's other layers would be flat in another CRS.
        raise ValueError(
            f"globe() draws in EPSG:{GEOGRAPHIC_EPSG}, but this scene is drawn in {scene.display_crs!r}; "
            "draw the globe in its own Scene3D"
        )
    props = drawing_props(layer.symbology.props)
    cmap = props.pop("cmap", None)
    region = props.pop("region", None)
    band = layer.selection.band[0] if layer.selection.band else 1
    curved = _curved_grid(data)
    if curved is None:
        src = scene._to_geographic_source(data, band=band)
        lon = np.asarray(src.x.values, dtype="float64")
        lat = np.asarray(src.y.values, dtype="float64")
        field = np.asarray(src.z.values, dtype="float64")
        mesh = gv.Transform.from_1d(lon, lat, data=field)
    else:
        # The file says where each cell is, so there is nothing to reproject.
        variable, lon, lat = curved
        src = get_source(variable, band=band)
        mesh = _curved_surface(gv, lon, lat, np.asarray(src.z.values, dtype="float64"))
        if not mesh.n_cells:
            scene._skip_empty("globe", "every cell of the grid is missing")
            return None
    if region is not None:
        # Keep only the cells inside the geodesic region (great-circle bbox / wedge / cubed-sphere panel). A pure
        # PolyData op on the existing plain plotter — no GeoPlotter — so the clipped sphere draws like any mesh.
        mesh = _geodesic_region(region).enclosed(mesh)
    mesh = _raised(mesh, layer)
    # Colour by whatever scalar geovista set active, so the binding tracks geovista rather than a hardcoded
    # array name; fall back to the documented constant only if no active scalar is present.
    scalars = mesh.active_scalars_name or _GEOVISTA_DATA
    return mesh, scene.plotter.add_mesh(
        mesh, scalars=scalars, cmap=scene._auto_cmap(src, cmap), **props
    )


def _geodesic_region(spec: Any) -> Any:
    """Build a :class:`geovista.geodesic.BBox` from a region spec (GV4).

    Args:
        spec: A great-circle bounding box ``(lons, lats)`` (two equal-length corner sequences), a longitudinal
            wedge ``("wedge", lon1, lon2)``, or a named cubed-sphere panel ``("panel", name)``.

    Returns:
        A ``geovista.geodesic.BBox`` whose ``enclosed`` method clips a globe mesh to the region.

    Raises:
        ValueError: when ``spec`` is not one of the three accepted region shapes.
    """
    from geovista import geodesic

    bad = ValueError(
        f"globe() region={spec!r} is not a ('wedge', lon1, lon2), ('panel', name), or (lons, lats) spec"
    )
    if not isinstance(spec, (tuple, list)) or len(spec) < 2:
        raise bad
    if isinstance(spec[0], str):
        if spec[0] == "wedge" and len(spec) == 3:
            return geodesic.wedge(float(spec[1]), float(spec[2]))
        if spec[0] == "panel" and len(spec) == 2:
            return geodesic.panel(spec[1])
        raise bad
    if len(spec) != 2:
        raise bad
    lons, lats = spec
    return geodesic.BBox(
        np.asarray(lons, dtype="float64"), np.asarray(lats, dtype="float64")
    )


def draw_coastlines(scene: Any, _data: Any, layer: LayerSpec) -> Any:
    """Draw the coastlines a globe asked for.

    Args:
        scene: The scene being drawn into.
        _data: The source slot every drawer takes, unread here — coastlines are geometry geovista holds
            rather than anything a layer points at.
        layer: The layer's description, whose props carry the resolution and the colour.

    Returns:
        The `(mesh, actor)` pair.

    Raises:
        ImportError: when geovista is not installed.
    """
    _require_geovista()
    from geovista.geometry import coastlines as _load_coastlines

    props = drawing_props(layer.symbology.props)
    mesh = _load_coastlines(props.pop("resolution", "110m"))
    return mesh, scene.plotter.add_mesh(mesh, **props)


def draw_geodesic_line(scene: Any, _data: Any, layer: LayerSpec) -> Any:
    """Draw the great-circle line a `geodesic_line` layer describes (GV5).

    Reads the vertices off the layer's props (a geodesic line draws from no figure source — its ``lons``/``lats``
    are recorded, like a UGRID ``trimesh``'s rings), densifies the great-circle path with
    :func:`geovista.geodesic.line`, and adds the resulting ``pyvista.PolyData`` on the scene's plain plotter.
    Draws on an EPSG:4326 sphere, adopting that CRS when the scene has none.

    Args:
        scene: The scene being drawn into. A geodesic line draws in EPSG:4326 and declares it when the scene has
            no CRS yet.
        _data: Unused — a geodesic line has no feature source; its vertices are on the layer.
        layer: The layer's description, whose props carry ``lons`` / ``lats`` / ``close`` / ``npts`` / colour.

    Returns:
        The `(mesh, actor)` pair.

    Raises:
        ImportError: when geovista is not installed.
        ValueError: when the scene is already drawn in a CRS other than EPSG:4326.
    """
    _require_geovista()
    from geovista.geodesic import line as _geodesic_line

    if scene.display_crs is None:
        scene.display_crs = GEOGRAPHIC_EPSG
    elif not same_crs(scene.display_crs, GEOGRAPHIC_EPSG):
        raise ValueError(
            f"geodesic_line() draws on an EPSG:{GEOGRAPHIC_EPSG} sphere, but this scene is drawn in "
            f"{scene.display_crs!r}; draw it in its own Scene3D"
        )
    props = drawing_props(layer.symbology.props)
    lons = np.asarray(props.pop("lons"), dtype="float64")
    lats = np.asarray(props.pop("lats"), dtype="float64")
    line_kwargs: dict[str, Any] = {"close": bool(props.pop("close", False))}
    npts = props.pop("npts", None)
    if npts is not None:
        line_kwargs["npts"] = int(npts)
    mesh = _raised(_geodesic_line(lons, lats, **line_kwargs), layer)
    return mesh, scene.plotter.add_mesh(mesh, **props)


def draw_globe_points(scene: Any, _data: Any, layer: LayerSpec) -> Any:
    """Draw the point markers a `globe_points` layer describes (GV6).

    Reads the marker ``lons``/``lats`` (and optional ``values``) off the layer's props, places them on a WGS84
    sphere with :func:`geovista.Transform.from_points`, and adds the ``pyvista.PolyData`` on the scene's plain
    plotter. Draws on an EPSG:4326 sphere, adopting that CRS when the scene has none.

    Args:
        scene: The scene being drawn into. Markers draw in EPSG:4326 and declare it when the scene has no CRS.
        _data: Unused — markers have no feature source; their coordinates are on the layer.
        layer: The layer's description, whose props carry ``lons`` / ``lats`` / ``values`` / colormap.

    Returns:
        The `(mesh, actor)` pair.

    Raises:
        ImportError: when geovista is not installed.
        ValueError: when the scene is already drawn in a CRS other than EPSG:4326.
    """
    gv = _require_geovista()
    if scene.display_crs is None:
        scene.display_crs = GEOGRAPHIC_EPSG
    elif not same_crs(scene.display_crs, GEOGRAPHIC_EPSG):
        raise ValueError(
            f"globe_points() draws on an EPSG:{GEOGRAPHIC_EPSG} sphere, but this scene is drawn in "
            f"{scene.display_crs!r}; draw it in its own Scene3D"
        )
    props = drawing_props(layer.symbology.props)
    lons = np.asarray(props.pop("lons"), dtype="float64")
    lats = np.asarray(props.pop("lats"), dtype="float64")
    values = props.pop("values", None)
    cmap = props.pop("cmap", None)
    data = None if values is None else np.asarray(values, dtype="float64")
    mesh = _raised(gv.Transform.from_points(lons, lats, data=data), layer)
    if data is None:
        return mesh, scene.plotter.add_mesh(mesh, **props)
    scalars = mesh.active_scalars_name or _GEOVISTA_DATA
    return mesh, scene.plotter.add_mesh(
        mesh, scalars=scalars, cmap=cmap or "viridis", **props
    )


def draw_globe_base(scene: Any, _data: Any, layer: LayerSpec) -> Any:
    """Drape base imagery on a sphere under the field (GV2).

    Builds a global sphere with :func:`geovista.Transform.from_1d`, gives it texture coordinates computed from
    its own geometry (``lon``/``lat`` recovered from the cartesian points → equirectangular ``u``/``v``), drops
    it just inside the unit field sphere so the field reads over it, and drapes the texture. The texture is a
    geovista function resolved by name (downloaded + cached on first use) or a ready ``pyvista.Texture`` passed
    straight through — the latter is what keeps this network-free in tests. No ``GeoPlotter`` is used.

    Args:
        scene: The scene being drawn into. Draws in EPSG:4326, adopting it when the scene has no CRS.
        _data: Unused — the base sphere is synthetic, with no feature source.
        layer: The layer's description, whose props carry ``imagery`` (a texture name or a ``pyvista.Texture``).

    Returns:
        The `(mesh, actor)` pair.

    Raises:
        ImportError: when geovista is not installed.
        ValueError: when the scene is already drawn in a CRS other than EPSG:4326.
    """
    gv = _require_geovista()
    if scene.display_crs is None:
        scene.display_crs = GEOGRAPHIC_EPSG
    elif not same_crs(scene.display_crs, GEOGRAPHIC_EPSG):
        raise ValueError(
            f"globe(imagery=) draws on an EPSG:{GEOGRAPHIC_EPSG} sphere, but this scene is drawn in "
            f"{scene.display_crs!r}; draw it in its own Scene3D"
        )
    props = drawing_props(layer.symbology.props)
    imagery = props.pop("imagery")
    texture = getattr(gv, imagery)() if isinstance(imagery, str) else imagery
    base_lon = np.linspace(-180.0, 180.0, 181)
    base_lat = np.linspace(-90.0, 90.0, 91)
    sphere = gv.Transform.from_1d(base_lon, base_lat)
    # Drop the backdrop just inside the unit field sphere so the data layer composites in front of it.
    sphere.points *= 0.999
    pts = np.asarray(sphere.points, dtype="float64")
    radius = np.linalg.norm(pts, axis=1)
    lon = np.degrees(np.arctan2(pts[:, 1], pts[:, 0]))
    lat = np.degrees(np.arcsin(np.clip(pts[:, 2] / radius, -1.0, 1.0)))
    sphere.active_texture_coordinates = np.column_stack(
        [(lon + 180.0) / 360.0, (lat + 90.0) / 180.0]
    ).astype("float32")
    return sphere, scene.plotter.add_mesh(sphere, texture=texture, **props)


def _mesh_lonlat(mesh: Any, source_crs: Any = None) -> tuple[np.ndarray, np.ndarray]:
    """Return a UGRID mesh's node coordinates as lon/lat, reprojecting through pyramids when projected (GV1).

    Args:
        mesh: A pyramids ``Mesh2d`` with ``node_x`` / ``node_y`` and an optional ``crs``.
        source_crs: The CRS the nodes are in — a ``MeshDataset`` carries it on the wrapper, not the bare
            ``Mesh2d``, so the caller passes it; ``None`` falls back to ``mesh.crs``.

    Returns:
        The ``(lon, lat)`` node coordinate arrays in EPSG:4326. A mesh whose CRS is already geographic (or
        absent) is used as-is; a projected one is reprojected to 4326 through pyramids.
    """
    x = np.asarray(mesh.node_x, dtype="float64")
    y = np.asarray(mesh.node_y, dtype="float64")
    crs = source_crs if source_crs is not None else getattr(mesh, "crs", None)
    if crs is not None and is_geographic(crs) is False:
        from pyramids.base.crs import reproject_coordinates

        xs, ys = reproject_coordinates(
            list(x), list(y), from_crs=crs, to_crs=GEOGRAPHIC_EPSG
        )
        return np.asarray(xs, dtype="float64"), np.asarray(ys, dtype="float64")
    return x, y


def draw_globe_mesh(scene: Any, data: Any, layer: LayerSpec) -> Any:
    """Drape the UGRID or curvilinear grid a `globe_mesh` layer describes onto the sphere (GV1/GV3).

    Dispatches on the layer's `construction` prop: `"unstructured"` wraps a pyramids `Mesh2d` (reprojected
    to EPSG:4326) with :func:`geovista.Transform.from_unstructured` using its fan-triangle connectivity;
    `"curvilinear"` wraps explicit 2-D `lon2d` / `lat2d` / `field` arrays with
    :func:`geovista.Transform.from_2d`. Both return a plain `pyvista.PolyData` added on the scene's plain
    plotter. Draws in EPSG:4326, adopting it when the scene has no CRS.

    Args:
        scene: The scene being drawn into. Adopts EPSG:4326 when it has no CRS.
        data: For the unstructured case, the pyramids `Mesh2d`; unused for the curvilinear case (its arrays
            are on the layer).
        layer: The layer's description, whose props carry `construction` and the geometry/field/colormap.

    Returns:
        The `(mesh, actor)` pair.

    Raises:
        ImportError: when geovista is not installed.
        ValueError: when the scene is already drawn in a CRS other than EPSG:4326.
    """
    gv = _require_geovista()
    if scene.display_crs is None:
        scene.display_crs = GEOGRAPHIC_EPSG
    elif not same_crs(scene.display_crs, GEOGRAPHIC_EPSG):
        raise ValueError(
            f"globe_mesh draws on an EPSG:{GEOGRAPHIC_EPSG} sphere, but this scene is drawn in "
            f"{scene.display_crs!r}; draw it in its own Scene3D"
        )
    props = drawing_props(layer.symbology.props)
    construction = props.pop("construction")
    cmap = props.pop("cmap", None)
    if construction == "curvilinear":
        lon2d = np.asarray(props.pop("lon2d"), dtype="float64")
        lat2d = np.asarray(props.pop("lat2d"), dtype="float64")
        field = np.asarray(props.pop("field"), dtype="float64")
        mesh = _curved_surface(gv, lon2d, lat2d, field)
        if not mesh.n_cells:
            scene._skip_empty("globe_curvilinear", "every cell of the grid is missing")
            return None
    else:
        values = props.pop("values", None)
        lon, lat = _mesh_lonlat(data, props.pop("source_crs", None))
        mesh = gv.Transform.from_unstructured(
            lon,
            lat,
            connectivity=np.asarray(data.fan_triangles),
            data=None if values is None else np.asarray(values, dtype="float64"),
        )
    mesh = _raised(mesh, layer)
    scalars = mesh.active_scalars_name
    if scalars is None:
        return mesh, scene.plotter.add_mesh(mesh, **props)
    return mesh, scene.plotter.add_mesh(
        mesh, scalars=scalars, cmap=cmap or "viridis", **props
    )
