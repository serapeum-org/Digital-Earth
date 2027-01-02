"""Tiny CRS helpers — the code/definition lookups, the geographic test, and the "nothing landed" signal.

All of them are engine-neutral: the lookups read a CRS off whatever pyramids hands over, the geographic
test and the authority-code read ask **pyramids** to interpret it (never coordinate magnitudes, never
string parsing here), and the reprojection guard reads what the warp produced. Every backend warps to a
display CRS, so every backend can hit the same questions, and they answer them the same way.

The "nothing landed" signal has to be raised from two different readings, because the two data families
fail differently: a raster warp *raises* (GDAL refuses to bound an output), while a vector warp *succeeds*
and hands back non-finite coordinates. :func:`reproject` covers both, so :class:`OffLimbError` means the
same thing whichever kind of layer a backend was drawing.
"""

import re
from collections.abc import Callable
from functools import wraps
from typing import Any

import numpy as np
from pyramids.base.crs import crs_from_user_input

from digitalearth.base.engines import engine_holder

__all__ = [
    "OffLimbError",
    "authority_code",
    "declared_crs",
    "is_geographic",
    "reproject",
    "skips_off_limb",
    "source_epsg",
    "warp_tile_image_to_crs",
]


def source_epsg(features: Any, default: int | None = None) -> int | None:
    """Best-effort EPSG code of a ``FeatureCollection`` / ``GeoDataFrame``.

    Prefers the pyramids ``.epsg`` attribute, falls back to deriving a code from ``.crs`` (``crs.to_epsg()``),
    and finally returns ``default`` when neither yields a code.

    Args:
        features: A pyramids ``FeatureCollection`` or a geopandas ``GeoDataFrame``/``GeoSeries``.
        default: Value returned when no EPSG code can be resolved (e.g. ``None`` for "unknown", or ``4326``
            to assume lon/lat).

    Returns:
        The resolved EPSG integer, or ``default`` when none is available.
    """
    epsg = getattr(features, "epsg", None)
    if epsg is not None:
        return epsg
    crs = getattr(features, "crs", None)
    if crs is not None:
        code = crs.to_epsg()
        if code is not None:
            return code
    return default


def declared_crs(data: Any) -> Any:
    """The CRS an input says its coordinates are in: its EPSG code, else its projection definition.

    The reader behind :attr:`~digitalearth.base.sources.Source.crs` when no caller names one. pyramids
    reports ``epsg is None`` for a projection carrying no authority code — exactly what a warp into an
    orthographic display CRS produces — so falling back to the definition keeps the answer able to say
    where the coordinates live instead of claiming the CRS is unknown.

    Args:
        data: A pyramids ``Dataset``/``NetCDF`` (duck-typed by ``epsg`` / ``crs``).

    Returns:
        The EPSG integer, the projection definition (WKT), or ``None`` when the input declares no CRS
        at all — the one case that genuinely means "unknown".

    Examples:
        - A coded raster answers with its code:
            ```python
            >>> from pyramids.dataset import Dataset
            >>> from digitalearth.base.crs import declared_crs
            >>> declared_crs(Dataset.read_file("examples/data/acc4000.tif"))
            32618

            ```
        - Anything declaring no CRS at all is unknown:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.crs import declared_crs
            >>> declared_crs(np.zeros((2, 2))) is None
            True

            ```
    """
    epsg = getattr(data, "epsg", None)
    if epsg is not None:
        return epsg
    return getattr(data, "crs", None) or None


def is_geographic(crs: Any) -> bool | None:
    """Whether ``crs`` is a geographic (lon/lat) CRS — in **every** spelling the ``Source`` contract allows.

    The CRS is interpreted by pyramids (``crs_from_user_input``), the GIS engine, so each of the forms
    :attr:`~digitalearth.base.sources.Source.crs` may carry reads the same way: an EPSG ``int``, an
    ``"EPSG:<code>"`` string in either case, a proj4 string, or a WKT definition. Nothing is inferred from
    coordinate magnitudes and nothing is parsed out of the string here — a reader that only understood the
    ``int`` spelling answered "unknown" for a projected CRS written ``"EPSG:3857"``, which let
    :meth:`digitalearth.three_d.builders.globe.GlobeMixin.globe` drape Web-Mercator metres on a sphere.

    An unreadable CRS is reported as "unknown" (``None``) rather than guessed at, so a caller can tell
    "definitely projected" apart from "no CRS to go on" and answer the two differently.

    Args:
        crs: A CRS in any form pyramids accepts, or ``None``/an unreadable value for "no CRS".

    Returns:
        ``True`` for a geographic CRS, ``False`` for a projected one, ``None`` when it cannot be resolved.

    Examples:
        - Every spelling of one code answers alike, and a projected CRS is known to be projected:
            ```python
            >>> from digitalearth.base.crs import is_geographic
            >>> is_geographic(4326), is_geographic("EPSG:4326"), is_geographic("epsg:4326")
            (True, True, True)
            >>> is_geographic(3857), is_geographic("EPSG:3857")
            (False, False)

            ```
        - A projection with no authority code is read from its definition rather than refused:
            ```python
            >>> from digitalearth.base.crs import is_geographic
            >>> is_geographic("+proj=ortho +lat_0=53 +lon_0=4")
            False
            >>> is_geographic("+proj=longlat +datum=WGS84 +no_defs")
            True

            ```
        - Anything that is not a readable CRS is "unknown", never "projected":
            ```python
            >>> from digitalearth.base.crs import is_geographic
            >>> is_geographic(None) is None, is_geographic("not-a-crs") is None
            (True, True)

            ```

    See Also:
        declared_crs: what to feed this for a pyramids input that has not been warped by the caller.
    """
    if crs is None or isinstance(crs, bool):
        return None
    try:
        return bool(crs_from_user_input(crs).is_geographic)
    # Any CRS-resolution failure means "unknown", never "projected".
    except Exception:  # noqa: BLE001
        return None


def authority_code(crs: Any) -> int | None:
    """The EPSG code pyramids reads out of ``crs``, or ``None`` when the definition carries none.

    The companion of :func:`is_geographic` — the same "let pyramids interpret it" rule, asked of the
    narrower question. A CRS written out in full still names its authority (WKT ends on an
    ``AUTHORITY["EPSG", ...]`` / ``ID["EPSG", ...]`` block), so a reader that only matched the
    ``"EPSG:<code>"`` spelling answered "no code" for a CRS that plainly has one.

    Args:
        crs: A CRS in any form pyramids accepts, or ``None``/an unreadable value.

    Returns:
        The EPSG integer, or ``None`` when the CRS is unreadable or genuinely carries no authority code.

    Examples:
        - A definition is read down to its authority block, whichever spelling it is written in:
            ```python
            >>> from pyramids.base.crs import crs_from_user_input
            >>> from digitalearth.base.crs import authority_code
            >>> authority_code(crs_from_user_input(3857).to_wkt())
            3857

            ```
        - A projection that carries no code — and anything unreadable — answers ``None``:
            ```python
            >>> from digitalearth.base.crs import authority_code
            >>> authority_code("+proj=ortho +lat_0=53 +lon_0=4") is None
            True
            >>> authority_code("not-a-crs") is None
            True

            ```

    See Also:
        digitalearth.base.sources.Source.epsg: the reader this answers for a wrapped source.
    """
    try:
        return crs_from_user_input(crs).to_epsg()
    # Any CRS-resolution failure means "no code to name", never a guess.
    except Exception:  # noqa: BLE001
        return None


#: Half-extent, in metres, of EPSG:3857's valid "square world": ``R * pi`` with ``R = 6378137`` (the WGS84
#: semi-major axis Web Mercator is defined on). Latitudes ±85.0511287798° — the range every web-mapping
#: library (Leaflet, Mapbox GL, D3) clips to — reproject to exactly ±this value. A latitude past that (a
#: polygon edge sitting at a pole) reprojects to an extreme but finite number, which would otherwise blow out
#: a fit-to-data frame measured from the reprojected artists (#637).
WEB_MERCATOR_WORLD: float = 20037508.342789244

#: EPSG codes for the Web-Mercator family a tile basemap draws in — 3857 and the two historical aliases
#: :func:`authority_code` can actually return (``3785`` deprecated-EPSG, ``900913`` the OpenLayers code).
#: The common ESRI spelling ``ESRI:102100`` resolves through pyramids to ``3857`` and so is covered by that
#: entry; codes pyramids normalises away or cannot resolve to an EPSG number are left out rather than listed
#: as unreachable members.
_WEB_MERCATOR_CODES = frozenset({3857, 3785, 900913})


def is_web_mercator(crs: Any) -> bool:
    """Whether ``crs`` is a Web-Mercator-family CRS (the projection a tile basemap and ``basemap=True`` use).

    Read through pyramids' CRS reader (:func:`authority_code`), so every spelling of the code answers alike;
    an unreadable CRS, or one carrying no authority code, is not Web Mercator as far as this is concerned.

    Args:
        crs: A CRS in any form pyramids accepts, or ``None``/an unreadable value.

    Returns:
        ``True`` for EPSG:3857 (or an alias), ``False`` otherwise.

    Examples:
        - The one code in its spellings, and a geographic CRS which is not it:
            ```python
            >>> from digitalearth.base.crs import is_web_mercator
            >>> is_web_mercator(3857), is_web_mercator("EPSG:3857")
            (True, True)
            >>> is_web_mercator(4326), is_web_mercator(None)
            (False, False)

            ```
    """
    return authority_code(crs) in _WEB_MERCATOR_CODES


def clamp_bounds_to_web_mercator(
    xmin: float, ymin: float, xmax: float, ymax: float
) -> tuple[float, float, float, float]:
    """Clamp an extent to EPSG:3857's valid world square, so a past-the-pole edge cannot blow out a frame.

    Each edge is clipped **independently** into ``[-WEB_MERCATOR_WORLD, +WEB_MERCATOR_WORLD]``, so an extent
    already inside the world — any real region short of the poles — is returned unchanged, while only the
    extreme value a ±90° latitude reprojects to is pulled to the bound (#637). Clipping edge-by-edge keeps the
    rectangle in order: an extent sitting **wholly** past one pole (both y edges beyond the bound) collapses to
    a zero-height edge at the bound rather than inverting to ``ymin > ymax`` — the inversion that otherwise made
    :class:`~digitalearth.base.spec.bounds.Bounds` raise (review M1). The caller decides a Web-Mercator display
    CRS is in force (:func:`is_web_mercator`); this is pure arithmetic on numbers already in display metres and
    reprojects nothing.

    Args:
        xmin: West edge, in display metres.
        ymin: South edge, in display metres.
        xmax: East edge, in display metres.
        ymax: North edge, in display metres.

    Returns:
        The ``(xmin, ymin, xmax, ymax)`` extent with each edge clipped into the world square. The order is
        preserved: ``xmin <= xmax`` and ``ymin <= ymax`` whenever the input was in order.

    Examples:
        - A pole-blown south edge is pulled to the world bound; a normal north edge is left alone:
            ```python
            >>> from digitalearth.base.crs import clamp_bounds_to_web_mercator, WEB_MERCATOR_WORLD
            >>> xmin, ymin, xmax, ymax = clamp_bounds_to_web_mercator(-1e7, -2.4e8, 1e7, 1.1e6)
            >>> ymin == -WEB_MERCATOR_WORLD, round(ymax, 1)
            (True, 1100000.0)

            ```
        - An extent wholly past the south pole collapses to the bound in order, never inverted:
            ```python
            >>> _, ymin, _, ymax = clamp_bounds_to_web_mercator(-1e7, -3.0e8, 1e7, -2.5e8)
            >>> ymin == ymax == -WEB_MERCATOR_WORLD
            True

            ```
    """
    world = WEB_MERCATOR_WORLD

    def _clip(value: float) -> float:
        return max(-world, min(value, world))

    return (_clip(xmin), _clip(ymin), _clip(xmax), _clip(ymax))


#: GDAL's complaint when a warp cannot place the data in the target CRS. It fires as soon as too few
#: sample points survive to bound an output — its own threshold is ``failed > total - 10``, not all of
#: them — and by then it has already refused to compute those bounds. So *any* occurrence means there is
#: no output raster, whatever the counts say; a warp that does produce output never raises it, which is
#: why the counts are not read here.
_POINTS_FAILED = re.compile(r"Too many points \(\d+ out of \d+\) failed to transform")


class OffLimbError(RuntimeError):
    """The data lies outside the area the display CRS can represent.

    Raised in place of GDAL's opaque "Too many points ... failed to transform", which on an orthographic
    globe means the data sits behind the visible limb — and, for a vector layer, in place of the ``inf``
    coordinates a geopandas warp hands back instead of complaining at all. Layer methods treat it as "there
    is nothing to draw here" and render an empty frame; it is a distinct type so that a caller can tell it
    apart from a real projection failure.

    **It is also the one type a caller catches "this layer could not be drawn" by (#325).** Off-limb data is
    not the only way a layer ends up with nothing to draw: a custom layer's engine object can be absent, and
    a figure read back from a dict carries the layer's description without it. That case raises
    :class:`~digitalearth.base.custom.MissingObject`, which **derives from this class**, so one
    ``except OffLimbError`` covers every tier's answer to both. It did not before: the static tier — the
    default one — re-raised a bare `LookupError` there while the 3-D and web tiers re-raised this, so a
    caller who handled the off-limb raster was silently not handling the missing object.

    Examples:
        - Callers rarely see it: the layer methods answer it by drawing nothing:
            ```python
            >>> import matplotlib
            >>> matplotlib.use("Agg")
            >>> import numpy as np
            >>> from pyramids.dataset import Dataset, GeoReference
            >>> from digitalearth.static import Map; from digitalearth.static.view import projections
            >>> ds = Dataset.from_array(
            ...     np.ones((20, 20), "float32"),
            ...     geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
            ... )
            >>> hidden = Map(crs=projections.orthographic(lon=-175, lat=15), globe=True)
            >>> hidden.field(ds, name="far") is hidden
            True
            >>> "far" not in hidden.layer_ids
            True
            >>> len(hidden.ax.images)
            0
            >>> hidden.close()

            ```
        - The matplotlib backend re-exports the very same class, for a caller that wants to catch it:
            ```python
            >>> from digitalearth.base.crs import OffLimbError
            >>> from digitalearth.static import OffLimbError as FromBackend
            >>> OffLimbError is FromBackend
            True

            ```
        - The clause that catches an off-limb raster catches a missing custom object too:
            ```python
            >>> from digitalearth.base.crs import OffLimbError
            >>> from digitalearth.base.custom import MissingObject
            >>> try:
            ...     raise MissingObject("layer 'wells' is a maplibre object this figure does not carry")
            ... except OffLimbError as error:
            ...     print(type(error).__name__)
            MissingObject

            ```
    """


def skips_off_limb(builder: Callable) -> Callable:
    """Wrap a layer builder, so data the display CRS cannot place skips the layer instead of raising.

    The scene decides what a skip is: the wrapper answers an :class:`OffLimbError` by calling the scene's own
    `_skip_off_limb(layer, error)` with the builder's name and the error. That hook warns, or logs, or raises under
    `strict=True`. The wrapper is on the builder rather than on the reprojection so that the hook is given the name
    of the method the caller used. Any other exception goes through.

    Args:
        builder: A method that returns its scene and may raise :class:`OffLimbError`, from :func:`reproject` or for
            a custom layer's missing object (:class:`~digitalearth.base.custom.MissingObject`).

    Returns:
        The method, under its own name and docstring. It returns what the builder returns, and the scene itself when
        the layer was skipped, so a chain of calls goes on.

    Examples:
        - A skipped layer is reported by name, and the call still gives the scene back:
            ```python
            >>> from digitalearth.base.crs import OffLimbError, skips_off_limb
            >>> class Scene:
            ...     def _skip_off_limb(self, layer, error):
            ...         print(f"{layer}: {error}")
            ...
            ...     @skips_off_limb
            ...     def points(self):
            ...         raise OffLimbError("none of the data is on this side of the globe")
            >>> scene = Scene()
            >>> scene.points() is scene
            points: none of the data is on this side of the globe
            True

            ```
    """

    @wraps(builder)
    def guarded(self: Any, *args: Any, **kwargs: Any) -> Any:
        """Run the builder, and hand an off-limb layer to the scene's hook.

        Args:
            self: The scene the builder is bound to.
            *args: The builder's positional arguments.
            **kwargs: The builder's keyword arguments.

        Returns:
            What the builder returns, or the scene when the layer was skipped.
        """
        try:
            return builder(self, *args, **kwargs)
        except OffLimbError as error:
            self._skip_off_limb(builder.__name__, error)
            return self

    return guarded


def _placed_nowhere(data: Any) -> bool:
    """Whether ``data``'s extent has no finite coordinate in it at all.

    Reads ``total_bounds``, which pyramids exposes on both families, and asks only the one question the
    off-limb signal turns on: did *anything* land somewhere nameable. A layer with even one finite bound
    has something to draw and is left alone, so a warp that hides part of the data is not reported as if
    it had hidden all of it.

    Args:
        data: A pyramids ``Dataset`` / ``FeatureCollection`` (duck-typed by ``total_bounds``), or anything
            without that attribute.

    Returns:
        ``True`` when the extent is readable and wholly non-finite, ``False`` otherwise — including for an
        input that reports no extent at all, which says nothing either way.
    """
    try:
        bounds = getattr(data, "total_bounds", None)
        values = None if bounds is None else np.asarray(bounds, dtype="float64")
    # An unreadable extent answers nothing; never invent an off-limb report.
    except Exception:  # noqa: BLE001
        return False
    if values is None:
        return False
    return bool(values.size) and not bool(np.isfinite(values).any())


def reproject(dataset: Any, crs: Any) -> Any:
    """Reproject ``dataset`` to ``crs``, reporting an empty view as :class:`OffLimbError`.

    The two data families fail differently and both have to reach the one signal:

    * A **raster** warp raises — GDAL refuses to bound an output once too few sample points survive — so
      that wording is matched and re-raised as :class:`OffLimbError`.
    * A **vector** warp succeeds and hands back ``inf`` coordinates for every geometry the projection
      cannot place. Nothing raises, so the extent is read afterwards: an input that had a finite extent
      and comes back with none landed nowhere, which is the same condition under a different disguise.
      A layer only partly hidden keeps a finite bound and is returned untouched, and an input that had no
      finite extent to begin with (an empty collection) is not blamed on the projection.

    Args:
        dataset: A pyramids ``Dataset`` or ``FeatureCollection`` (anything with ``to_crs``).
        crs: The display CRS to warp into.

    Returns:
        The reprojected dataset.

    Raises:
        OffLimbError: when the warp reports too few surviving sample points to bound an output, or leaves a
            vector layer with no finite coordinate — i.e. the data is outside the projection's visible area.
        RuntimeError: any other warp failure, re-raised as it came — a real projection error must not be
            mistaken for an empty view.

    Examples:
        - A dataset the projection can show comes back reprojected:
            ```python
            >>> import numpy as np
            >>> from pyramids.dataset import Dataset, GeoReference
            >>> from digitalearth.base.crs import reproject
            >>> ds = Dataset.from_array(
            ...     np.ones((20, 20), "float32"),
            ...     geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
            ... )
            >>> reproject(ds, 3857).epsg
            3857

            ```
        - One it cannot is reported as an empty view rather than in GDAL's wording:
            ```python
            >>> import numpy as np
            >>> from pyramids.dataset import Dataset, GeoReference
            >>> from digitalearth.base.crs import OffLimbError, reproject
            >>> from digitalearth.static.view import projections
            >>> ds = Dataset.from_array(
            ...     np.ones((20, 20), "float32"),
            ...     geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
            ... )
            >>> try:
            ...     reproject(ds, projections.orthographic(lon=-175, lat=15))
            ... except OffLimbError as error:
            ...     print(str(error).split(":")[-1].strip())
            too few sample points survive the warp for it to produce any output

            ```
        - A vector layer the projection cannot place reaches the same signal, even though its warp
          "succeeds" and quietly returns infinities:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import Point
            >>> from pyramids.feature import FeatureCollection
            >>> from digitalearth.base.crs import OffLimbError, reproject
            >>> points = FeatureCollection(
            ...     gpd.GeoDataFrame(geometry=[Point(4.0, 53.0), Point(4.1, 53.1)], crs=4326)
            ... )
            >>> try:
            ...     reproject(points, "+proj=ortho +lat_0=-40 +lon_0=105")
            ... except OffLimbError as error:
            ...     print(str(error).split(":")[-1].strip())
            no geometry came back with a finite coordinate

            ```
    """
    try:
        # Not `holder or dataset`: a FeatureCollection/GeoDataFrame raises ValueError on truthiness.
        holder = engine_holder(dataset, "to_crs")
        warped = (dataset if holder is None else holder).to_crs(crs)
    except RuntimeError as error:
        if _POINTS_FAILED.search(str(error)):
            raise OffLimbError(
                f"the data lies outside what {crs!r} can show: too few sample points survive the warp "
                f"for it to produce any output"
            ) from error
        raise
    if _placed_nowhere(warped) and not _placed_nowhere(dataset):
        raise OffLimbError(
            f"the data lies outside what {crs!r} can show: no geometry came back with a finite coordinate"
        )
    return warped


def warp_tile_image_to_crs(
    image: Any,
    extent_3857: tuple[float, float, float, float],
    crs: Any,
) -> tuple[np.ndarray, tuple[float, float, float, float]]:
    """Warp a Web-Mercator (EPSG:3857) tile image into a display CRS through pyramids.

    Web-map tiles come stitched in EPSG:3857; a map drawn in any other CRS needs them resampled into *its*
    grid so a basemap lands on the data rather than millions of metres away. The image is wrapped as a
    pyramids raster at its 3857 extent and reprojected with `Dataset.spatial.to_crs` (a GDAL warp) — the GIS
    step kept in pyramids, as every CRS operation here is. An opaque alpha band is added before the warp so
    the resampled-out corners of a rotated reprojection come back transparent (the destination is initialised
    to the `0` no-data value) rather than black. The image comes back band-last, as it was given; a tier whose
    engine takes the bands first transposes it.

    Args:
        image: The stitched tile image, `(H, W, 3)` or `(H, W, 4)` RGB(A), band-last, with row `0` at the
            north edge (`extent_3857`'s `north`).
        extent_3857: The image's `(west, south, east, north)` extent in EPSG:3857 metres.
        crs: The display CRS to warp into, in any form pyramids accepts (EPSG int, authority string, WKT,
            PROJ4, pyproj CRS).

    Returns:
        The warped image as `(H', W', 4)` uint8 RGBA, band-last, and its `(west, south, east, north)` extent
        in `crs`.

    Raises:
        ValueError: when `image` is not an `(H, W, 3|4)` RGB(A) array.

    Examples:
        - A one-metre 3857 tile warped to EPSG:4326 keeps its extent in degrees and an RGBA image:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.crs import warp_tile_image_to_crs
            >>> image = np.full((8, 8, 3), 200, "uint8")
            >>> warped, extent = warp_tile_image_to_crs(image, (0.0, 0.0, 1113.0, 1113.0), 4326)
            >>> warped.shape[2]
            4
            >>> [round(v, 3) + 0.0 for v in extent]  # + 0.0 normalises a -0.0
            [0.0, 0.0, 0.01, 0.01]

            ```
        - A three-band image gains an opaque alpha band:
            ```python
            >>> import numpy as np
            >>> from digitalearth.base.crs import warp_tile_image_to_crs
            >>> warped, _ = warp_tile_image_to_crs(np.zeros((4, 4, 3), "uint8"), (0.0, 0.0, 1113.0, 1113.0), 4326)
            >>> int(warped[..., 3].max())
            255

            ```
    """
    from pyramids.base.georeference import GeoReference
    from pyramids.dataset import Dataset

    west, south, east, north = (float(value) for value in extent_3857)
    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] not in (3, 4):
        raise ValueError(
            f"a tile image must be (H, W, 3|4) RGB(A); got shape {array.shape}"
        )
    if array.shape[2] == 3:
        opaque = np.full(array.shape[:2] + (1,), 255, dtype=array.dtype)
        array = np.concatenate([array, opaque], axis=2)
    rows, cols = array.shape[:2]
    bands = np.ascontiguousarray(
        np.transpose(array, (2, 0, 1))
    )  # (4, H, W) band-first for pyramids
    geo = (west, (east - west) / cols, 0.0, north, 0.0, -(north - south) / rows)
    source = Dataset.from_array(
        bands, geo_ref=GeoReference(geo=geo, epsg=3857), no_data_value=0
    )
    warped = source.spatial.to_crs(crs, method="bilinear")
    out = np.asarray(warped.io.read_array()).astype("uint8")  # (4, H', W')
    out = np.transpose(out, (1, 2, 0))  # back to band-last (H', W', 4)
    west_d, south_d, east_d, north_d = (float(value) for value in warped.total_bounds)
    return out, (west_d, south_d, east_d, north_d)
