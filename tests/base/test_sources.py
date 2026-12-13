"""Tests for digitalearth.base.sources — one per input type, plus the no-competitor-imports guard.

Run from the repository root (data paths are repo-root-relative); ``MPLBACKEND=Agg`` is set in pytest config.
"""

import warnings
from pathlib import Path

import numpy as np
import pytest

from digitalearth.base.sources import DimensionInfo, Source, get_source
from digitalearth.base.spec import DEFAULT_BAND


def test_raster_source(dataset):
    """A pyramids Dataset becomes a NaN-masked raster Source with 1-D axis coords."""
    src = get_source(dataset)
    assert isinstance(src, Source)
    # z is the 2-D grid; x/y are 1-D vectors of length columns/rows
    assert src.z.values.ndim == 2
    assert src.z.values.shape == (dataset.rows, dataset.columns)
    assert src.x.values.shape == (dataset.columns,)
    assert src.y.values.shape == (dataset.rows,)
    # nodata has been replaced by NaN (acc4000 has masked cells)
    assert np.isnan(src.z.values).any()
    assert src.crs == dataset.epsg
    assert src.metadata("kind") == "raster"
    assert src.metadata("variable") == dataset.band_names[0]


def test_raster_band_is_one_based(dataset):
    """band=1 selects the first band (DE is 1-based even though pyramids read_array is 0-based)."""
    src = get_source(dataset, band=1)
    np.testing.assert_allclose(
        np.nan_to_num(src.z.values),
        np.nan_to_num(get_source(dataset).z.values),
    )


def test_numpy_source_pixel_axes():
    """A raw 2-D array gets pixel-index axes when x/y are not supplied."""
    arr = np.arange(12, dtype="float64").reshape(3, 4)
    src = get_source(arr)
    assert src.z.values.shape == (3, 4)
    np.testing.assert_array_equal(src.x.values, np.arange(4))
    np.testing.assert_array_equal(src.y.values, np.arange(3))
    assert src.crs is None
    assert src.metadata("kind") == "raster"


def test_numpy_source_explicit_axes():
    """Explicit x/y coordinates are passed through."""
    arr = np.zeros((2, 2))
    x, y = np.array([10.0, 20.0]), np.array([5.0, 6.0])
    src = get_source(arr, x=x, y=y)
    np.testing.assert_array_equal(src.x.values, x)
    np.testing.assert_array_equal(src.y.values, y)


def test_numpy_source_rejects_non_2d():
    """A non-2-D array raises a clear error."""
    arange = np.arange(5)
    with pytest.raises(ValueError, match="2-D"):
        get_source(arange)


def test_feature_source():
    """A pyramids FeatureCollection of points becomes a vector Source."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    src = get_source(fc)
    n = len(fc)
    assert src.metadata("kind") == "vector"
    assert src.x.values.shape == (n,)
    assert src.y.values.shape == (n,)
    assert src.crs == 32618
    # points.geojson has a numeric "fid" column -> used as z
    assert src.z is not None
    assert src.z.values.shape == (n,)


def test_collection_source():
    """One member of a DatasetCollection becomes a raster Source with member metadata."""
    from pyramids.dataset.collection import DatasetCollection

    dc = DatasetCollection.from_files(["examples/data/acc4000.tif"])
    src = get_source(dc)
    assert src.metadata("kind") == "raster"
    assert src.metadata("member") == 0
    assert src.metadata("n_members") == 1
    assert src.z.values.ndim == 2


def test_netcdf_source():
    """A NetCDF variable becomes a raster Source (synthesised from the test raster)."""
    from pyramids.dataset import Dataset, GeoReference
    from pyramids.netcdf import NetCDF

    ds = Dataset.read_file("examples/data/acc4000.tif")
    arr = ds.io.read_array(band=0).astype("float32")[np.newaxis, ...]
    nc = NetCDF.from_array(
        arr,
        geo_ref=GeoReference(geo=ds.geotransform, epsg=ds.epsg),
        no_data_value=ds.no_data_value[0],
        variable_name="acc",
    )
    src = get_source(nc)
    assert src.metadata("kind") == "raster"
    assert src.metadata("variable") == "acc"
    assert src.z.values.ndim == 2
    assert src.x.values.ndim == 1
    assert src.y.values.ndim == 1


def test_netcdf_multislice_warns_and_takes_the_first(caplog):
    """A multi-slice NetCDF variable warns and is reduced to its first slice (a 2-D field).

    Test scenario:
        pyramids 0.71 reads a variable band-first; a genuine ``(2, H, W)`` read must not silently lose its
        extra slice — the Source draws slice 0 and says so at WARNING.
    """
    import logging

    from pyramids.dataset import Dataset, GeoReference
    from pyramids.netcdf import NetCDF

    ds = Dataset.read_file("examples/data/acc4000.tif")
    band = ds.io.read_array(band=0).astype("float32")
    arr = np.stack([band, band * 2.0])
    nc = NetCDF.from_array(
        arr,
        geo_ref=GeoReference(geo=ds.geotransform, epsg=ds.epsg),
        no_data_value=ds.no_data_value[0],
        variable_name="acc",
    )
    with caplog.at_level(logging.WARNING):
        src = get_source(nc)
    assert src.z.values.ndim == 2, f"expected a 2-D field, got {src.z.values.ndim}-D"
    assert "slices" in caplog.text, f"no multi-slice warning emitted: {caplog.text!r}"


def _slice_valued_netcdf(slices: int = 3):
    """Build a NetCDF whose variable carries ``slices`` slices, slice ``k`` filled with the value ``k``.

    Args:
        slices: How many slices the variable carries.

    Returns:
        The pyramids ``NetCDF`` container, so a drawn slice is identifiable by its value alone.
    """
    from pyramids.dataset import GeoReference
    from pyramids.netcdf import NetCDF

    arr = np.stack([np.full((6, 6), float(k)) for k in range(slices)]).astype("float32")
    geo = GeoReference(top_left_corner=(0.0, 10.0), cell_size=1.0, epsg=4326)
    return NetCDF.from_array(arr, geo_ref=geo, variable_name="t2m")


def test_netcdf_band_selects_the_slice():
    """``band=`` draws the slice it names, on the same 1-based index the raster path uses.

    Test scenario:
        Slice ``k`` is filled with the value ``k``, so the slice that was drawn is read straight off the
        values. Before #499 the band was dropped on the NetCDF branch and slice 0 was drawn whatever was
        asked for.
    """
    nc = _slice_valued_netcdf()
    drawn = [np.unique(get_source(nc, band=b).z.values).tolist() for b in (1, 2, 3)]
    assert drawn == [[0.0], [1.0], [2.0]], f"band= did not select the slice: {drawn}"


@pytest.mark.parametrize("band", [0, 4, 99])
def test_netcdf_band_out_of_range_is_refused(band):
    """A band the variable does not carry is refused, not quietly answered with slice 0.

    Args:
        band: A 1-based index outside the three slices the variable carries.
    """
    nc = _slice_valued_netcdf()
    with pytest.raises(ValueError, match="out of range"):
        get_source(nc, band=band)


def test_netcdf_pinned_variable_is_plottable():
    """A pinned ``get_variable`` subset becomes a Source instead of "no variables to plot" (#499).

    Test scenario:
        ``NetCDF.get_variable(name)`` hands back a subset that reports no ``variable_names`` of its own,
        because it *is* the variable. The extractor used to read that as an empty container and refuse it.
    """
    pinned = _slice_valued_netcdf().get_variable("t2m")
    assert list(pinned.variable_names) == [], (
        "a pinned subset should report no names of its own"
    )
    src = get_source(pinned)
    assert src.z.values.ndim == 2, f"expected a 2-D field, got {src.z.values.ndim}-D"
    assert np.unique(src.z.values).tolist() == [0.0], (
        "the pinned subset should default to its first slice"
    )


def test_netcdf_pinned_variable_honours_band():
    """``band=`` chooses the slice on a pinned subset too, not only on a named container variable."""
    pinned = _slice_valued_netcdf().get_variable("t2m")
    assert np.unique(get_source(pinned, band=3).z.values).tolist() == [2.0]


def test_netcdf_pinned_variable_records_its_recovered_name():
    """A pinned subset records the variable it is, so readers keyed on the name still work (review H1).

    Test scenario:
        This asserted the opposite until the pinned path was fixed: the name was dropped, the style
        matcher fell back, and the map was restyled in silence. The subset knows its own name, so it is
        read back and recorded.
    """
    src = get_source(_slice_valued_netcdf().get_variable("t2m"))
    assert src.metadata("variable") == "t2m", (
        f"the pinned subset did not record its name: {src.metadata('variable', None)!r}"
    )


def test_netcdf_variable_key_is_absent_when_the_name_cannot_be_recovered():
    """When a subset exposes no name at all, the key is left out rather than recorded as ``None``.

    Test scenario:
        Recording ``variable=None`` would make every reader's ``metadata("variable", fallback)`` answer
        ``None`` instead of their own fallback. Exercised with a subset-shaped stub, because pyramids'
        own subsets always carry the name.
    """
    from pyramids.netcdf import Variable

    from digitalearth.base.sources.extractors import _from_netcdf

    class _NamelessSubset(Variable):
        def __init__(self):  # noqa: D107 - a stand-in, not a pyramids subset
            pass

        variable_names: list = []
        lon = np.array([0.0, 1.0])
        lat = np.array([0.0, 1.0])
        global_attributes: dict = {}

        @staticmethod
        def read_array(masked=True):
            return np.array([[1.0, 2.0], [3.0, 4.0]])

    src = _from_netcdf(_NamelessSubset(), None, None)
    assert src.metadata("variable", "FALLBACK") == "FALLBACK"


def test_unsupported_type_raises():
    """An unsupported input type raises TypeError."""
    with pytest.raises(TypeError, match="cannot build a Source"):
        get_source("not a dataset")


def test_dimension_info_dataclass():
    """DimensionInfo carries values/name/units."""
    di = DimensionInfo(np.array([1.0, 2.0]), "x", "m")
    assert di.name == "x"
    assert di.units == "m"
    np.testing.assert_array_equal(di.values, [1.0, 2.0])


def _netcdf_container():
    """Build a one-variable pyramids ``NetCDF`` from the committed test raster.

    Returns:
        A ``NetCDF`` holding a single ``acc`` variable whose attribute list declares no ``units``.
    """
    from pyramids.dataset import Dataset, GeoReference
    from pyramids.netcdf import NetCDF

    ds = Dataset.read_file("examples/data/acc4000.tif")
    values = ds.io.read_array(band=0).astype("float32")[np.newaxis, ...]
    return NetCDF.from_array(
        values,
        geo_ref=GeoReference(geo=ds.geotransform, epsg=ds.epsg),
        no_data_value=ds.no_data_value[0],
        variable_name="acc",
    )


class TestExtractorHelpers:
    """Tests for the private helpers in digitalearth.base.sources.extractors."""

    def test_band_item_normal(self):
        """_band_item returns seq[index] for a valid index."""
        from digitalearth.base.sources.extractors import _band_item

        assert _band_item(("a", "b"), 1) == "b"

    def test_band_item_empty_returns_default(self):
        """_band_item returns the default for an empty/None sequence."""
        from digitalearth.base.sources.extractors import _band_item

        assert _band_item((), 0, default="x") == "x"
        assert _band_item(None, 0, default="x") == "x"

    def test_band_item_out_of_range_returns_default(self):
        """_band_item returns the default when the index is out of range."""
        from digitalearth.base.sources.extractors import _band_item

        assert _band_item(("a",), 5, default=None) is None

    def test_from_netcdf_no_variables_raises(self):
        """_from_netcdf raises ValueError when the NetCDF exposes no variables."""
        from digitalearth.base.sources.extractors import _from_netcdf

        class _StubNetCDF:
            variable_names: list = []

        stubNetCDF = _StubNetCDF()
        with pytest.raises(ValueError, match="no variables"):
            _from_netcdf(stubNetCDF, None, None)

    def test_attr_answers_none_for_anything_that_is_not_a_mapping(self):
        """A CF lookup handed something that is not an attribute mapping answers ``None``.

        Test scenario:
            The identity lookups are fed whatever a driver reports as metadata — ``None`` from a container
            carrying none, a bare string from one that reports it as text. Both have to mean "no such
            attribute" rather than fail on the ``.items()`` call the mapping branch makes.
        """
        from digitalearth.base.sources.extractors import _attr

        assert _attr(None, "units") is None, (
            "a container with no metadata mapping declares no units"
        )
        assert _attr("units=mm", "units") is None, (
            "a non-mapping metadata blob must not be parsed for attributes"
        )

    def test_variable_attributes_is_empty_without_variable_metadata(self):
        """A container exposing no per-variable metadata reports no attributes at all.

        Test scenario:
            ``_variable_attributes`` reaches ``metadata.variables`` through ``getattr``, so a container
            with neither must answer with an empty mapping — the CF lookups then simply find nothing,
            instead of the extractor failing on data it can still read values from.
        """
        from digitalearth.base.sources.extractors import _variable_attributes

        class _NoMetadata:
            """A container that exposes values but no ``metadata``."""

        assert _variable_attributes(_NoMetadata(), "acc") == {}, (
            "a container with no metadata must report no attributes"
        )

    def test_variable_attributes_is_empty_for_a_variable_it_does_not_describe(self):
        """Asking for a variable the container's metadata does not list yields no attributes.

        Test scenario:
            The lookup walks the container's per-variable metadata by name. A name that is not in it has
            to fall out with an empty mapping rather than hand back whichever variable happened to be
            last, which would label the source with another variable's units.
        """
        from digitalearth.base.sources.extractors import _variable_attributes

        assert _variable_attributes(_netcdf_container(), "no_such_variable") == {}, (
            "an unlisted variable must report no attributes"
        )

    def test_the_cf_unit_slot_fills_in_for_a_missing_units_attribute(self):
        """A variable's CF units reach the ``Source`` from the unit slot, not the attribute list.

        Test scenario:
            GDAL normalises a CF ``units`` attribute onto the variable's own unit and drops it from the
            attribute list, so reading the attribute list alone left the source unitless for exactly the
            input type CF units live in.
        """
        from dataclasses import replace

        nc = _netcdf_container()
        metadata = nc.metadata
        variables = dict(metadata.variables)
        variables["acc"] = replace(variables["acc"], unit="m3/s")
        nc.metadata = replace(metadata, variables=variables)
        assert "units" not in variables["acc"].attributes, (
            "the case under test is a unit slot with no units attribute beside it"
        )
        source = get_source(nc)
        assert source.units == "m3/s", (
            f"expected the unit slot to be read, got {source.units!r}"
        )


@pytest.mark.parametrize("dtype", ["string", "boolean"])
def test_feature_source_survives_pandas_extension_dtypes(dtype):
    """A pandas extension dtype anywhere in the frame must not take the whole render down.

    Test scenario:
        The value-column scan asked numpy to classify the dtype, and np.issubdtype *raises* on a pandas
        extension dtype instead of answering False. One nullable or string column — even one nobody is
        plotting — therefore killed every path through get_source. Under pandas 3 a plain list of strings
        is already a StringDtype, so this is the common case, not an exotic one. Both dtypes here are
        non-numeric, so the float column beside them stays the z (a nullable *integer* column is numeric
        and is a legitimate z — covered separately).
    """
    import geopandas as gpd
    import pandas as pd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Point

    gdf = gpd.GeoDataFrame(
        {
            "other": pd.array(["a", "b"] if dtype == "string" else [1, 0], dtype=dtype),
            "score": [1.5, 2.5],
        },
        geometry=[Point(0, 0), Point(1, 1)],
        crs=4326,
    )
    src = get_source(FeatureCollection(gdf))
    assert src.z is not None, (
        f"a numeric column should still be found alongside a {dtype} column"
    )
    assert list(src.z.values) == [1.5, 2.5], (
        f"the {dtype} column must not be chosen as z"
    )


def test_feature_source_reads_a_nullable_numeric_column():
    """A nullable integer column is a legitimate z, and its NA becomes NaN rather than an object array."""
    import geopandas as gpd
    import pandas as pd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Point

    gdf = gpd.GeoDataFrame(
        {"score": pd.array([1, None, 3], dtype="Int64")},
        geometry=[Point(0, 0), Point(1, 1), Point(2, 2)],
        crs=4326,
    )
    src = get_source(FeatureCollection(gdf))
    assert src.z is not None, "a nullable Int64 column should be usable as z"
    assert np.isnan(src.z.values[1]), (
        f"the missing value should read as NaN, got {src.z.values[1]!r}"
    )


def test_feature_source_still_ignores_booleans():
    """Bools are numeric to pandas but were never a value column here; that must not change."""
    import geopandas as gpd
    import pandas as pd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Point

    gdf = gpd.GeoDataFrame(
        {"flag": pd.array([True, False], dtype="boolean")},
        geometry=[Point(0, 0), Point(1, 1)],
        crs=4326,
    )
    src = get_source(FeatureCollection(gdf))
    assert src.z is None, f"a boolean-only frame should yield no z, got {src.z}"


def test_feature_source_polygon_uses_centroid():
    """A non-point FeatureCollection falls back to geometry centroids for x/y."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    polys = fc.copy()
    polys["geometry"] = fc.geometry.buffer(100.0)  # points -> polygons
    src = get_source(polys)
    assert src.metadata("kind") == "vector"
    assert src.x.values.shape == (len(fc),)


def test_no_competitor_imports():
    """The sources package must not import xarray/rasterio/fiona/etc. (CLAUDE.md: pyramids is the only GIS dep)."""
    forbidden = (
        "xarray",
        "rasterio",
        "rioxarray",
        "fiona",
        "netCDF4",
        "cfgrib",
        "osgeo",
        "cartopy",
    )
    pkg = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "digitalearth"
        / "base"
        / "sources"
    )
    modules = sorted(pkg.rglob("*.py"))
    assert modules, f"no modules found under {pkg} — has the package moved again?"
    offenders = []
    for py in modules:
        text = py.read_text(encoding="utf-8")
        for mod in forbidden:
            if f"import {mod}" in text or f"from {mod}" in text:
                offenders.append(f"{py.name}: {mod}")
    assert not offenders, f"competitor imports found: {offenders}"


def test_raster_source_nodata_is_exact_not_tolerant():
    """get_source masks nodata by exact match, keeping values merely *near* the sentinel (review L1).

    Regression for the tolerant->exact change: a cell equal to the nodata sentinel becomes NaN, but a cell
    0.01% away from it is preserved (the old isclose(rtol=1e-3) rule would have nulled it).
    """
    from pyramids.dataset import Dataset, GeoReference

    nodata = -9999.0
    near = nodata * (1 + 1e-4)  # within 0.1% of the sentinel, but not equal
    arr = np.array([[1.0, nodata], [near, 4.0]], dtype="float64")
    ds = Dataset.from_array(
        arr=arr,
        geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 2.0, 0.0, -1.0), epsg=4326),
        no_data_value=nodata,
    )
    z = get_source(ds).z.values
    assert np.isnan(z[0, 1]), "exact nodata cell should be masked"
    assert not np.isnan(z[1, 0]), (
        "a value near (but != ) nodata must be kept under exact-compare"
    )
    assert z[0, 0] == 1.0, f"real values changed: {z}"
    assert z[1, 1] == 4.0, f"real values changed: {z}"


@pytest.mark.parametrize(
    "values, dtype, expected_numeric",
    [
        ([1, 2], "int64", True),
        ([1.5, 2.5], "float64", True),
        ([True, False], "bool", False),
        (["1 days", "2 days"], "timedelta64[ns]", False),
        (["2020-01-01", "2020-01-02"], "datetime64[ns]", False),
    ],
)
def test_value_column_matches_the_numpy_rule_it_replaced(
    values, dtype, expected_numeric
):
    """The pandas classification answers what np.issubdtype did, wherever numpy could answer.

    Test scenario:
        Two dtypes differ from what np.issubdtype answered, both on purpose. Bools it already called
        non-numeric. Timedeltas it called numeric, but a timedelta column cannot be rendered — float()
        rejects the values — so selecting one only moved the crash downstream.
    """
    import geopandas as gpd
    import pandas as pd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Point

    gdf = gpd.GeoDataFrame(
        {"candidate": pd.Series(values).astype(dtype)},
        geometry=[Point(0, 0), Point(1, 1)],
        crs=4326,
    )
    src = get_source(FeatureCollection(gdf))
    chosen = src.z is not None
    assert chosen is expected_numeric, (
        f"a {dtype} column should {'' if expected_numeric else 'not '}be picked as z"
    )


def test_a_timedelta_column_is_skipped_for_a_renderable_one():
    """A timedelta column is passed over rather than chosen and then failing to draw."""
    import geopandas as gpd
    import pandas as pd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import Point

    gdf = gpd.GeoDataFrame(
        {"elapsed": pd.to_timedelta([1, 2], unit="D"), "score": [1.5, 2.5]},
        geometry=[Point(0, 0), Point(1, 1)],
        crs=4326,
    )
    src = get_source(FeatureCollection(gdf))
    assert list(src.z.values) == [1.5, 2.5], (
        f"the renderable column should win over the timedelta, got {src.z.values}"
    )


def test_reproject_reports_an_empty_view_as_off_limb():
    """The shared reprojection turns GDAL's wording into the typed signal every backend reads."""
    import numpy as np
    from pyramids.dataset import Dataset, GeoReference

    from digitalearth.base.crs import OffLimbError, reproject
    from digitalearth.static.view import projections

    ds = Dataset.from_array(
        np.ones((20, 20), "float32"),
        geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
        no_data_value=-9999.0,
    )
    hidden = projections.orthographic(lon=-175, lat=15)
    with pytest.raises(OffLimbError, match="too few sample points"):
        reproject(ds, hidden)


def test_reproject_passes_other_failures_through():
    """Only the "too few points survived" message becomes OffLimbError; the rest stay as they came."""
    from digitalearth.base.crs import OffLimbError, reproject

    class Broken:
        def to_crs(self, crs):
            raise RuntimeError("PROJ: proj_create: unrecognized format / unknown name")

    broken = Broken()
    with pytest.raises(RuntimeError) as caught:
        reproject(broken, 3857)
    assert not isinstance(caught.value, OffLimbError), (
        "a real projection failure must not be reported as an empty view"
    )


#: An orthographic projection has no EPSG code, so pyramids reports ``epsg is None`` for a dataset warped
#: into it — the case that used to leave ``Source.crs`` saying "unknown" while holding orthographic metres.
ORTHOGRAPHIC = "+proj=ortho +lat_0=53 +lon_0=4 +datum=WGS84 +units=m +no_defs"


def _small_raster():
    """Build a 20x20 lon/lat raster around (4E, 53N).

    Returns:
        pyramids.dataset.Dataset: the raster, in EPSG:4326.
    """
    from pyramids.dataset import Dataset, GeoReference

    return Dataset.from_array(
        np.ones((20, 20), "float32"),
        geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
    )


class TestSourceCrsContract:
    """Regression tests for #235 — ``Source.crs`` was write-only and wrong after a warp."""

    def test_warped_source_reports_the_display_crs_it_was_given(self):
        """A caller that warped the data names the CRS, and the Source reports it verbatim.

        Test scenario:
            The reported repro: after ``to_crs(orthographic)`` the source said ``None`` while its x/y held
            orthographic metres. Now the display CRS the caller warped to is what comes back.
        """
        warped = _small_raster().spatial.to_crs(ORTHOGRAPHIC)
        src = get_source(warped, band=1, crs=ORTHOGRAPHIC)
        assert src.crs == ORTHOGRAPHIC, (
            f"the display CRS should be stored as given, got {src.crs!r}"
        )
        assert src.crs != 4326, (
            f"a warped source must not report its pre-warp CRS, got {src.crs!r}"
        )
        assert src.crs is not None, (
            f"a warped source must report a CRS rather than 'unknown', got {src.crs!r}"
        )

    def test_code_less_projection_still_reports_its_definition(self):
        """Without a caller-supplied CRS the projection definition is used, never ``None``.

        Test scenario:
            ``epsg is None`` means "no authority code", not "no CRS" — the two questions used to share one
            slot, and the answer to the wrong one was being stored.
        """
        warped = _small_raster().spatial.to_crs(ORTHOGRAPHIC)
        src = get_source(warped, band=1)
        assert warped.epsg is None, (
            "the fixture must be a code-less projection to be the case under test"
        )
        assert src.crs, (
            f"a code-less projection must still report its definition, got {src.crs!r}"
        )
        assert "ortho" in str(src.crs).lower(), (
            f"expected the orthographic definition, got {src.crs!r}"
        )

    def test_epsg_answers_the_code_question_separately(self):
        """``Source.epsg`` is the code-or-None question; ``crs`` keeps saying where the coordinates are.

        Test scenario:
            An EPSG-coded raster answers both; the orthographic one answers only ``crs``.
        """
        coded = get_source(_small_raster(), band=1)
        warped = get_source(
            _small_raster().spatial.to_crs(ORTHOGRAPHIC), band=1, crs=ORTHOGRAPHIC
        )
        assert (coded.crs, coded.epsg) == (4326, 4326), (
            f"an EPSG raster should report 4326 twice, got {(coded.crs, coded.epsg)}"
        )
        assert warped.epsg is None, (
            f"an orthographic source has no EPSG code, got {warped.epsg!r}"
        )

    def test_none_means_genuinely_unknown(self):
        """``None`` is reserved for an input that declares no CRS at all.

        Test scenario:
            A raw numpy array is the only source of a ``None`` CRS now that a code-less projection reports
            its definition.
        """
        assert get_source(np.zeros((2, 2))).crs is None, (
            "a bare numpy array has no CRS, so None is the right answer there"
        )

    def test_a_frame_declaring_no_crs_reports_an_unknown_one(self):
        """A vector frame with no CRS at all is the unknown case, not a code-less projection.

        Test scenario:
            The vector fallback goes EPSG code, then CRS definition. A frame carrying neither has to end
            at ``None`` rather than at whatever the ``crs`` attribute happened to hold, which is what
            keeps ``None`` meaning "genuinely unknown" for vectors as well as for raw arrays.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import Point

        frame = gpd.GeoDataFrame(
            {"value": [1.0, 2.0]},
            geometry=[Point(0.0, 0.0), Point(1.0, 1.0)],
            crs=None,
        )
        source = get_source(FeatureCollection(frame))
        assert source.crs is None, (
            f"a CRS-less frame must report None, got {source.crs!r}"
        )

    def test_an_authority_prefixed_crs_string_still_answers_its_code(self):
        """``crs="EPSG:3857"`` answers the code question the same way ``crs=3857`` does.

        Test scenario:
            A caller that warped the data names the CRS however their stack spells it, and the authority
            prefix is the common spelling. Stripping it is what stops ``epsg`` reporting ``None`` for a
            CRS that plainly has a code, while ``crs`` keeps the spelling it was given.
        """
        source = get_source(np.zeros((2, 2)), crs="EPSG:3857")
        assert source.epsg == 3857, f"expected the code 3857, got {source.epsg!r}"
        assert source.crs == "EPSG:3857", (
            f"crs must keep the spelling it was given, got {source.crs!r}"
        )

    def test_a_written_out_definition_still_answers_its_code(self):
        """A CRS spelled as WKT is read down to the authority block it carries.

        Test scenario:
            ``crs`` is documented to hold a full definition whenever pyramids reports no code of its own,
            and a warp into a *coded* CRS reports its WKT — which ends on ``AUTHORITY["EPSG", ...]``. A
            reader that only stripped an ``"EPSG:"`` prefix answered "no code" for those, so ``epsg`` said
            ``None`` for a source whose CRS names its authority outright.
        """
        from pyramids.base.crs import crs_from_user_input

        wkt = crs_from_user_input(3857).to_wkt()
        source = get_source(np.zeros((2, 2)), crs=wkt)
        assert source.epsg == 3857, (
            f"the authority block names EPSG:3857, got {source.epsg!r}"
        )
        assert source.crs == wkt, (
            "crs must keep the definition it was given, not the code read out of it"
        )

    def test_epsg_is_none_when_there_is_no_code_to_report(self):
        """An unknown CRS has no code, and a boolean is never mistaken for one.

        Test scenario:
            ``epsg`` narrows ``crs`` to "is there an authority code". ``None`` has none; ``True`` is an
            ``int`` subclass in Python, so without the boolean guard a stray flag would be reported as
            the EPSG code 1.
        """
        assert get_source(np.zeros((2, 2))).epsg is None, (
            "a bare numpy array has no CRS, so it has no EPSG code either"
        )
        axis = DimensionInfo(np.array([0.0]), "x")
        assert Source(None, axis, axis, crs=True).epsg is None, (
            "a boolean must not be read as the EPSG code 1"
        )
        assert Source(None, axis, axis, crs=ORTHOGRAPHIC).epsg is None, (
            "a projection that names no authority must still report no code"
        )


class TestRasterIdentity:
    """Regression tests for #231 — no extractor wrote the ``standard_name`` the style matcher reads."""

    def test_band_standard_name_reaches_the_source(self):
        """A band declaring a CF ``standard_name`` carries it into ``Source.metadata``.

        Test scenario:
            The key ``auto_style`` reads was written by nothing, so the Magics standard-name step was dead
            code for every real input.
        """
        ds = _small_raster()
        ds.bands.set_metadata({"standard_name": "air_temperature"}, band=0)
        src = get_source(ds, band=1)
        assert src.metadata("standard_name") == "air_temperature", (
            f"expected the band's standard_name, got {src.metadata('standard_name')!r}"
        )

    def test_dataset_level_metadata_is_read_case_insensitively(self):
        """A dataset-level ``STANDARD_NAME`` is found too, whatever case the writer used.

        Test scenario:
            GDAL metadata keys survive round-trips in whatever case a writer chose, so the lookup cannot be
            case-sensitive.
        """
        ds = _small_raster()
        ds.metadata = {"STANDARD_NAME": "air_pressure_at_mean_sea_level"}
        src = get_source(ds, band=1)
        assert src.metadata("standard_name") == "air_pressure_at_mean_sea_level", (
            f"an upper-cased key should still be read, got {src.metadata('standard_name')!r}"
        )

    def test_caller_metadata_still_wins(self):
        """An explicit ``metadata=`` overrides the derived identity.

        Test scenario:
            Deriving the key must not take the override away from callers that pass one.
        """
        ds = _small_raster()
        ds.bands.set_metadata({"standard_name": "air_temperature"}, band=0)
        src = get_source(
            ds, band=1, metadata={"standard_name": "sea_surface_temperature"}
        )
        assert src.metadata("standard_name") == "sea_surface_temperature", (
            "a caller-supplied standard_name must win over the derived one"
        )


class TestAMaskedArrayKeepsItsMask:
    """#343 — a bare array's only way of saying "nodata", and the one the extractor used to drop.

    The module's first cross-cutting rule is that values are masked by pyramids and never by hand, and every
    other branch honours it through :func:`~digitalearth.base.arrays.read_masked_band`. The numpy branch did
    not: ``np.asarray`` hands back the *data* buffer of a masked array and the mask goes with the wrapper, so
    ``np.ma.masked_equal(grid, -9999)`` extracted with its sentinels intact and was drawn as if they were
    values. A bare array has no sidecar to carry a ``no_data_value``, so the mask is the whole of its nodata
    vocabulary.
    """

    def test_a_masked_cell_becomes_nan(self):
        """`NaN` is the nodata spelling every renderer here already reads."""
        grid = np.ma.masked_equal(np.array([[1.0, -9999.0], [3.0, 4.0]]), -9999.0)
        values = get_source(grid).z.values
        assert np.isnan(values[0, 1]), f"the masked cell came through as {values[0, 1]}"

    def test_the_sentinel_is_gone_from_the_values(self):
        """Asked of the whole grid, because a mask honoured in one cell and dropped elsewhere is no mask."""
        grid = np.ma.masked_equal(np.array([[1.0, -9999.0], [-9999.0, 4.0]]), -9999.0)
        values = get_source(grid).z.values
        assert float(np.nanmin(values)) == 1.0, (
            f"the sentinel survived as a value; the smallest finite cell is {np.nanmin(values)}"
        )

    def test_an_unmasked_cell_is_untouched(self):
        """The half a blanket "fill everything with NaN" would fail."""
        grid = np.ma.masked_equal(np.array([[1.0, -9999.0], [3.0, 4.0]]), -9999.0)
        values = get_source(grid).z.values
        assert values[1, 0] == 3.0, f"an unmasked cell became {values[1, 0]}"

    def test_an_integer_masked_array_still_comes_back_as_floats(self):
        """A `Source` is float64 throughout, and `NaN` cannot be stored in an integer grid."""
        grid = np.ma.masked_equal(np.array([[1, -9999], [3, 4]]), -9999)
        values = get_source(grid).z.values
        assert values.dtype == np.dtype("float64"), f"got dtype {values.dtype}"

    def test_a_plain_array_is_unchanged_by_the_masked_path(self):
        """The guard must not re-type or re-value the input every other caller passes."""
        plain = np.arange(6.0).reshape(2, 3)
        np.testing.assert_array_equal(get_source(plain).z.values, plain)


class TestRequireDrawableRefusesByName:
    """#343 — what ``extract`` cannot read, refused where the caller can see it.

    The builders found out by calling: ``Map.field({})`` reached the tier's reprojection, which asked for
    ``.to_crs`` on whatever it held, and the caller read an `AttributeError` about a method they never called.
    ``quickmap`` already refused in the right register; this is that register for a builder.
    """

    def test_a_family_a_builder_declares_is_accepted(self):
        """A raster field takes a grid, whether pyramids' or numpy's."""
        from digitalearth.base.sources import require_drawable

        answer = require_drawable(
            np.zeros((2, 2)), caller="Map.field()", accepts=("raster", "array")
        )
        assert answer is None, f"an accepted value returns nothing; got {answer!r}"

    def test_a_family_a_builder_does_not_declare_is_refused(self):
        """The same array is a grid and not a set of features, so a vector builder says so."""
        from digitalearth.base.sources import require_drawable

        grid = np.zeros((2, 2))
        with pytest.raises(TypeError, match=r"Map\.points\(\) cannot draw a ndarray"):
            require_drawable(grid, caller="Map.points()", accepts=("vector",))

    def test_the_refusal_says_what_the_builder_takes(self):
        """A caller needs the call, the type *and* the remedy; the attribute error carried none of them."""
        from digitalearth.base.sources import require_drawable

        with pytest.raises(
            TypeError, match="it takes a pyramids Dataset .*, a 2-D numpy array"
        ):
            require_drawable({}, caller="Map.field()", accepts=("raster", "array"))

    def test_a_reference_is_never_inspected(self, tmp_path):
        """A path names data opened at the draw; whether it opens is the resolver's answer to give.

        Args:
            tmp_path: A directory to name a file in that does not exist.
        """
        from digitalearth.base.sources import require_drawable

        missing = tmp_path / "nothing-here.tif"
        answer = require_drawable(missing, caller="Map.field()", accepts=("raster",))
        assert answer is None, f"a path must pass the guard untouched; got {answer!r}"

    def test_a_dataset_is_recognised_as_a_raster(self, dataset):
        """Args:
        dataset: The pyramids raster every other test in this module draws.
        """
        from digitalearth.base.sources import require_drawable

        answer = require_drawable(dataset, caller="Map.field()", accepts=("raster",))
        assert answer is None, f"a pyramids Dataset is a raster; got {answer!r}"

    def test_a_feature_collection_is_recognised_as_a_vector(self):
        """Duck-typed on the two members a vector render needs, so a plain geopandas frame counts too."""
        from pyramids.feature import FeatureCollection

        from digitalearth.base.sources import require_drawable

        features = FeatureCollection.read_file("tests/data/points.geojson")
        answer = require_drawable(features, caller="Map.points()", accepts=("vector",))
        assert answer is None, f"a FeatureCollection is a vector layer; got {answer!r}"

    def test_a_family_nobody_declared_is_a_defect_in_the_builder(self):
        """Refused in different words, because it is not the caller's mistake to fix."""
        from digitalearth.base.sources import require_drawable

        with pytest.raises(ValueError, match="must name families from"):
            require_drawable({}, caller="Map.field()", accepts=("rastre",))

    def test_declaring_no_family_at_all_is_refused(self):
        """An empty `accepts` would refuse everything, which is a builder that cannot be called."""
        from digitalearth.base.sources import require_drawable

        with pytest.raises(ValueError, match="must name families from"):
            require_drawable({}, caller="Map.field()", accepts=())


def test_ugrid_face_values_spread_over_the_faces_own_triangles(ugrid_mesh):
    """A face-located variable keeps each face's value on that face's fan triangles (#499).

    Test scenario:
        The quad carries 10 and fan-triangulates into two triangles; the triangle carries 20. Colouring
        the mesh by a Delaunay triangulation of its nodes instead would invent faces the mesh does not
        have and paint these values onto the wrong ones.
    """
    src = get_source(ugrid_mesh("face"))
    assert src.location == "face", f"expected face-located values, got {src.location!r}"
    assert src.n_triangles == 3, (
        f"a quad plus a triangle is three fan triangles, got {src.n_triangles}"
    )
    assert src.z.values.tolist() == [10.0, 10.0, 20.0], (
        f"face values did not follow their own faces: {src.z.values.tolist()}"
    )


def test_ugrid_node_values_stay_one_per_node(ugrid_mesh):
    """A node-located variable keeps one value per node, with the node indices left untouched."""
    src = get_source(ugrid_mesh("node"))
    assert src.location == "node"
    assert src.z.values.size == 5, (
        f"expected one value per node, got {src.z.values.size}"
    )
    assert src.x.values.size == 5
    assert src.y.values.size == 5


def test_ugrid_source_records_the_mesh_in_metadata(ugrid_mesh):
    """The mesh source describes itself as a mesh and records its face and node counts."""
    src = get_source(ugrid_mesh("face"))
    recorded = (
        src.metadata("kind"),
        src.metadata("variable"),
        src.metadata("n_faces"),
        src.metadata("n_nodes"),
    )
    assert recorded == ("mesh", "depth", 2, 5), f"unexpected mesh metadata: {recorded}"


def test_ugrid_source_reads_variables_without_a_deprecation(ugrid_mesh):
    """Building a mesh source reads its variable through the canonical ``MeshDataset.variables``
    mapping, not the deprecated ``data_vars`` alias, so it raises no pyramids ``data_vars``
    ``DeprecationWarning`` (#632; the alias is removed at pyramids-core 0.90.0)."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        src = get_source(ugrid_mesh("face"))
    offenders = [str(w.message) for w in caught if "data_vars" in str(w.message)]
    assert not offenders, (
        f"mesh source read through the deprecated data_vars alias: {offenders}"
    )
    assert src.metadata("variable") == "depth", src.metadata("variable")


def test_ugrid_variable_not_carried_is_refused(ugrid_mesh):
    """Naming a variable the mesh does not carry is refused, listing the ones it does."""
    mesh = ugrid_mesh("face")
    with pytest.raises(ValueError, match="is not in this MeshDataset"):
        get_source(mesh, variable="nope")


def test_ugrid_without_data_variables_is_refused(ugrid_mesh):
    """A mesh with no data variables is refused rather than drawn as a blank surface."""
    from pyramids.netcdf.ugrid.dataset import MeshDataset

    mesh = ugrid_mesh("face").mesh
    empty = MeshDataset(mesh=mesh, data_variables={}, global_attributes={})
    with pytest.raises(ValueError, match="no data variables"):
        get_source(empty)


def test_ugrid_variable_on_an_uncolourable_location_is_refused(ugrid_mesh):
    """A variable on an edge is refused: a surface render colours nodes or faces, nothing else."""
    import numpy as np
    from pyramids.netcdf.ugrid.dataset import MeshDataset
    from pyramids.netcdf.ugrid.models import MeshVariable

    mesh = ugrid_mesh("face").mesh
    edged = MeshDataset(
        mesh=mesh,
        data_variables={
            "e": MeshVariable(
                name="e",
                location="edge",
                mesh_name="m",
                shape=(1,),
                _data=np.array([1.0]),
            )
        },
        global_attributes={},
    )
    with pytest.raises(ValueError, match="colours node or face"):
        get_source(edged)


def test_ugrid_explicit_variable_name_is_read(ugrid_mesh):
    """Naming a variable the mesh does carry reads that one, not the first.

    Test scenario:
        The face-located and node-located variables differ in both length and location, so the one that
        was read is identifiable from the result alone.
    """
    from pyramids.netcdf.ugrid.dataset import MeshDataset
    from pyramids.netcdf.ugrid.models import MeshVariable

    face = ugrid_mesh("face")
    both = MeshDataset(
        mesh=face.mesh,
        data_variables={
            "depth": face.variables["depth"],
            "zs": MeshVariable(
                name="zs",
                location="node",
                mesh_name="m",
                shape=(5,),
                _data=np.array([1.0, 2.0, 3.0, 4.0, 5.0]),
            ),
        },
        global_attributes={},
    )
    picked = get_source(both, variable="zs")
    assert picked.location == "node", (
        f"expected the named node variable, got {picked.location!r}"
    )
    assert picked.metadata("variable") == "zs"


def test_fan_values_refuses_a_spread_that_does_not_match_the_triangulation():
    """``_fan_values`` refuses when the connectivity and the fan triangulation disagree.

    Test scenario:
        A defensive guard: a mesh reporting three nodes on its one face (so one fan triangle) while the
        triangulation holds two would otherwise colour the second triangle from whatever numpy broadcast
        left there. Exercised directly with a stub, because pyramids' own meshes cannot disagree.
    """
    from digitalearth.base.sources.extractors import _fan_values

    class _StubConnectivity:
        @staticmethod
        def nodes_per_element():
            return np.array([3])

    class _StubMesh:
        face_node_connectivity = _StubConnectivity()

    values = np.array([10.0])
    stub = _StubMesh()
    triangles = np.zeros((2, 3), dtype=int)
    with pytest.raises(ValueError, match="connectivity and triangulation disagree"):
        _fan_values(values, stub, triangles)


def test_netcdf_two_dimensional_variable_needs_no_slicing():
    """A variable already 2-D is carried through without the band-first slice step.

    Test scenario:
        Covers the other side of the ``z.ndim == 3`` branch: pyramids can hand back a plain ``(H, W)``
        read, which must not be indexed as though it had a leading band axis.
    """
    from digitalearth.base.sources.extractors import _from_netcdf

    class _StubNetCDF:
        variable_names = ["flat"]
        lon = np.array([0.0, 1.0])
        lat = np.array([0.0, 1.0])

        @staticmethod
        def read_array(masked=True, variable=None):
            return np.array([[1.0, 2.0], [3.0, 4.0]])

    src = _from_netcdf(_StubNetCDF(), None, None)
    assert src.z.values.shape == (2, 2), (
        f"a 2-D read was reshaped: {src.z.values.shape}"
    )
    assert src.z.values.tolist() == [[1.0, 2.0], [3.0, 4.0]]


def test_pinned_variable_keeps_the_identity_the_style_matcher_reads():
    """A pinned subset resolves to the same variable identity as naming it on the container (review H1).

    Test scenario:
        The two sides are built differently on purpose — one threads ``variable=`` through the extractor,
        the other pins the subset first — and must agree. They did not: the pinned side recorded no
        variable name, so the style matcher fell back and silently restyled the map (coolwarm -> viridis).
    """
    from pyramids.dataset import GeoReference
    from pyramids.netcdf import NetCDF

    from digitalearth.base.autostyle import auto_style

    geo = GeoReference(top_left_corner=(0.0, 10.0), cell_size=1.0, epsg=4326)
    nc = NetCDF.from_array(
        np.full((1, 4, 4), 5.0, dtype="float32"),
        geo_ref=geo,
        variable_name="temperature",
    )
    threaded = get_source(nc, variable="temperature")
    pinned = get_source(nc.get_variable("temperature"))
    assert (
        pinned.metadata("variable") == threaded.metadata("variable") == "temperature"
    ), f"the pinned subset lost its name: {pinned.metadata('variable', None)!r}"
    assert auto_style(pinned).get("cmap") == auto_style(threaded).get("cmap"), (
        "the pinned subset styles differently from the same variable named on the container"
    )


def test_pinned_variable_is_named_in_an_out_of_range_band_message():
    """An out-of-range slice on a pinned subset names the variable, not "the pinned variable"."""
    from pyramids.dataset import GeoReference
    from pyramids.netcdf import NetCDF

    geo = GeoReference(top_left_corner=(0.0, 10.0), cell_size=1.0, epsg=4326)
    pinned = NetCDF.from_array(
        np.stack([np.zeros((4, 4)), np.ones((4, 4))]).astype("float32"),
        geo_ref=geo,
        variable_name="tp",
    ).get_variable("tp")
    with pytest.raises(ValueError, match=r"variable 'tp'"):
        get_source(pinned, band=9)


@pytest.mark.parametrize("location", ["face", "node"])
def test_ugrid_temporal_variable_draws_one_step(ugrid_mesh, location):
    """A variable with a leading time axis reduces to a single step instead of failing raw (review H4).

    Args:
        ugrid_mesh: Factory for the two-face mesh.
        location: Where the variable sits.

    Test scenario:
        ``masked_values`` keeps a UGRID variable's full ``(n_time, n_elements)`` shape, which is the normal
        shape of model output. The face case raised a bare numpy broadcast error; the node case built a
        Source whose ``z`` was 2-D, against that class's own documented contract, and died inside
        matplotlib.
    """
    src = get_source(ugrid_mesh(location, steps=3))
    assert src.z.values.ndim == 1, (
        f"expected one step, got z with shape {src.z.values.shape}"
    )
    expected = src.n_triangles if location == "face" else src.x.values.size
    assert src.z.values.size == expected, (
        f"expected {expected} values for {location}-located data, got {src.z.values.size}"
    )


def test_ugrid_band_selects_the_step(ugrid_mesh):
    """``band=`` picks the time step on a mesh, the 1-based index the raster and NetCDF paths use.

    Test scenario:
        Each step is offset by 100, so the values say which step was drawn. Step 3 of the face variable is
        ``[210, 220]``, spread over the quad's two fan triangles and the lone triangle.
    """
    first = get_source(ugrid_mesh("face", steps=3), band=1).z.values
    third = get_source(ugrid_mesh("face", steps=3), band=3).z.values
    assert first.tolist() == [10.0, 10.0, 20.0], f"step 1 wrong: {first.tolist()}"
    assert third.tolist() == [210.0, 210.0, 220.0], f"step 3 wrong: {third.tolist()}"


def test_ugrid_step_out_of_range_is_refused(ugrid_mesh):
    """A step the mesh variable does not carry is refused by name, not answered with the first."""
    mesh = ugrid_mesh("face", steps=3)
    with pytest.raises(ValueError, match="out of range"):
        get_source(mesh, band=9)


def test_netcdf_four_dimensional_variable_is_refused():
    """A variable with more than one extra axis is refused, not stored 4-D on a 2-D Source (review M5).

    Test scenario:
        pyramids keeps every band dimension, so a ``(time, level, lat, lon)`` variable — an ERA5
        pressure-levels read — arrives 4-D. ``band`` addresses one leading axis, so it cannot name a field
        in such an array; it used to be dropped without a word and the 4-D array stored as if it were a
        field. Exercised with a stub, since the message is about the shape, not about any driver.
    """
    from digitalearth.base.sources.extractors import _from_netcdf

    class _FourDimensional:
        variable_names = ["t"]
        lon = np.arange(6.0)
        lat = np.arange(6.0)

        @staticmethod
        def read_array(masked=True, variable=None):
            return np.zeros((2, 3, 6, 6))

    stub = _FourDimensional()
    with pytest.raises(ValueError, match="4-D array"):
        _from_netcdf(stub, None, None, band=2)


def test_netcdf_multislice_notice_names_the_count_when_the_first_is_drawn(caplog):
    """Drawing the first of several slices is noted with the count; naming another is not.

    Args:
        caplog: pytest log capture.

    Test scenario:
        The notice is keyed on the slice *drawn*, not on whether the caller named it. Keyed on "named
        nothing" it could not fire from any public entry point — every tier builder forwards an int
        default — so a 24-step forecast drew step 1 in silence (round-2 M1). It is worded as a statement
        rather than advice, which is what round-1 L1 objected to: a caller who passed ``band=1`` is told
        how many slices there are, not told to pass what they just passed.
    """
    import logging

    nc = _slice_valued_netcdf()
    with caplog.at_level(logging.WARNING):
        get_source(nc)
    assert "carries 3 slices" in caplog.text, (
        f"the slice count should be named: {caplog.text!r}"
    )
    assert "pass band=" not in caplog.text, (
        "the notice states a fact; it does not advise"
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        get_source(nc, band=3)
    assert caplog.text == "", (
        f"another slice was named, so there is nothing to note: {caplog.text!r}"
    )


def test_fan_values_refuses_triangles_not_grouped_by_face():
    """A fan triangulation that is not face-major is refused, not matched up by position (review L9).

    Test scenario:
        The count guard alone cannot see a reorder: the same number of triangles grouped differently would
        paint every face with another face's value. Fan triangulation cuts from each face's first vertex,
        so each group leads with its own face's first node — which is what this checks. Exercised with a
        stub, because pyramids' own triangulation is face-major.
    """
    from digitalearth.base.sources.extractors import _fan_values

    class _StubConnectivity:
        data = np.array([[0, 1, 2], [3, 4, 5]])

        @staticmethod
        def nodes_per_element():
            return np.array([3, 3])

    class _ReorderedMesh:
        face_node_connectivity = _StubConnectivity()

    values = np.array([10.0, 20.0])
    mesh = _ReorderedMesh()
    reordered = np.array([[3, 4, 5], [0, 1, 2]])
    with pytest.raises(ValueError, match="not grouped by face index"):
        _fan_values(values, mesh, reordered)


def test_mesh_step_refuses_a_flat_variable_of_the_wrong_length():
    """A 1-D mesh variable that does not have one value per element is refused by name.

    Test scenario:
        The mesh says how many faces or nodes it has, so a variable of any other length cannot be matched
        to it — colouring would be a guess about which element each value belongs to.
    """
    from digitalearth.base.sources.extractors import _mesh_step

    values = np.arange(5.0)
    with pytest.raises(ValueError, match="holds 5 values"):
        _mesh_step(values, "variable 'depth'", DEFAULT_BAND, 2)


def test_mesh_step_refuses_a_shape_it_cannot_reduce():
    """A variable whose last axis is not the element axis is refused, not reduced on a guess.

    Test scenario:
        ``(n_elements, n_time)`` is the transpose of what a step reduction expects, and a 3-D variable has
        more axes than ``band`` can address. Both have to be named rather than silently indexed.
    """
    from digitalearth.base.sources.extractors import _mesh_step

    transposed = np.zeros((2, 3))
    with pytest.raises(ValueError, match="cannot reduce to one value per element"):
        _mesh_step(transposed, "variable 'depth'", DEFAULT_BAND, 5)
    layered = np.zeros((3, 4, 2))
    with pytest.raises(ValueError, match="cannot reduce to one value per element"):
        _mesh_step(layered, "variable 'depth'", DEFAULT_BAND, 2)


def test_pinned_variable_units_come_from_its_band_when_its_metadata_has_none():
    """A pinned subset's unit is read off its band, as the container path reads its resolved ``unit``.

    Test scenario:
        A subset carries no per-variable metadata entry for the variable it already is, so the CF
        attributes come from the subset itself — and the unit pyramids resolves onto the band was being
        skipped on that path, leaving a pinned variable unitless where a named one is not (round-2 L2).
        Exercised with a stub, because a unit cannot be attached to a synthetic variable here.
    """
    from types import SimpleNamespace

    from digitalearth.base.sources.extractors import _netcdf_attributes

    class _SubsetWithBandUnit:
        global_attributes: dict = {}
        bands = SimpleNamespace(band_units=["K"])
        metadata = None

    attributes = _netcdf_attributes(_SubsetWithBandUnit(), "t2m", True)
    assert attributes.get("units") == "K", (
        f"the band's unit should be folded in: {attributes}"
    )
