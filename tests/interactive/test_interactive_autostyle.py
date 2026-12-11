"""DI.12 — autostyle defaults + Source ingestion + quickplot(backend="interactive") wiring.

Confirms the interactive builders pull their colormap from ``autostyle.auto_style`` when not overridden,
accept bare ``Source`` objects, and that ``quickplot(backend="interactive")`` returns an InteractiveMap.
Runs in the ``interactive`` pixi env.
"""

import numpy as np
import pytest

from digitalearth.base.sources import Source
from digitalearth.base.sources.dimension import DimensionInfo
from digitalearth.interactive import InteractiveMap

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")


@pytest.fixture
def m() -> InteractiveMap:
    """A map already in EPSG:3857 so a bare Source needs no reprojection."""
    return InteractiveMap(crs=3857)


def _source(variable: str) -> Source:
    """A tiny 3857 raster Source carrying a variable name (drives the autostyle lookup)."""
    z = DimensionInfo(np.arange(6.0).reshape(2, 3), "z")
    x = DimensionInfo(np.array([0.0, 1.0, 2.0]), "x")
    y = DimensionInfo(np.array([0.0, 1.0]), "y")
    return Source(z, x, y, crs=3857, metadata={"variable": variable})


def _polygon_fc():
    """A polygon FeatureCollection built by buffering the point fixture (numeric 'fid' column)."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson").copy()
    fc["geometry"] = fc.geometry.buffer(500.0)
    return fc


class TestAutostyleDefaults:
    """``image`` resolves its colormap from ``auto_style`` when ``cmap`` is not given (DI.12)."""

    def test_temperature_variable_picks_magics_cmap(self, m):
        from digitalearth.base.autostyle import auto_style

        src = _source("t2m")
        expected = auto_style(src)["cmap"]
        m.field(src)
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style["cmap"] == expected, (
            f"autostyle cmap not applied: {style.get('cmap')} != {expected}"
        )

    def test_unknown_variable_falls_back_to_viridis(self, m):
        m.field(_source("totally-unknown-field"))
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style["cmap"] == "viridis", f"fallback cmap wrong: {style.get('cmap')}"

    def test_explicit_cmap_overrides_autostyle(self, m):
        m.field(_source("t2m"), cmap="bone")
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style["cmap"] == "bone", "explicit cmap must win over autostyle"


class TestSourceIngestion:
    """The builders accept a bare ``Source`` (decoupled from Dataset/FeatureCollection)."""

    def test_image_accepts_bare_source(self, m):
        src = _source("rain")
        m.field(src)
        assert isinstance(m.layers[0], hv.Image)
        x_samples = m.layers[0].dimension_values("x", expanded=False)
        assert np.allclose(np.sort(x_samples), src.x.values), (
            "Source coords must pass through"
        )

    def test_source_input_matches_dataset_input(self, m, dataset):
        """A Source extracted from the dataset renders the same element type as the dataset."""
        from digitalearth.base.sources import get_source

        src = get_source(dataset.spatial.to_crs(3857))
        InteractiveMap(crs=3857).field(src)
        m.field(dataset)
        assert isinstance(m.layers[0], hv.Image)


class TestQuickplotBackend:
    """``quickplot(backend="interactive")`` dispatch (DX.1 data half)."""

    def test_raster_returns_interactive_map(self, dataset):
        from digitalearth.api import quickplot

        out = quickplot(dataset, crs=dataset.epsg, backend="interactive")
        assert isinstance(out, InteractiveMap), (
            f"expected InteractiveMap, got {type(out)}"
        )
        assert isinstance(out.layers[0], hv.Image)

    def test_vector_returns_interactive_points(self):
        from pyramids.feature import FeatureCollection

        from digitalearth.api import quickplot

        fc = FeatureCollection.read_file("tests/data/points.geojson")
        out = quickplot(fc, backend="interactive")
        assert isinstance(out, InteractiveMap)
        assert isinstance(out.layers[0], gv.Points)

    def test_matplotlib_backend_still_returns_static_map(self, dataset):
        from digitalearth.api import quickplot
        from digitalearth.static import Map

        out = quickplot(dataset, crs=dataset.epsg)
        assert isinstance(out, Map), "default backend must remain the static Map"

    def test_unknown_backend_raises(self, dataset):
        from digitalearth.api import quickplot

        with pytest.raises(ValueError, match="unknown backend"):
            quickplot(dataset, backend="webgl")

    def test_an_unknown_kind_is_refused_rather_than_drawn_as_an_image(self, dataset):
        """Round-2 review M7 — a renderer this tier does not have must not fall back to ``image``.

        Args:
            dataset: The raster to draw.

        Test scenario:
            ``_raster_kind.get(kind, "image")`` swallowed any unknown name, so
            ``quickmap(ds, backend="interactive", kind="bogus")`` returned a map with an image layer and no
            complaint — while the matplotlib backend raised for the same call. ``kind`` is one of the six
            parameters the refusal gate exists for, and it was checked against the *backend* but never
            against the set of renderers that backend actually has.
        """
        from digitalearth.api import quickmap

        # `dataset.epsg` is a pyramids property, read above the block: a raise from *it* would satisfy
        # the block and leave the `kind=` refusal under test unreached.
        epsg = dataset.epsg
        with pytest.raises(ValueError) as excinfo:
            quickmap(dataset, crs=epsg, backend="interactive", kind="bogus")
        message = str(excinfo.value)
        assert "kind='bogus'" in message, message
        assert "'contourf'" in message, (
            f"the message must list the renderers this tier does have: {message}"
        )
        assert "'image'" not in message.split(";")[0], (
            f"the refused kind must not be excused as 'image': {message}"
        )

    @pytest.mark.parametrize(
        ("kind", "expected"),
        [
            ("auto", "Image"),
            ("imshow", "Image"),
            ("contourf", "Polygons"),
            ("pcolormesh", "QuadMesh"),
        ],
    )
    def test_every_named_renderer_still_dispatches(self, dataset, kind, expected):
        """The guard must not disturb the renderers this tier really has.

        Args:
            dataset: The raster to draw.
            kind: A renderer name the interactive tier maps.
            expected: The HoloViews/GeoViews element type it produces.
        """
        from digitalearth.api import quickmap

        out = quickmap(dataset, crs=dataset.epsg, backend="interactive", kind=kind)
        assert type(out.layers[0]).__name__ == expected, type(out.layers[0]).__name__

    def test_colorbar_false_drops_colorbar_on_data_layer(self, dataset):
        """quickplot(backend="interactive", colorbar=False) toggles the colorbar off (L2)."""
        from digitalearth.api import quickplot

        out = quickplot(
            dataset, crs=dataset.epsg, backend="interactive", colorbar=False
        )
        plot = hv.Store.lookup_options("bokeh", out.layers[0], "plot").kwargs
        assert plot["colorbar"] is False, "colorbar=False must reach the data layer"

    def test_colorbar_true_keeps_builder_default(self, dataset):
        """The default colorbar=True leaves the builder's colorbar in place."""
        from digitalearth.api import quickplot

        out = quickplot(dataset, crs=dataset.epsg, backend="interactive")
        plot = hv.Store.lookup_options("bokeh", out.layers[0], "plot").kwargs
        assert plot.get("colorbar") is not False, "default must keep the colorbar"

    def test_polygon_without_column_draws_polygons(self):
        """A polygon FeatureCollection with no column dispatches to polygons()."""
        from digitalearth.api import quickplot

        fc = _polygon_fc()
        out = quickplot(fc, backend="interactive")
        assert isinstance(out.layers[0], gv.Polygons), f"got {type(out.layers[0])}"

    def test_polygon_with_column_draws_choropleth(self):
        """A polygon FeatureCollection with a column dispatches to choropleth()."""
        from digitalearth.api import quickplot

        fc = _polygon_fc()
        out = quickplot(fc, backend="interactive", column="fid")
        element = out.layers[0]
        assert isinstance(element, gv.Polygons), f"got {type(element)}"
        assert [d.name for d in element.vdims] == ["fid"], (
            "choropleth must bind the column"
        )

    def test_empty_featurecollection_raises(self):
        """An empty FeatureCollection has nothing to draw → ValueError."""
        from pyramids.feature import FeatureCollection

        from digitalearth.api import quickplot

        fc = FeatureCollection.read_file("tests/data/points.geojson")
        empty = fc.iloc[0:0]
        with pytest.raises(ValueError, match="empty FeatureCollection"):
            quickplot(empty, backend="interactive")

    def test_null_geometry_rows_are_dropped_before_the_geoviews_handoff(self):
        """A polygon FC with a null-geometry row renders its polygons and reprs without crashing (#624).

        Test scenario:
            The null row reached geoviews, whose ``geom_length`` reads ``geom_type`` off ``None`` while
            bokeh computes the data range — so the map built fine and then raised ``AttributeError:
            'NoneType' object has no attribute 'geom_type'`` at display time, inside ``_repr_mimebundle_``.
            The null row is now dropped before the handoff, so two polygons plus one null draw as
            ``gv.Polygons`` and the repr produces a mime bundle rather than raising.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import Polygon

        from digitalearth.api import quickplot

        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"name": ["A", "B", "C"]},
                geometry=[
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
                    None,
                ],
                crs="EPSG:4326",
            )
        )
        out = quickplot(fc, backend="interactive")
        assert isinstance(out.layers[0], gv.Polygons), f"got {type(out.layers[0])}"
        bundle = out._repr_mimebundle_()
        assert bundle, "the repr must produce a mime bundle, not raise on the null row"

    def test_an_all_null_featurecollection_is_rejected_as_empty(self):
        """When every row is null the interactive tier raises the clear "empty" refusal, not a crash (#624).

        Test scenario:
            Dropping the null rows empties the collection, and ``_input_kind`` rejects an empty
            ``FeatureCollection`` with a message that says nothing can be drawn — the interactive mirror of
            the 3-D tier's all-null test, so the two tiers' behaviour is pinned symmetrically.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection

        from digitalearth.api import quickplot

        fc = FeatureCollection(
            gpd.GeoDataFrame({"name": ["A"]}, geometry=[None], crs="EPSG:4326")
        )
        with pytest.raises(ValueError, match="empty FeatureCollection"):
            quickplot(fc, backend="interactive")

    def test_a_null_row_in_the_middle_leaves_a_non_contiguous_index_and_still_reprs(
        self,
    ):
        """A middle null leaves a gap in the index (``[0, 2]``); the choropleth + repr must not assume 0..n.

        Test scenario:
            The other null tests put the null row last, so the surviving index stays contiguous and never
            exercises a hole in it. With the null in the middle the filtered index is ``[0, 2]``; bind a
            ``column`` so the choropleth carries per-row values keyed to that index, and force the render via
            ``_repr_mimebundle_`` — this pins that geoviews gets a frame it can length/range without a
            positional-vs-label mismatch (#624).
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import Polygon

        from digitalearth.api import quickplot

        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"name": ["A", "B", "C"], "val": [1.0, 2.0, 3.0]},
                geometry=[
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    None,
                    Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
                ],
                crs="EPSG:4326",
            )
        )
        out = quickplot(fc, backend="interactive", column="val")
        assert isinstance(out.layers[0], gv.Polygons), f"got {type(out.layers[0])}"
        assert out._repr_mimebundle_(), (
            "the repr must produce a bundle over a non-contiguous index"
        )

    def test_empty_geometry_rows_are_dropped_like_null_ones(self):
        """An empty geometry (``POLYGON EMPTY``) is dropped like a null row, so the rest renders and reprs (#624).

        Test scenario:
            An empty geometry is not null (``isna()`` is ``False``), so a null-only filter kept it. The
            interactive tier tolerates it at render today, but dropping undrawable rows (null *or* empty)
            keeps the two tiers consistent — the one real polygon is what draws, and the repr produces a
            bundle.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely import wkt
        from shapely.geometry import Polygon

        from digitalearth.api import quickplot

        fc = FeatureCollection(
            gpd.GeoDataFrame(
                {"name": ["A", "B"]},
                geometry=[
                    Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                    wkt.loads("POLYGON EMPTY"),
                ],
                crs="EPSG:4326",
            )
        )
        out = quickplot(fc, backend="interactive")
        assert isinstance(out.layers[0], gv.Polygons), f"got {type(out.layers[0])}"
        assert out._repr_mimebundle_(), "the repr must produce a bundle"

    def test_unsupported_type_raises_typeerror(self):
        """A type that is neither Dataset nor FeatureCollection → TypeError."""
        from digitalearth.api import quickplot

        with pytest.raises(TypeError, match="cannot draw"):
            quickplot([1, 2, 3], backend="interactive")

    def test_basemap_adds_tile_layer_beneath(self, dataset):
        """basemap=True prepends a Web-Mercator tile layer beneath the data."""
        from digitalearth.api import quickplot

        out = quickplot(dataset, crs=3857, backend="interactive", basemap=True)
        assert type(out.layers[0]).__name__ in {
            "WMTS",
            "Tiles",
        }, f"basemap must add a tile layer first, got {type(out.layers[0])}"

    def test_coastlines_overlays_feature(self, dataset):
        """coastlines=True overlays a Natural-Earth feature on top of the data."""
        from digitalearth.api import quickplot

        out = quickplot(dataset, crs=3857, backend="interactive", coastlines=True)
        assert len(out.layers) >= 2, "coastlines must add a layer on top of the data"
