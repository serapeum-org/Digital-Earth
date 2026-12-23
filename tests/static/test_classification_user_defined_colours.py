"""Tests for PAR-A1 (named UserDefined scheme) and PAR-A4 (category->colour dict)."""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import pytest
from shapely.geometry import Polygon

from digitalearth.base.symbology import categorical_cmap_from_mapping
from digitalearth.static import Map


def _square(x: float) -> Polygon:
    """A unit square at horizontal offset ``x``."""
    return Polygon([(x, 0), (x + 1, 0), (x + 1, 1), (x, 1)])


@pytest.fixture
def polys(tmp_path):
    """A path-backed polygon FeatureCollection with a numeric and a categorical column."""
    path = tmp_path / "poly.geojson"
    gpd.GeoDataFrame(
        {
            "v": [5.0, 15.0, 25.0],
            "kind": ["a", "b", "a"],
            "geometry": [_square(0), _square(1), _square(2)],
        },
        crs="EPSG:4326",
    ).to_file(str(path), driver="GeoJSON")
    return str(path)


class TestUserDefinedScheme:
    """PAR-A1 — the mapclassify-familiar UserDefined name + bins."""

    def test_named_user_defined_with_bins(self, polys):
        """scheme='user_defined' + bins routes to the edge-list path and draws."""
        m = Map(crs=4326)
        m.choropleth(polys, "v", scheme="user_defined", bins=[0, 10, 20, 30])
        assert m.artist() is not None
        m.close()

    def test_user_defined_case_and_separator_insensitive(self, polys):
        """'UserDefined' and 'user-defined' are accepted too."""
        for spelling in ("UserDefined", "user-defined"):
            m = Map(crs=4326)
            m.choropleth(polys, "v", scheme=spelling, bins=[0, 10, 20, 30])
            m.close()

    def test_user_defined_without_bins_refused(self, polys):
        """The named form with no bins is refused, pointing at the edge-list form."""
        m = Map(crs=4326)
        with pytest.raises(ValueError, match="bins="):
            m.choropleth(polys, "v", scheme="user_defined")
        m.close()

    def test_edge_list_still_works(self, polys):
        """The existing explicit-edges form is unchanged."""
        m = Map(crs=4326)
        m.choropleth(polys, "v", scheme=[0, 10, 20, 30])
        assert m.artist() is not None
        m.close()


class TestCategoryColourMapping:
    """PAR-A4 — an explicit {category: colour} dict for a categorical map."""

    def test_compiler_orders_by_category(self):
        """categorical_cmap_from_mapping lines colours up with the sorted categories."""
        cmap = categorical_cmap_from_mapping(["b", "a", "b"], {"a": "red", "b": "blue"})
        assert cmap(0) == (1.0, 0.0, 0.0, 1.0)  # 'a' -> red (sorts first)
        assert cmap(1) == (0.0, 0.0, 1.0, 1.0)  # 'b' -> blue

    def test_missing_category_refused(self):
        """A data category absent from the mapping is refused by name."""
        with pytest.raises(ValueError, match="'c'"):
            categorical_cmap_from_mapping(["a", "c"], {"a": "red"})

    def test_no_categories_refused(self):
        """All-null values (no categories to colour) is refused rather than building an empty colormap."""
        with pytest.raises(ValueError, match="no non-null values"):
            categorical_cmap_from_mapping([None, None], {"a": "red"})

    def test_choropleth_accepts_colour_dict(self, polys):
        """choropleth(scheme='categorical', cmap={cat: colour}) draws without the old unhashable-dict error."""
        m = Map(crs=4326)
        m.choropleth(
            polys, "kind", scheme="categorical", cmap={"a": "red", "b": "blue"}
        )
        assert m.artist() is not None
        m.close()
