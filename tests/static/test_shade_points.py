"""Tests for PAR-H3 big-data density shading — the datashader aggregation module.

The datashader call itself is not installed in the coverage CI envs (it rides the optional ``[datashade]``
extra), so these cover the parts that do not need it: the north-up/empty-mask grid finalisation, the aggregation
validator, and the lazy-import guard (which, with datashader absent, takes its real error path here).
"""

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import Point

from digitalearth.base.spec import FigureSpec
from digitalearth.static import Map
from digitalearth.static.render import datashade


@pytest.fixture
def points_path(tmp_path):
    """A path-backed, EPSG:4326 point collection with bounds (0, 0, 2, 1), a numeric and a string column."""
    path = tmp_path / "pts.geojson"
    gpd.GeoDataFrame(
        {
            "pop": [10.0, 50.0, 90.0],
            "label": ["a", "b", "c"],
            "geometry": [Point(0, 0), Point(1, 1), Point(2, 0)],
        },
        crs="EPSG:4326",
    ).to_file(str(path), driver="GeoJSON")
    return str(path)


@pytest.fixture
def fake_shade(monkeypatch):
    """Replace the datashader aggregation with a deterministic 2x2 grid, recording the call's ranges."""
    calls: dict = {}

    def _fake(
        x, y, *, values=None, agg="count", width=800, height=600, x_range, y_range
    ):
        calls["x_range"] = x_range
        calls["y_range"] = y_range
        calls["agg"] = agg
        calls["has_values"] = values is not None
        return np.array([[1.0, 2.0], [3.0, 4.0]])

    monkeypatch.setattr("digitalearth.static.builders.vector.shade_points", _fake)
    return calls


class TestFinalizeGrid:
    """Tests for `_finalize_grid` — datashader's south-first grid to a north-up, empty-blanked one."""

    def test_count_flips_and_masks_zeros(self):
        """A count grid is flipped north-up and its zero bins become NaN."""
        raw = np.array([[0.0, 2.0], [3.0, 0.0]])
        out = datashade._finalize_grid(raw, mask_empty=True)
        assert np.isnan(out[0, 1]), out
        assert out[0, 0] == 3.0, out
        assert out[1, 1] == 2.0, out

    def test_value_reduction_keeps_real_zeros(self):
        """A value reduction only flips; a real 0.0 survives and only pre-existing NaNs stay blank."""
        raw = np.array([[0.0, np.nan], [5.0, 1.0]])
        out = datashade._finalize_grid(raw, mask_empty=False)
        assert out[0, 0] == 5.0, out
        assert out[1, 0] == 0.0, out
        assert np.isnan(out[1, 1]), out


class TestResolveAgg:
    """Tests for `_resolve_agg` — the aggregation-name validator (no datashader needed)."""

    def test_count_is_legal_without_values(self):
        """`count` needs no value column."""
        assert datashade._resolve_agg("count", has_values=False) is None

    def test_value_agg_needs_a_column(self):
        """A value reduction with no column names points()'s column= as the fix."""
        with pytest.raises(ValueError, match="give points\\(\\) a column="):
            datashade._resolve_agg("mean", has_values=False)

    def test_unknown_agg_lists_the_choices(self):
        """An unknown reduction is refused, listing the valid names."""
        with pytest.raises(ValueError, match="unknown shade agg 'median'"):
            datashade._resolve_agg("median", has_values=True)


class TestRequireDatashader:
    """Tests for the lazy-import guard — datashader is absent in this env, so the error path is real."""

    def test_missing_datashader_names_the_extra(self):
        """With datashader not installed, the guard raises an ImportError naming the [datashade] extra."""
        with pytest.raises(ImportError, match="digitalearth\\[datashade\\]"):
            datashade._require_datashader()

    def test_shade_points_validates_agg_before_touching_datashader(self):
        """A bad agg is refused by the validator before the (missing) datashader import is reached."""
        with pytest.raises(ValueError, match="unknown shade agg"):
            datashade.shade_points(
                [0.0], [0.0], agg="median", x_range=(0.0, 1.0), y_range=(0.0, 1.0)
            )


class TestPointsShadeBuilder:
    """Tests for `Map.points(shade=True)` — the builder's validation and recorded description."""

    def test_refuses_the_per_marker_channels(self, points_path):
        """A density image has no markers, so size=/size_column=/scheme= are refused by name."""
        m = Map(crs=4326)
        for bad in (
            {"size": 5.0},
            {"size_column": "pop"},
            {"scheme": "quantiles", "column": "pop"},
        ):
            with pytest.raises(ValueError, match="shade=True draws a density image"):
                m.points(points_path, shade=True, **bad)
        m.close()

    def test_refuses_a_value_agg_without_a_column(self, points_path):
        """`agg="mean"` reduces a column, so it is refused at build time when none is named."""
        m = Map(crs=4326)
        with pytest.raises(ValueError, match="give points\\(\\) a column="):
            m.points(points_path, shade=True, agg="mean")
        m.close()

    def test_refuses_a_column_with_the_default_count(self, points_path):
        """column= with the default agg="count" is contradictory — count ignores the column — so it is refused.

        Without this, the drawer would colour by counts but label the colorbar with the column, discarding the
        column's values silently (review M1).
        """
        m = Map(crs=4326)
        with pytest.raises(
            ValueError, match="agg='count' counts points and ignores column"
        ):
            m.points(points_path, column="pop", shade=True)
        m.close()

    def test_records_the_shade_recipe(self, points_path, fake_shade):
        """The layer is described with via="shade" and the aggregation props."""
        m = Map(crs=4326)
        m.points(
            points_path, shade=True, agg="count", shade_width=256, shade_height=128
        )
        layer = list(m.figure_spec.layers)[-1]
        assert layer.kind == "points", layer.kind
        assert layer.symbology.props["via"] == "shade", layer.symbology.props
        assert layer.symbology.props["width"] == 256, layer.symbology.props
        assert layer.symbology.props["height"] == 128, layer.symbology.props
        m.close()


class TestPointsShadeDraw:
    """Tests for drawing `points(shade=True)` — the datashader call is mocked by `fake_shade`."""

    def test_draws_an_image_at_the_point_bounds(self, points_path, fake_shade):
        """The shaded grid is drawn as an AxesImage framed to the point cloud's bounds (0, 2, 0, 1)."""
        m = Map(crs=4326)
        m.points(points_path, shade=True)
        image = m.artist()
        assert list(image.get_extent()) == [0.0, 2.0, 0.0, 1.0], image.get_extent()
        # The datashader canvas was framed to exactly those bounds.
        assert fake_shade["x_range"] == (0.0, 2.0), fake_shade
        assert fake_shade["y_range"] == (0.0, 1.0), fake_shade
        assert fake_shade["agg"] == "count", fake_shade
        m.close()

    def test_value_agg_passes_the_column_values(self, points_path, fake_shade):
        """A value reduction hands the column values to the aggregator."""
        m = Map(crs=4326)
        m.points(points_path, column="pop", shade=True, agg="mean")
        assert fake_shade["agg"] == "mean", fake_shade
        assert fake_shade["has_values"] is True, fake_shade
        m.close()

    def test_log_scale_builds_a_log_norm(self, points_path, fake_shade):
        """scale="log" normalises the density logarithmically (reusing the field path's SMF-3 helper)."""
        from matplotlib.colors import LogNorm

        m = Map(crs=4326)
        m.points(points_path, shade=True, scale="log")
        assert isinstance(m.artist().norm, LogNorm), type(m.artist().norm)
        m.close()

    def test_cmap_and_opacity_are_forwarded(self, points_path, fake_shade):
        """cmap and opacity reach the shaded image like any field (opacity is applied as on field())."""
        m = Map(crs=4326)
        m.points(points_path, shade=True, cmap="viridis", opacity=0.5)
        # cmap is reported by the image; opacity reaches the artist the same way field() applies it (not via
        # AxesImage.get_alpha, which reads None for a field too), so only cmap is asserted here.
        assert m.artist().get_cmap().name == "viridis", m.artist().get_cmap().name
        m.close()

    def test_missing_extra_surfaces_end_to_end(self, points_path):
        """points(shade=True) surfaces the actionable [datashade] ImportError when datashader is absent.

        Exercises the headline path end-to-end (builder -> drawer -> shade_points -> _require_datashader),
        not just the guard in isolation (review R2-M2). Unmocked, so it needs datashader absent — the
        coverage/dev envs it runs in; skipped where the extra is installed.
        """
        import importlib.util

        if importlib.util.find_spec("datashader") is not None:
            pytest.skip(
                "datashader is installed; the missing-extra path cannot be exercised here"
            )
        m = Map(crs=4326)
        with pytest.raises(ImportError, match="digitalearth\\[datashade\\]"):
            m.points(points_path, shade=True)
        m.close()

    def test_non_numeric_column_is_refused_by_name(self, points_path, fake_shade):
        """A value reduction over a string column is refused by name, not left to crash in the aggregator.

        Mirrors draw_scatter's `_require_numeric_ramp` guard (review R2-M1): without it the column coerced to
        float and died with a bare "could not convert string to float".
        """
        m = Map(crs=4326)
        with pytest.raises(ValueError, match="column='label' holds"):
            m.points(points_path, column="label", shade=True, agg="mean")
        m.close()

    def test_round_trip_preserves_the_shade_recipe(self, points_path, fake_shade):
        """shade + agg + canvas survive figure_spec -> to_dict -> from_dict -> redraw."""
        m = Map(crs=4326)
        m.points(points_path, shade=True, shade_width=320)
        data = m.figure_spec.to_dict()
        m.close()
        m2 = Map.from_figure(FigureSpec.from_dict(data))
        m2.render()
        layer = list(m2.figure_spec.layers)[-1]
        assert layer.symbology.props["via"] == "shade", layer.symbology.props
        assert layer.symbology.props["width"] == 320, layer.symbology.props
        assert list(m2.artist().get_extent()) == [0.0, 2.0, 0.0, 1.0], (
            m2.artist().get_extent()
        )
        m2.close()


class TestPointsShadeRealDatashader:
    """End-to-end with the real datashader (skipped unless the [datashade] extra is installed)."""

    def test_aggregates_a_real_cloud_to_an_image(self, points_path):
        """With datashader present, a real aggregation draws an AxesImage at the point bounds."""
        pytest.importorskip("datashader")
        m = Map(crs=4326)
        m.points(points_path, shade=True, shade_width=64, shade_height=64)
        assert list(m.artist().get_extent()) == [0.0, 2.0, 0.0, 1.0], (
            m.artist().get_extent()
        )
        m.close()
