"""DI.5 — vector fields, flow & labels (vectorfield / streamlines / barbs / text / labels).

Element-type, subsampling and CRS assertions plus mpl-backend render smokes for the matplotlib-only
barbs. Runs in the `interactive` pixi env; every test `importorskip`s geoviews.
"""

import numpy as np
import pytest

from digitalearth.interactive import InteractiveMap
from digitalearth.interactive.builders.flowlines import flow_lines

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")


@pytest.fixture
def m():
    """Yield a fresh Web-Mercator map for each test, closing it on the way out.

    The object registry is process-global and holds strong references, so a map that is never closed
    keeps the data it drew for the rest of the session.

    Yields:
        The map.
    """
    interactive_map = InteractiveMap()
    yield interactive_map
    interactive_map.close()


@pytest.fixture(scope="module")
def uv():
    """Two single-band pyramids Datasets (u, v) sharing the acc4000 grid."""
    from pyramids.dataset import Dataset

    base = Dataset.read_file("examples/data/acc4000.tif")
    return base, base  # same grid; values identical is fine for structural tests


class TestVectorField:
    """``vectorfield`` — u/v arrows via gv.VectorField.from_uv (recipe I6)."""

    def test_registers_gv_vectorfield(self, m, uv):
        u, v = uv
        out = m.vectorfield(u, v)
        assert out is m, "vectorfield() must chain"
        assert isinstance(m.layers[0], gv.VectorField), f"got {type(m.layers[0])}"

    def test_density_subsamples_the_grid(self, m, uv):
        u, v = uv
        m.vectorfield(u, v, density=1.0)
        m.vectorfield(u, v, density=0.25)
        dense = len(m.layers[0])
        sparse = len(m.layers[1])
        assert sparse < dense, (
            f"lower density must mean fewer arrows: {sparse} !< {dense}"
        )

    def test_invalid_density_raises(self, m, uv):
        u, v = uv
        with pytest.raises(ValueError, match="density must be in"):
            m.vectorfield(u, v, density=0.0)

    def test_magnitude_colour_recorded(self, m, uv):
        u, v = uv
        m.vectorfield(u, v, color_by="magnitude", cmap="plasma")
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert style["color"] == "Magnitude"
        assert style["cmap"] == "plasma"

    def test_no_colour_when_color_by_none(self, m, uv):
        u, v = uv
        m.vectorfield(u, v, color_by=None)
        style = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert "color" not in style or style.get("color") != "Magnitude"


def _flow(east, north, epsg=4326):
    """The two components of a flow on a grid of 40 by 20 cells of one degree, given as arrays or as one number."""
    from pyramids.dataset import Dataset, GeoReference

    place = GeoReference(geo=(0, 1, 0, 20, 0, -1), epsg=epsg)
    return tuple(
        Dataset.from_array(
            np.broadcast_to(np.asarray(part, dtype="float32"), (20, 40)).copy(),
            geo_ref=place,
            no_data_value=-9999,
        )
        for part in (east, north)
    )


def _pieces(m) -> list:
    """The corners of everything the layer drawn last is made of."""
    return [piece.array([0, 1]) for piece in m.layers[-1].split()]


def _lines(m) -> list:
    """The lines of that layer, without the arrow heads, which have three corners."""
    return [corners for corners in _pieces(m) if len(corners) > 3]


class TestStreamlines:
    """`streamlines` follows the flow from cell to cell and draws where it goes."""

    def test_a_constant_flow_gives_straight_parallel_lines(self):
        """Three to the east for every one to the north, everywhere."""
        m = InteractiveMap(crs=4326).streamlines(*_flow(3.0, 1.0))
        lines = _lines(m)
        assert isinstance(m.layers[0], hv.Path)
        assert len(lines) > 5
        for corners in lines:
            steps = np.diff(corners, axis=0)
            assert steps[:, 1] / steps[:, 0] == pytest.approx(1 / 3, rel=0.01)

    def test_a_turning_flow_is_followed_round(self):
        """Water that turns about the middle of the grid keeps its distance from it."""
        y, x = np.mgrid[9.5:-10.5:-1, -19.5:20.5:1]
        m = InteractiveMap(crs=4326).streamlines(*_flow(-y, x))
        for corners in _lines(m):
            away = np.hypot(corners[:, 0] - 20, corners[:, 1] - 10)
            assert np.ptp(away) < 0.6

    def test_an_arrow_head_points_downstream(self):
        """A flow to the west has its tips on the western side of their barbs."""
        m = InteractiveMap(crs=4326).streamlines(*_flow(-1.0, 0.0))
        heads = [corners for corners in _pieces(m) if len(corners) == 3]
        assert len(heads) == len(_lines(m))
        for barb, tip, other in heads:
            assert tip[0] < barb[0] == pytest.approx(other[0])

    @pytest.mark.parametrize("x_sign", [1, -1])
    @pytest.mark.parametrize("y_sign", [1, -1])
    def test_the_direction_the_grid_is_written_in_does_not_matter(self, x_sign, y_sign):
        """A raster may start in any of its corners, and the flow still runs the same way."""
        x, y = np.arange(8.0)[::x_sign], np.arange(8.0)[::y_sign]
        shear = np.broadcast_to(1 + y[:, None], (8, 8))
        lines = flow_lines(x, y, shear, np.zeros((8, 8)), density=0.3)
        assert lines
        assert all(line[-1, 0] > line[0, 0] for line in lines)

    def test_missing_cells_stop_a_line(self):
        """Nothing is drawn across a hole in the data."""
        east = np.ones((20, 40))
        east[:, 15:25] = -9999
        m = InteractiveMap(crs=4326).streamlines(*_flow(east, 0.0))
        for corners in _lines(m):
            inside = (corners[:, 0] > 17) & (corners[:, 0] < 23)
            assert not inside.any()

    def test_a_flow_without_a_value_draws_nothing(self):
        """There is no line to follow, which is not an error."""
        m = InteractiveMap(crs=4326).streamlines(*_flow(-9999, -9999))
        assert _pieces(m) == [] or not any(map(len, _pieces(m)))
        hv.render(m.render())

    def test_the_live_map_draws_them(self):
        """The lines are geometry, so no detour through the other engine is needed."""
        m = InteractiveMap(crs=4326).streamlines(*_flow(3.0, 1.0), color="red")
        (renderer,) = hv.render(m.render()).renderers
        assert type(renderer.glyph).__name__ == "MultiLine"
        assert renderer.glyph.line_color == "red"
        assert len(renderer.data_source.data["xs"]) > 5

    def test_a_projected_map_draws_them_too(self):
        """A path knows its CRS, and lands where the projection puts it."""
        m = InteractiveMap(crs=4326).streamlines(*_flow(3.0, 1.0), density=0.25)
        axes = hv.render(m.projection("Robinson").render(), backend="matplotlib").axes
        assert axes[0].get_xlim()[1] > 1_000_000

    def test_a_lower_density_draws_fewer_lines(self):
        """The spacing of the lines, not the grid the flow is read from."""
        close = InteractiveMap(crs=4326).streamlines(*_flow(3.0, 1.0), density=1.0)
        wide = InteractiveMap(crs=4326).streamlines(*_flow(3.0, 1.0), density=0.25)
        assert 0 < len(_lines(wide)) < len(_lines(close)) / 2

    @pytest.mark.parametrize("density", [0.001, 0.05, 0.066, 0.07])
    def test_the_lowest_densities_still_draw_a_line(self, density):
        """The integrator needs two cells each way, however far apart the lines should be."""
        m = InteractiveMap(crs=4326).streamlines(*_flow(3.0, 1.0), density=density)
        assert _lines(m)

    @pytest.mark.parametrize("density", [0.0, 1.5])
    def test_a_density_outside_its_range_is_refused(self, density):
        """The same range as the other flow layers take."""
        m, flow = InteractiveMap(crs=4326), _flow(3.0, 1.0)
        with pytest.raises(ValueError, match="density must be in"):
            m.streamlines(*flow, density=density)

    def test_a_grid_of_one_row_is_refused_with_a_reason(self):
        """A line needs a neighbour to go to on both axes."""
        from pyramids.dataset import Dataset, GeoReference

        place = GeoReference(geo=(0, 1, 0, 20, 0, -1), epsg=4326)
        row = Dataset.from_array(np.ones((1, 4)), geo_ref=place, no_data_value=-1)
        m = InteractiveMap(crs=4326)
        with pytest.raises(ValueError, match="two rows and two columns"):
            m.streamlines(row, row)


class TestStreamlinesAndBarbs:
    """`barbs` — matplotlib-backend flow renders."""

    def test_barbs_register_or_clear_error(self, m, uv):
        u, v = uv
        if hasattr(gv, "WindBarbs"):
            m.barbs(u, v)
            assert type(m.layers[0]).__name__ == "WindBarbs"
        else:  # pragma: no cover - GeoViews build without WindBarbs
            with pytest.raises(ImportError, match="WindBarbs"):
                m.barbs(u, v)

    def test_barbs_density_subsamples(self, m, uv):
        """barbs exposes density for parity with vectorfield/streamlines (N1)."""
        u, v = uv
        if not hasattr(
            gv, "WindBarbs"
        ):  # pragma: no cover - GeoViews without WindBarbs
            pytest.skip("GeoViews build without WindBarbs")
        m.barbs(u, v, density=1.0)
        m.barbs(u, v, density=0.25)
        assert len(m.layers[1]) < len(m.layers[0]), (
            "lower density must mean fewer barbs"
        )

    def test_barbs_density_out_of_range_raises(self, m, uv):
        """density outside (0, 1] is rejected before building the element."""
        u, v = uv
        if not hasattr(
            gv, "WindBarbs"
        ):  # pragma: no cover - GeoViews without WindBarbs
            pytest.skip("GeoViews build without WindBarbs")
        with pytest.raises(ValueError, match="density must be in"):
            m.barbs(u, v, density=0.0)

    def test_streamlines_mpl_render_smoke(self, m, uv, tmp_path):
        u, v = uv
        out = tmp_path / "stream.png"
        m.streamlines(u, v).save(str(out))
        assert out.exists() and out.stat().st_size > 0


class TestTextAndLabels:
    """``text`` / ``labels`` — annotations reprojected through pyramids."""

    def test_text_reprojects_lonlat_to_display_crs(self, m):
        m.text(12.5, 41.9, "Rome")
        element = m.layers[0]
        assert isinstance(element, gv.Text), f"got {type(element)}"
        from pyramids.feature.geometry import reproject_coordinates

        (x,), (y,) = reproject_coordinates([12.5], [41.9], from_crs=4326, to_crs=3857)
        assert element.x == pytest.approx(x, rel=1e-6)
        assert element.y == pytest.approx(y, rel=1e-6)

    def test_text_already_display_crs_passes_through(self, m):
        m.text(1_391_493.6, 5_146_011.7, "X", crs=3857)
        assert m.layers[0].x == pytest.approx(1_391_493.6, rel=1e-6)

    def test_text_in_a_differently_spelled_display_crs_is_not_transformed(self, mocker):
        """Coordinates already in the display CRS skip the transform, however the CRS is spelled (#287)."""
        transform = mocker.patch("pyramids.feature.geometry.reproject_coordinates")
        xy = InteractiveMap(crs=3857)._to_display_xy(
            1_391_493.6, 5_146_011.7, "EPSG:3857"
        )
        assert transform.call_count == 0, (
            "the coordinates were transformed into their own CRS"
        )
        assert xy == ([1_391_493.6], [5_146_011.7]), xy

    def test_labels_from_feature_column(self, m):
        from pyramids.feature import FeatureCollection

        fc = FeatureCollection.read_file("tests/data/points.geojson")
        m.labels(fc, "fid")
        element = m.layers[0]
        assert isinstance(element, gv.Labels), f"got {type(element)}"
        assert "fid" in [d.name for d in element.vdims]

    def test_text_style_opts_reach_the_annotation(self, m):
        """An annotation's recorded style has to be applied to the element the drawer builds.

        Args:
            m: A fresh Web-Mercator map.

        Test scenario:
            `text` is drawn from its description now — the builder records `x`, `y`, `s` and the
            caller's options, and `draw_text` rebuilds the `gv.Text` from them. The checks above assert
            the placement, which a drawer that ignored the recorded options would still get right, so
            the styling needs its own check.
        """
        m.text(12.5, 41.9, "Rome", text_color="red")
        style = hv.Store.lookup_options("bokeh", m.layers[-1], "style").kwargs
        assert style.get("text_color") == "red", (
            f"text opts not applied: {style.get('text_color')}"
        )

    def test_label_style_opts_reach_the_labels_element(self, m):
        """The same question for the per-feature labels, whose drawer styles a different element.

        Args:
            m: A fresh Web-Mercator map.

        Test scenario:
            `draw_labels` builds its `gv.Labels` from explicit display-CRS x/y/text arrays and then
            applies the recorded options. Both halves are needed: the column check above passes on an
            unstyled element, and this one passes on a mis-projected one.
        """
        from pyramids.feature import FeatureCollection

        fc = FeatureCollection.read_file("tests/data/points.geojson")
        m.labels(fc, "fid", text_font_size="14pt")
        style = hv.Store.lookup_options("bokeh", m.layers[-1], "style").kwargs
        assert style.get("text_font_size") == "14pt", (
            f"label opts not applied: {style.get('text_font_size')}"
        )

    def test_labels_missing_column_raises(self, m):
        from pyramids.feature import FeatureCollection

        fc = FeatureCollection.read_file("tests/data/points.geojson")
        with pytest.raises(KeyError, match="nope"):
            m.labels(fc, "nope")

    def test_labels_render_under_bokeh_after_reproject(self):
        """Labels built from reprojected points must render under bokeh.

        Regression: handing GeoViews the geometry GeoDataFrame mis-projected the points at render
        (a boolean-mask length mismatch). Building from explicit display-CRS x/y arrays fixes it. The
        construct-only test above could not catch a render-time failure.
        """
        from pyramids.feature import FeatureCollection

        fc = FeatureCollection.read_file("tests/data/points.geojson")  # EPSG:32618
        m = InteractiveMap(crs=3857)  # forces a reproject through pyramids
        m.points(fc).labels(fc, "fid")
        hv.renderer("bokeh").get_plot(m.render())  # raises if the element mis-projects


class TestGraph:
    """``graph`` / ``flow`` — network / origin-destination flows (DI.15, recipe I9)."""

    @pytest.fixture
    def nodes(self):
        import geopandas as gpd

        return gpd.GeoDataFrame(
            {"id": [0, 1, 2]},
            geometry=gpd.points_from_xy([-9e6, -8.5e6, -8e6], [4e6, 4.5e6, 4e6]),
            crs="EPSG:3857",
        )

    def test_graph_registers_gv_graph(self, m, nodes):
        edges = [(0, 1, 5.0), (1, 2, 3.0)]
        m.graph(nodes, edges, weight="weight")
        assert isinstance(m.layers[0], gv.Graph), f"got {type(m.layers[0])}"

    def test_flow_is_graph_alias(self, m, nodes):
        m.flow(nodes, [(0, 1), (1, 2)])
        assert isinstance(m.layers[0], gv.Graph)

    def test_bundled_graph_datashades(self, m, nodes):
        m.graph(nodes, [(0, 1), (1, 2)], bundle=True)
        assert isinstance(m.layers[0], (hv.RGB, hv.DynamicMap)), (
            f"got {type(m.layers[0])}"
        )

    def test_weight_on_weightless_edges_draws_unweighted(self, m, nodes):
        """weight= on 2-tuple edges draws unweighted (logged, not a crash) — L2."""
        m.graph(nodes, [(0, 1), (1, 2)], weight="weight")
        element = m.layers[0]
        assert isinstance(element, gv.Graph)
        assert "weight" not in [d.name for d in element.vdims]
