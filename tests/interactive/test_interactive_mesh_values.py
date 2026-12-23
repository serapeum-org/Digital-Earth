"""A mesh is filled by its values, placed by its CRS, contoured and measured."""

import json

import numpy as np
import pytest

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")

from bokeh.models import ColorBar, HoverTool  # noqa: E402
from loguru import logger  # noqa: E402

import digitalearth  # noqa: E402
from digitalearth.base.spec import FigureSpec  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402
from digitalearth.interactive.charts.charts import mesh_quality  # noqa: E402

#: 0 and 2 degrees east in Web Mercator metres, the extent of the shared two-face mesh.
WEST, EAST = 0.0, 222638.98


def _values(layer, name):
    """Return the value of each drawn triangle."""
    return layer.dimension_values(name).tolist()


def _levels(layer, name):
    """Return the levels a contour layer draws; HoloViews puts a NaN between two lines."""
    values = layer.dimension_values(name)
    return set(values[np.isfinite(values)])


def _figure(interactive_map):
    """Return the Bokeh figure the map draws."""
    return hv.render(interactive_map.render())


@pytest.fixture
def triangles():
    """A `MeshDataset` of two right triangles in EPSG:3857, with a value on each node."""
    from pyramids.netcdf.ugrid import MeshDataset

    return MeshDataset.from_arrays(
        node_x=np.array([0.0, 1.0, 1.0, 0.0]),
        node_y=np.array([0.0, 0.0, 1.0, 1.0]),
        face_node_connectivity=np.array([[0, 1, 2], [0, 2, 3]]),
        data={"level": np.array([0.0, 1.0, 2.0, 3.0])},
        data_locations={"level": "node"},
        epsg=3857,
    )


class TestValues:
    """Each triangle is filled by its value."""

    def test_a_face_value_covers_every_triangle_of_its_face(self, ugrid_mesh):
        """The quad is cut in two, and both halves keep its value."""
        m = InteractiveMap().trimesh(ugrid_mesh("face", epsg=3857))
        assert _values(m.layers[0], "depth") == [10.0, 10.0, 20.0]

    def test_a_node_value_is_averaged_over_the_triangle(self, triangles):
        """The mean of 0, 1, 2 and of 0, 2, 3."""
        m = InteractiveMap().trimesh(triangles)
        assert _values(m.layers[0], "level") == pytest.approx([1.0, 5 / 3])

    def test_quickmap_draws_the_values_with_one_colour_bar(self, ugrid_mesh):
        """The one-call map hands the values over, and its key can be switched off."""
        mesh = ugrid_mesh("face", epsg=3857)
        shown = digitalearth.quickmap(mesh, backend="interactive")
        hidden = digitalearth.quickmap(mesh, backend="interactive", colorbar=False)
        assert len(_figure(shown).select({"type": ColorBar})) == 1
        assert len(_figure(hidden).select({"type": ColorBar})) == 0

    def test_the_triangles_are_filled_and_the_tooltip_shows_the_value(self, ugrid_mesh):
        """The fill follows the value; the triangle's node numbers stay out of the tooltip."""
        figure = _figure(InteractiveMap().trimesh(ugrid_mesh("face", epsg=3857)))
        graph = next(r for r in figure.renderers if hasattr(r, "edge_renderer"))
        fill = graph.edge_renderer.glyph.fill_color.transform
        assert (fill.low, fill.high) == (10.0, 20.0)
        (hover,) = figure.select({"type": HoverTool})
        assert [label for label, _ in hover.tooltips] == ["depth"]

    def test_the_edges_are_drawn_when_asked(self, ugrid_mesh):
        """`show_edges` outlines the triangles in black."""
        mesh = ugrid_mesh("face", epsg=3857)
        figure = _figure(InteractiveMap().trimesh(mesh, show_edges=True))
        graph = next(r for r in figure.renderers if hasattr(r, "edge_renderer"))
        assert graph.edge_renderer.glyph.line_color == "black"

    def test_otherwise_a_triangle_is_outlined_in_its_own_colour(self, ugrid_mesh):
        """The outline follows the same colour scale as the fill, so no seam shows."""
        mesh = ugrid_mesh("face", epsg=3857)
        figure = _figure(InteractiveMap().trimesh(mesh, cmap="magma", clim=(0, 50)))
        graph = next(r for r in figure.renderers if hasattr(r, "edge_renderer"))
        glyph = graph.edge_renderer.glyph
        fill, line = glyph.fill_color.transform, glyph.line_color.transform
        assert (line.low, line.high) == (fill.low, fill.high) == (0, 50)
        assert line.palette == fill.palette

    def test_the_callers_style_wins(self, ugrid_mesh):
        """An option the builder sets for itself can still be overridden."""
        mesh = ugrid_mesh("face", epsg=3857)
        figure = _figure(InteractiveMap().trimesh(mesh, edge_line_color="red"))
        graph = next(r for r in figure.renderers if hasattr(r, "edge_renderer"))
        assert graph.edge_renderer.glyph.line_color == "red"

    def test_a_variable_is_chosen_by_name(self, ugrid_mesh):
        """`value_column` names a mesh variable as it names a point column."""
        mesh = ugrid_mesh("face", epsg=3857, second=True)
        m = InteractiveMap().trimesh(mesh, value_column="roughness")
        assert _values(m.layers[0], "roughness") == [30.0, 30.0, 40.0]

    def test_a_step_is_chosen_by_band(self, ugrid_mesh):
        """A variable with a time axis is drawn at one step."""
        m = InteractiveMap().trimesh(ugrid_mesh("face", epsg=3857, steps=3), band=2)
        assert _values(m.layers[0], "depth") == [110.0, 110.0, 120.0]

    @pytest.mark.parametrize(
        "location, values, drawn",
        [
            ("face", [1.0, 2.0], [1.0, 1.0, 2.0]),
            ("face", [1.0, 2.0, 3.0], [1.0, 2.0, 3.0]),
            ("node", [0.0, 3.0, 3.0, 0.0, 3.0], [2.0, 1.0, 3.0]),
        ],
    )
    def test_a_bare_mesh_takes_the_callers_numbers(
        self, ugrid_mesh, location, values, drawn
    ):
        """One per face, per triangle or per node."""
        mesh = ugrid_mesh("face").mesh
        m = InteractiveMap().trimesh(mesh, values=np.array(values), location=location)
        assert _values(m.layers[0], "value") == drawn

    def test_the_callers_numbers_win_over_the_variables(self, ugrid_mesh):
        """And the mesh's CRS is still used."""
        mesh = ugrid_mesh("face", epsg=4326)
        m = InteractiveMap().trimesh(mesh, values=[7.0, 8.0], location="face")
        assert _values(m.layers[0], "value") == [7.0, 7.0, 8.0]
        assert m.layers[0].nodes.range(0) == pytest.approx((WEST, EAST))

    def test_points_are_filled_by_their_column(self):
        """A triangulated point layer is coloured too."""
        import geopandas as gpd

        frame = gpd.GeoDataFrame(
            {"v": [0.0, 3.0, 6.0]},
            geometry=gpd.points_from_xy([0, 1, 0], [0, 0, 1]),
            crs=3857,
        )
        m = InteractiveMap().trimesh(frame, value_column="v")
        assert _values(m.layers[0], "v") == [3.0]
        with pytest.raises(ValueError, match="value_column="):
            m.trimesh(frame, values=[1.0, 2.0, 3.0])

    def test_a_missing_value_stays_missing(self, ugrid_mesh):
        """It is drawn in the no-data colour and left out of the range."""
        mesh = ugrid_mesh("face", epsg=3857)
        m = InteractiveMap().trimesh(mesh, values=[np.nan, 4.0], location="face")
        assert np.isnan(_values(m.layers[0], "value")).tolist() == [True, True, False]

    def test_a_name_a_bare_mesh_cannot_hold_is_refused(self, ugrid_mesh):
        """Rather than drawn as a wireframe without a word."""
        mesh = ugrid_mesh("face").mesh
        m = InteractiveMap()
        with pytest.raises(ValueError, match="carries none"):
            m.trimesh(mesh, value_column="depth")

    def test_a_large_mesh_is_averaged_not_counted(self, ugrid_mesh):
        """Rasterized, the pixels hold the values."""
        mesh = ugrid_mesh("face", epsg=3857)
        m = InteractiveMap().trimesh(mesh, rasterize=True)
        image = m.layers[0][()]
        assert np.nanmin(image.dimension_values(2)) == 10.0
        assert np.nanmax(image.dimension_values(2)) == 20.0


class TestPlacement:
    """The mesh is moved to the display CRS through pyramids."""

    def test_a_lonlat_mesh_lands_in_metres(self, ugrid_mesh):
        """Two degrees east is 222.6 km, not 2 metres."""
        m = InteractiveMap().trimesh(ugrid_mesh("face", epsg=4326))
        assert m.layers[0].nodes.range(0) == pytest.approx((WEST, EAST))

    def test_a_mesh_without_a_crs_is_drawn_as_given_and_says_so(self, ugrid_mesh):
        """The coordinates are kept, and the log names the CRS assumed."""
        messages = []
        sink = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            m = InteractiveMap().trimesh(ugrid_mesh("face"))
        finally:
            logger.remove(sink)
        assert m.layers[0].nodes.range(0) == (0.0, 2.0)
        assert [text for text in messages if "taken to be in 3857" in text]

    def test_a_triangle_the_crs_cannot_place_is_dropped(self, ugrid_mesh):
        """And the values of the others stay on their own triangles."""
        mesh = ugrid_mesh("face", node_x=[0.0, 1.0, 1.0, np.inf, 2.0], epsg=4326)
        m = InteractiveMap().trimesh(mesh)
        assert _values(m.layers[0], "depth") == [10.0, 20.0]
        assert len(m.layers[0].nodes) == 4

    def test_a_mesh_that_lands_nowhere_is_skipped(self, ugrid_mesh):
        """As every other layer of this tier is."""
        mesh = ugrid_mesh("face", node_x=[np.inf] * 5, epsg=4326)
        assert InteractiveMap().trimesh(mesh).layers == []


class TestTheDescription:
    """A figure carries what the mesh was coloured by."""

    def test_the_values_survive_writing_the_layer_down(self, ugrid_mesh):
        """The caller's array is written as a list, and drawn from it again."""
        mesh = ugrid_mesh("face", epsg=3857)
        m = InteractiveMap().trimesh(mesh, values=np.array([7.0, 8.0]), location="face")
        (layer,) = m.figure_spec.layers
        written = json.loads(json.dumps(layer.to_dict()))
        assert written["symbology"]["props"]["values"] == [7.0, 8.0]
        m._layer_held.clear()
        again = m._renderer.draw_layer(m.figure_spec, layer.id).element
        assert _values(again, "value") == [7.0, 7.0, 8.0]

    @pytest.mark.parametrize(
        "values", [np.array([np.nan, 8.0]), np.ma.masked_equal([-9999.0, 8.0], -9999.0)]
    )
    def test_a_missing_value_is_written_as_missing(self, ugrid_mesh, values):
        """Not as the number behind the mask, nor as a NaN, which JSON has no word for."""
        m = InteractiveMap().trimesh(
            ugrid_mesh("face", epsg=3857), values=values, location="face"
        )
        (layer,) = m.figure_spec.layers
        assert layer.to_dict()["symbology"]["props"]["values"] == [None, 8.0]
        m._layer_held.clear()
        again = m._renderer.draw_layer(m.figure_spec, layer.id).element
        assert np.isnan(_values(again, "value")).tolist() == [True, True, False]


class TestContours:
    """`contours` traces lines on the mesh itself."""

    def test_the_asked_level_is_traced_in_the_display_crs(self, ugrid_mesh):
        """A lon/lat mesh gives lines in metres, named after the variable."""
        m = InteractiveMap().contours(ugrid_mesh("node", epsg=4326), levels=[2.5])
        layer = m.layers[0]
        assert isinstance(layer, gv.Contours)
        assert _levels(layer, "zs") == {2.5}
        assert layer.range(0)[1] > 1000

    def test_an_interval_is_read_off_the_values(self, triangles):
        """Every whole level strictly inside 0 to 3."""
        m = InteractiveMap().contours(triangles, interval=1.0)
        assert _levels(m.layers[0], "level") == {1.0, 2.0}

    def test_a_step_is_chosen_by_band(self, ugrid_mesh):
        """The third step holds 201 to 205."""
        mesh = ugrid_mesh("node", epsg=3857, steps=3)
        m = InteractiveMap().contours(mesh, band=3, levels=[202.5])
        assert _levels(m.layers[0], "zs") == {202.5}

    def test_filled_bands_are_refused(self, triangles):
        """The message names the builder that fills a mesh."""
        m = InteractiveMap()
        with pytest.raises(ValueError, match="trimesh"):
            m.contours(triangles, filled=True)
        assert m.layers == []

    def test_a_level_outside_the_values_is_refused(self, triangles):
        """The message gives the range."""
        m = InteractiveMap()
        with pytest.raises(ValueError, match="from 0 to 3"):
            m.contours(triangles, levels=[50.0])

    @pytest.mark.parametrize("missing", [-9999.0, np.nan])
    @pytest.mark.parametrize("location", ["node", "face"])
    def test_a_missing_value_is_left_out_not_traced(self, missing, location):
        """A no-data number would add levels in the thousands, and a NaN would stop the tracing."""
        from pyramids.netcdf.ugrid import MeshDataset

        gx, gy = np.meshgrid(np.arange(6.0), np.arange(6.0))
        corner = (np.arange(5)[:, None] * 6 + np.arange(5)).ravel()
        quads = np.stack([corner, corner + 1, corner + 7, corner + 6], axis=1)
        values = (gx + gy).ravel() if location == "node" else gx.ravel()[corner]
        values[14 if location == "node" else 12] = missing
        mesh = MeshDataset.from_arrays(
            gx.ravel(),
            gy.ravel(),
            quads,
            data={"depth": values},
            data_locations={"depth": location},
            epsg=3857,
        )
        mesh.variables["depth"].nodata = -9999.0
        layer = InteractiveMap().contours(mesh).layers[0]
        assert min(_levels(layer, "depth")) >= 0
        assert max(_levels(layer, "depth")) <= 10

    def test_a_node_with_no_place_takes_its_faces_with_it(self, ugrid_mesh):
        """Its coordinates would otherwise stretch the view without end."""
        mesh = ugrid_mesh("node", node_x=[0.0, 1.0, 1.0, np.inf, 2.0], epsg=3857)
        layer = InteractiveMap().contours(mesh, levels=[3.5]).layers[0]
        assert np.isfinite(layer.range(0)).all()

    def test_a_mesh_with_no_value_at_all_is_refused(self, ugrid_mesh):
        """There is nothing left to trace."""
        mesh = ugrid_mesh("face", epsg=3857)
        mesh.variables["depth"]._data = np.array([np.nan, np.nan])
        m = InteractiveMap()
        with pytest.raises(ValueError, match="no face of the mesh"):
            m.contours(mesh, levels=[1.0])

    def test_a_mesh_without_a_crs_is_contoured_as_given(self, ugrid_mesh):
        """The rule `trimesh` follows, with the same warning."""
        messages = []
        sink = logger.add(messages.append, level="WARNING", format="{message}")
        try:
            m = InteractiveMap().contours(ugrid_mesh("node"), levels=[2.5])
        finally:
            logger.remove(sink)
        assert m.layers[0].range(0)[1] <= 2.0
        assert messages[0].startswith("contours: the mesh declares no CRS")

    def test_a_mesh_without_variables_is_refused(self, ugrid_mesh):
        """There is nothing to trace."""
        mesh = ugrid_mesh("face").variables.drop_variables(["depth"])
        m = InteractiveMap()
        with pytest.raises(ValueError, match="no variable"):
            m.contours(mesh)


class TestMeshQuality:
    """`mesh_quality` shows how the faces spread."""

    def test_the_areas_are_counted(self, ugrid_mesh):
        """A unit square and a triangle of half that."""
        chart = mesh_quality(ugrid_mesh("face"), bins=2)
        assert chart.dimension_values(1).tolist() == [1, 1]
        assert chart.range(0) == (0.5, 1.0)

    def test_the_shapes_are_scored_from_a_bare_mesh(self, triangles):
        """Two equal right triangles share one bin."""
        chart = mesh_quality(triangles.mesh, metric="aspect_ratio", bins=1)
        assert chart.dimension_values(1).tolist() == [2]

    def test_an_unknown_metric_is_refused(self, triangles):
        """The message lists the ones there are."""
        with pytest.raises(ValueError, match="aspect_ratio"):
            mesh_quality(triangles, metric="skew")
