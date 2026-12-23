"""Reading the map: a popup, a selection, a line across it and the values in view."""

import json

import numpy as np
import pytest

hv = pytest.importorskip("holoviews")
pn = pytest.importorskip("panel")
gpd = pytest.importorskip("geopandas")

from bokeh.models import CustomJS, HoverTool, Label, TapTool  # noqa: E402
from pyramids.dataset import Dataset, GeoReference  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402

from digitalearth.base.chartdata import SelectionSummary  # noqa: E402
from digitalearth.base.rowfilter import RangeFilter  # noqa: E402
from digitalearth.interactive import GroundRadius, InteractiveMap, SizeBy  # noqa: E402


@pytest.fixture
def frame():
    """Three wells in lon/lat."""
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"depth": [5.0, 10.0, 30.0], "well name": ["Alpha", "Beta", "Gamma"]},
            geometry=gpd.points_from_xy([0, 1, 2], [0, 1, 2]),
            crs=4326,
        )
    )


@pytest.fixture
def wells(frame):
    """A map of them."""
    return InteractiveMap().points(frame, name="wells")


@pytest.fixture
def ramp():
    """A raster in EPSG:3857 whose value is the number of its column, 100 metres a cell."""
    values = np.tile(np.arange(20.0), (10, 1))
    return Dataset.from_array(
        values,
        geo_ref=GeoReference(geo=(0.0, 100.0, 0.0, 1000.0, 0.0, -100.0), epsg=3857),
    )


def _popups(interactive_map):
    """Return the fields each click tool of the drawn map shows."""
    figure = hv.render(interactive_map.render())
    tools = [tool for tool in figure.toolbar.tools if isinstance(tool, TapTool)]
    scripts = [tool.callback for tool in tools if isinstance(tool.callback, CustomJS)]
    return [[name for name, *_ in script.args["fields"]] for script in scripts]


class TestPopup:
    """`popup` shows a clicked feature's fields, without a server."""

    def test_every_field_is_shown_unless_some_are_named(self, wells):
        """The geometry is not one of them."""
        assert _popups(wells.popup()) == [["depth", "well name"]]
        assert _popups(wells.popup(["depth"])) == [["depth"]]

    def test_the_page_can_read_every_field_it_shows(self, frame):
        """Also one the layer's colour does not use, and one with a space in its name."""
        m = InteractiveMap().points(frame, column="depth").popup(["well name"])
        figure = hv.render(m.render())
        script = next(
            t.callback for t in figure.toolbar.tools if isinstance(t, TapTool)
        )
        ((_, key, _),) = script.args["fields"]
        assert list(script.args["source"].data[key]) == ["Alpha", "Beta", "Gamma"]

    def test_a_date_is_told_from_a_number(self, frame):
        """The page gets both as numbers."""
        frame["seen"] = gpd.pd.date_range("2024-01-01", periods=3)
        m = InteractiveMap().points(frame).popup(["depth", "seen"])
        figure = hv.render(m.render())
        script = next(
            t.callback for t in figure.toolbar.tools if isinstance(t, TapTool)
        )
        assert [is_date for *_, is_date in script.args["fields"]] == [False, True]

    def test_it_is_in_a_saved_page(self, wells, tmp_path):
        """The label and the script travel with it."""
        page = wells.popup().save(tmp_path / "map.html").read_text(encoding="utf-8")
        assert "cb_data.geometries" in page

    def test_several_layers_at_once(self, frame):
        """Each with its own label."""
        m = InteractiveMap().points(frame, name="a").points(frame, name="b")
        m.popup(["depth"], layer=["a", "b"])
        assert _popups(m) == [["depth"], ["depth"]]
        assert len(list(hv.render(m.render()).select({"type": Label}))) == 2

    @pytest.mark.parametrize("size", [SizeBy("depth"), GroundRadius(500)])
    def test_sized_points_have_it_too(self, frame, size):
        """Beside the key of sizes, and on circles."""
        m = InteractiveMap().points(frame, size=size).popup(["well name"])
        assert _popups(m) == [["well name"]]

    def test_it_is_part_of_the_layers_description(self, wells):
        """So a stored figure has it."""
        (layer,) = wells.popup(["depth"]).figure_spec.layers
        written = json.loads(json.dumps(layer.to_dict()))
        assert written["symbology"]["props"]["popup"] == ["depth"]

    def test_what_has_no_features_is_refused(self, wells, dataset):
        """No layer, an unknown column, and a raster."""
        empty = InteractiveMap()
        with pytest.raises(ValueError, match="needs a layer"):
            empty.popup()
        with pytest.raises(KeyError, match="well name"):
            wells.popup(["name"])
        m = InteractiveMap().field(dataset)
        with pytest.raises(ValueError, match="one by one"):
            m.popup()


class TestSelectionPanel:
    """`selectable` describes what is selected and hands it over."""

    def _pick(self, m, layer, index):
        """Draw the map, select glyphs of a layer, and return the summary and the downloaded depths."""
        from holoviews.streams import Selection1D

        hv.render(m.render())
        element = m.layers[m.layer_ids.index(layer)]
        (picked,) = [s for s in Selection1D.registry[element] if type(s) is Selection1D]
        picked.event(index=index)
        summary, download = m.selection_panel
        rows = json.loads(download.callback().read())["features"]
        shown = summary.eval(summary.object)
        return shown, sorted(row["properties"]["depth"] for row in rows)

    def test_the_summary_follows_the_selection(self, wells):
        """Nothing at first, then the numbers of the rows picked."""
        assert wells.selection_panel is None
        wells.selectable("wells", ["depth"])
        shown, rows = self._pick(wells, "wells", [])
        assert "Nothing selected" in shown.object
        assert rows == []
        shown, rows = self._pick(wells, "wells", [1, 2])
        assert "2 selected" in shown[0].object
        assert shown[1].object.loc["depth", "mean"] == 20.0
        assert rows == [10.0, 30.0]

    def test_a_filtered_layer_gives_the_rows_that_are_drawn(self, wells):
        """The first point on the map is not the first row of the table."""
        wells.filter("wells", RangeFilter("depth", low=10)).selectable("wells")
        assert self._pick(wells, "wells", [0])[1] == [10.0]

    def test_circles_are_told_apart_though_the_largest_is_drawn_first(self, frame):
        """The third row is the first circle."""
        m = InteractiveMap().points(frame, size=GroundRadius("depth"), name="w")
        assert self._pick(m.selectable("w"), "w", [0])[1] == [30.0]

    @pytest.mark.parametrize("column", [None, "depth"])
    def test_a_piece_of_a_line_selects_the_line(self, column):
        """Whether it is drawn in one piece or several."""
        lines = FeatureCollection.from_features(
            [
                {
                    "type": "Feature",
                    "properties": {"depth": depth},
                    "geometry": {"type": "LineString", "coordinates": corners},
                }
                for depth, corners in (
                    (1.0, [[0, 0], [1, 1], [2, 0]]),
                    (2.0, [[0, 5], [2, 5]]),
                )
            ],
            crs=3857,
        )
        m = InteractiveMap().lines(lines, column=column, name="w").selectable("w")
        hv.render(m.render())
        glyphs = len(m._drawn_rows["w"].data["source_row"])
        assert self._pick(m, "w", [0])[1] == [1.0]
        assert self._pick(m, "w", [glyphs - 1])[1] == [2.0]

    def test_a_date_can_be_downloaded_and_stays_out_of_nothing(self, frame):
        """As text, and the added column is not in the tooltip."""
        frame["seen"] = gpd.pd.date_range("2024-01-01", periods=3)
        m = InteractiveMap().points(frame, name="wells").selectable("wells")
        assert self._pick(m, "wells", [0])[1] == [5.0]
        written = m.selection_panel[1].callback().read().decode()
        assert "2024-01-01T00:00:00" in written
        hover = [
            t for t in hv.render(m.render()).toolbar.tools if isinstance(t, HoverTool)
        ]
        assert "source_row" not in [label for label, _ in hover[0].tooltips]

    def test_the_layer_gets_the_tools_to_select_with(self, frame):
        """Beside the caller's own."""
        m = InteractiveMap().points(frame, name="wells", tools=["crosshair"])
        m.selectable("wells")
        names = {type(t).__name__ for t in hv.render(m.render()).toolbar.tools}
        assert {
            "BoxSelectTool",
            "LassoSelectTool",
            "CrosshairTool",
            "HoverTool",
        } <= names

    def test_a_column_without_numbers_is_refused(self, wells):
        """Before the panel is built."""
        with pytest.raises(ValueError, match="holds no numbers"):
            wells.selectable("wells", ["well name"])
        with pytest.raises(KeyError, match="deep"):
            wells.selectable("wells", ["deep"])

    def test_the_summary_leaves_missing_values_out(self, frame):
        """Of the numbers, not of the count."""
        frame.loc[0, "depth"] = np.nan
        found = SelectionSummary.of(frame)
        assert (found.count, found.columns["depth"]["sum"]) == (3, 40.0)


class TestLineProfile:
    """`line_profile` plots the values under a line the viewer draws."""

    def _draw(self, curve, xs, ys):
        """Draw a line as the tool does, and return the plotted values."""
        curve.streams[0].event(data={"xs": [xs], "ys": [ys]})
        return curve[()]

    def test_a_raster_is_read_along_the_line(self, ramp):
        """The value is the column, and rises along the line."""
        m = InteractiveMap().field(ramp)
        profile = m.line_profile(ramp).profile_curve
        assert len(profile[()]) == 0
        drawn = self._draw(profile, [50.0, 1850.0], [500.0, 500.0])
        assert drawn.dimension_values("value")[[0, -1]].tolist() == [0.0, 18.0]
        assert drawn.dimension_values("distance")[-1] == pytest.approx(1800, rel=0.01)
        assert "profile-line" in m.layer_ids

    def test_the_line_is_moved_to_the_datas_crs(self, ramp):
        """The map may show it in another."""
        lonlat = ramp.spatial.to_crs(4326)
        profile = InteractiveMap().field(lonlat).line_profile(lonlat).profile_curve
        drawn = self._draw(profile, [250.0, 1650.0], [500.0, 500.0])
        values = drawn.dimension_values("value")
        assert values[-1] - values[0] == pytest.approx(14, abs=1)

    def test_a_missing_value_leaves_a_gap(self):
        """Its no-data number is not a height, inside the raster or beside it."""
        values = np.full((4, 4), 7.0)
        values[:, 1] = -9999.0
        raster = Dataset.from_array(
            values,
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0), epsg=3857),
            no_data_value=-9999.0,
        )
        profile = InteractiveMap().field(raster).line_profile(raster).profile_curve
        drawn = self._draw(profile, [0.1, 3.9], [2.5, 2.5]).dimension_values("value")
        assert np.nanmin(drawn) == 7.0
        assert np.isnan(drawn).any()

    @pytest.mark.parametrize(
        "mesh, asked, read",
        [
            ({"second": True}, {"value_column": "roughness"}, [30.0, 40.0]),
            ({"steps": 2}, {"band": 2}, [110.0, 120.0]),
            ({"location": "node"}, {}, [2.0, 8 / 3, 10 / 3]),
        ],
    )
    def test_the_variable_the_step_and_the_nodes_of_a_mesh(
        self, ugrid_mesh, mesh, asked, read
    ):
        """The same choices as `trimesh` has."""
        data = ugrid_mesh(epsg=3857, **mesh)
        profile = InteractiveMap().trimesh(data).line_profile(data, **asked)
        drawn = self._draw(profile.profile_curve, [0.1, 1.9], [0.45, 0.5])
        assert sorted(set(drawn.dimension_values("value"))) == pytest.approx(
            sorted(read)
        )

    def test_a_new_line_replaces_the_one_before(self, ramp):
        """The tool holds one."""
        from bokeh.models import PolyDrawTool

        m = InteractiveMap().field(ramp).line_profile(ramp)
        (tool,) = hv.render(m.render()).select({"type": PolyDrawTool})
        assert tool.num_objects == 1

    def test_a_mesh_is_read_where_the_line_crosses_it(self, ugrid_mesh):
        """Once per face."""
        mesh = ugrid_mesh("face", epsg=3857)
        profile = InteractiveMap().trimesh(mesh).line_profile(mesh).profile_curve
        drawn = self._draw(profile, [0.1, 1.9], [0.5, 0.5])
        assert sorted(set(drawn.dimension_values("value"))) == [10.0, 20.0]


class TestColourHistogram:
    """`colour_histogram` counts the values in view."""

    def test_it_counts_what_is_in_view(self, ramp):
        """The bars keep their places as the view narrows."""
        m = InteractiveMap().field(ramp, name="dem")
        histogram = m.colour_histogram("dem", bins=19)
        assert histogram[()].dimension_values("count").sum() == 200
        histogram.streams[0].event(x_range=(0.0, 500.0), y_range=(0.0, 1000.0))
        counts = histogram[()].dimension_values("count")
        assert (counts.sum(), len(counts)) == (50, 19)
        assert hv.render(histogram)

    def test_a_view_inside_one_cell_still_has_its_value(self, ramp):
        """No cell has its middle in sight."""
        histogram = InteractiveMap().field(ramp, name="dem").colour_histogram("dem")
        histogram.streams[0].event(x_range=(310.0, 320.0), y_range=(410.0, 420.0))
        assert histogram[()].dimension_values("count").sum() >= 1

    @pytest.mark.parametrize("area", [False, True])
    def test_only_the_features_in_view_are_counted(self, frame, area):
        """Points, and areas that touch the view."""
        m = InteractiveMap()
        if area:
            zones = FeatureCollection(frame.set_geometry(frame.buffer(0.1)))
            m.choropleth(zones, "depth", name="layer")
        else:
            m.points(frame, column="depth", name="layer")
        histogram = m.colour_histogram("layer")
        histogram.streams[0].event(x_range=(5e4, 2.5e5), y_range=(5e4, 1.5e5))
        assert histogram[()].dimension_values("count").sum() == 1

    def test_a_coloured_layer_is_counted_by_its_column(self, frame):
        """On the limits its colours have."""
        m = InteractiveMap().points(frame, column="depth", name="wells", clim=(0, 40))
        counted = m.colour_histogram("wells", bins=4)[()]
        assert counted.dimension_values("count").tolist() == [1, 1, 0, 1]

    @pytest.mark.parametrize("column", [None, "well name"])
    def test_a_layer_without_numbers_is_refused(self, frame, column):
        """One flat colour, or a colour per name."""
        scheme = "categorical" if column else None
        m = InteractiveMap().points(frame, column=column, scheme=scheme, name="wells")
        with pytest.raises(ValueError, match="no values to count"):
            m.colour_histogram("wells")
