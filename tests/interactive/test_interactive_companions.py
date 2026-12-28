"""An overview, a place search, a look through a layer, keys, notes, shared clicks and a dashboard in a file."""

import json

import numpy as np
import pytest

hv = pytest.importorskip("holoviews")
pn = pytest.importorskip("panel")
gpd = pytest.importorskip("geopandas")

from bokeh.models import CustomJS, Plot, RangeTool, TextInput  # noqa: E402
from pyramids.dataset import Dataset, GeoReference  # noqa: E402
from pyramids.feature import FeatureCollection  # noqa: E402

from digitalearth.base.annotations import GeoJSONStore, Note  # noqa: E402
from digitalearth.interactive import (  # noqa: E402
    ColumnControl,
    DashboardSpec,
    InteractiveMap,
    RangeControl,
    share_clicks,
)
from digitalearth.interactive.app.viewcontrols import ViewControl  # noqa: E402


@pytest.fixture
def ramp():
    """A raster in EPSG:3857 of 100 by 100 cells of one metre, whose value is its column."""
    values = np.tile(np.arange(100.0), (100, 1))
    return Dataset.from_array(
        values, geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 100.0, 0.0, -1.0), epsg=3857)
    )


@pytest.fixture
def wells():
    """Three points in EPSG:3857."""
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"depth": [1.0, 2.0, 3.0], "old": [3.0, 2.0, 1.0]},
            geometry=gpd.points_from_xy([10, 50, 90], [10, 50, 90]),
            crs=3857,
        )
    )


class TestGeocoder:
    """A search box on the map."""

    def _box(self, interactive_map):
        """Return the box of the drawn map, and its script."""
        figure = hv.render(interactive_map.render())
        (panel,) = figure.elements
        (box,) = panel.elements
        assert isinstance(box, TextInput)
        (script,) = box.js_property_callbacks["change:value"]
        assert isinstance(script, CustomJS)
        return box, script

    def test_the_box_asks_with_the_callers_key_and_options(self, wells):
        """And moves this figure."""
        m = InteractiveMap().points(wells)
        m.geocoder("k3y", placeholder="Zoek", language="nl", country="nl").scale_bar()
        box, script = self._box(m)
        assert box.placeholder == "Zoek"
        assert script.args["key"] == "k3y"
        assert script.args["options"] == {"language": "nl", "country": "nl"}

    def test_the_key_is_not_in_the_figure(self, wells):
        """A map read back from it has no box."""
        m = InteractiveMap().points(wells).geocoder("k3y")
        assert "k3y" not in str(m.figure_spec.panels[0].to_dict())
        again = InteractiveMap().draw_figure(m.figure_spec)
        assert list(hv.render(again.render()).elements) == []

    def test_a_missing_key_and_another_crs_are_refused(self):
        """The service needs the one, the script the other."""
        m = InteractiveMap()
        with pytest.raises(ValueError, match="MapTiler key"):
            m.geocoder("")
        m = InteractiveMap(crs=4326)
        with pytest.raises(ValueError, match="3857"):
            m.geocoder("k3y")


class TestPeek:
    """A layer seen only round the pointer."""

    def test_the_square_follows_the_pointer(self, ramp):
        """The layer itself is hidden, and one in the middle is shown before the pointer comes."""
        m = InteractiveMap().field(ramp, name="before").field(ramp, name="after")
        m.peek("after", share=0.2)
        assert m.layer_ids == ["before", "after", "after-peek"]
        assert m.get_layer("after").visible is False
        cut = m.layers[-1]
        assert cut[()].range(0) == pytest.approx((40, 60), abs=1)
        cut.streams[0].event(x=20.0, y=80.0)
        assert cut[()].range(0) == pytest.approx((10, 30), abs=1)
        assert hv.render(m.render())

    def test_points_are_cut_too(self, wells):
        """Those in the square."""
        cut = (
            InteractiveMap()
            .points(wells, name="wells")
            .peek("wells", share=0.5)
            .layers[-1]
        )
        cut.streams[0].event(x=10.0, y=10.0)
        assert cut[()].dimension_values("depth").tolist() == [1.0]

    def test_what_cannot_be_cut_is_refused(self, wells):
        """An area, and a share that is none."""
        zones = FeatureCollection(wells.set_geometry(wells.buffer(5)))
        m = InteractiveMap().polygons(zones, name="zones")
        with pytest.raises(ValueError, match="raster or a point layer"):
            m.peek("zones")
        with pytest.raises(ValueError, match="share="):
            m.peek("zones", share=0)


class TestOverview:
    """A small map in the corner of the large one."""

    def test_the_box_in_the_small_map_moves_the_large_one(self, wells):
        """They share the large map's ranges, and the large one keeps its furniture."""
        m = InteractiveMap(width=500, height=400).points(wells).scale_bar()
        assert m.overview_panel is None
        panel = m.overview(position="top-left", share=0.3).overview_panel
        root = panel.get_root()
        (tool,) = root.select({"type": RangeTool})
        figures = list(root.select({"type": type(hv.render(m.render()))}))
        large = next(f for f in figures if f.width == 500)
        small = next(f for f in figures if f.width == 150)
        assert tool.x_range is large.x_range
        assert small.toolbar_location is None
        assert "furniture:scale_bar" in large.tags
        assert panel[1].styles["top"] == "35px"

    @pytest.mark.parametrize("layers", [1, 2])
    def test_the_small_map_shows_everything(self, wells, layers):
        """The large one is framed on a part; a lone layer too."""
        m = InteractiveMap(width=500, height=400)
        for _ in range(layers):
            m.points(wells)
        root = m.set_bounds((0, 0, 30, 30)).overview().overview_panel.get_root()
        (tool,) = root.select({"type": RangeTool})
        small = next(
            f for f in root.select({"type": Plot}) if f.x_range is not tool.x_range
        )
        assert tool.x_range.end <= 60
        assert small.x_range.end >= 90

    def test_the_small_map_is_in_the_crs_of_the_large_one(self, wells):
        """Every layer of it, an element of the caller's own included."""
        gv = pytest.importorskip("geoviews")
        own = gv.Points([(4.0, 50.0), (6.0, 52.0)], crs=gv.util.process_crs(4326))
        m = InteractiveMap(crs=4326).points(wells).add_layer(own).overview()
        drawn = [
            renderer.data_source.data["Longitude"]
            for figure in m.overview_panel.get_root().select({"type": Plot})
            for renderer in figure.renderers
            if "Longitude" in renderer.data_source.data
        ]
        assert [list(x) for x in drawn] == [[4.0, 6.0], [4.0, 6.0]]

    def test_a_projected_map_has_no_overview(self, wells):
        """matplotlib draws it."""
        m = InteractiveMap().points(wells).projection("Robinson")
        with pytest.raises(ValueError, match="projection"):
            m.overview()

    @pytest.mark.parametrize(
        "wrong, named", [({"position": "left"}, "top-left"), ({"share": 0.9}, "share=")]
    )
    def test_what_does_not_fit_is_refused(self, wells, wrong, named):
        """A corner that is none, and a small map that is not small."""
        m = InteractiveMap().points(wells)
        with pytest.raises(ValueError, match=named):
            m.overview(**wrong)


class TestLayerShortcuts:
    """The keys 1 to 9 switch the layers."""

    def test_a_digit_switches_its_layer(self, ramp, wells):
        """And back; a digit without a layer does nothing."""
        m = InteractiveMap().field(ramp, name="dem").points(wells, name="wells")
        m.layer_control().layer_shortcuts()
        keys = m.layer_control_panel[-1]
        toggles = m._layer_toggles
        for digit, left in [(2, ["dem"]), (1, []), (2, ["wells"]), (9, ["wells"])]:
            keys._handle_msg(digit)
            assert toggles.value == left

    def test_it_needs_the_layer_control(self, wells):
        """There is nothing to switch without it."""
        m = InteractiveMap().points(wells)
        with pytest.raises(ValueError, match="layer_control"):
            m.layer_shortcuts()


class TestNotes:
    """Notes are written, changed, taken back and kept."""

    def _put(self, m, xs, ys, texts):
        """Put notes on the map as the drawing tool does."""
        m._note_stream.event(data={"Longitude": xs, "Latitude": ys, "note": texts})

    def _kept(self, path):
        """Return what the file holds."""
        return [note.text for note in GeoJSONStore(path).load()]

    def test_a_note_is_kept_at_its_place(self, wells, tmp_path):
        """In longitude and latitude, whatever the map's CRS."""
        file = tmp_path / "notes.geojson"
        m = InteractiveMap().points(wells).notes(str(file))
        self._put(m, [111319.49], [0.0], ["here"])
        (note,) = GeoJSONStore(file).load()
        assert (note.lon, note.lat) == pytest.approx((1.0, 0.0), abs=1e-5)
        assert m.notes_panel[1].value["note"].tolist() == ["here"]

    def test_undo_and_redo_reach_the_map_the_table_and_the_file(self, wells, tmp_path):
        """All three show the same."""
        file = tmp_path / "notes.geojson"
        m = InteractiveMap().points(wells).notes(file)
        self._put(m, [0.0], [0.0], ["one"])
        self._put(m, [0.0, 5.0], [0.0, 5.0], ["one", "two"])
        undo, redo = m.notes_panel[0]
        undo.clicks += 1
        assert self._kept(file) == ["one"]
        assert m.layers[-1][()].dimension_values("note").tolist() == ["one"]
        redo.clicks += 1
        assert self._kept(file) == ["one", "two"]
        assert m.notes_panel[1].value["note"].tolist() == ["one", "two"]

    def test_a_text_written_in_the_table_is_a_change(self, wells, tmp_path):
        """And can be taken back."""
        file = tmp_path / "notes.geojson"
        m = InteractiveMap().points(wells).notes(file)
        self._put(m, [0.0], [0.0], [""])
        table = m.notes_panel[1]
        table.value = table.value.assign(note=["written"])
        for callback in table._on_edit_callbacks:
            callback(None)
        assert self._kept(file) == ["written"]
        m.notes_panel[0][0].clicks += 1
        assert self._kept(file) == [""]

    def test_the_notes_of_yesterday_are_there(self, wells, tmp_path):
        """And a store of the caller's own is asked the same way."""

        class Memory:
            """Keeps the notes in a list."""

            held = (Note(0.0, 0.0, "old"),)

            def load(self):
                """Return them."""
                return self.held

            def save(self, notes):
                """Keep them."""
                self.held = notes

        store = Memory()
        m = InteractiveMap().points(wells).notes(store)
        assert m.layers[-1][()].dimension_values("note").tolist() == ["old"]
        self._put(m, [], [], [])
        assert store.held == ()

    def test_without_a_store_they_live_with_the_map(self, wells):
        """Nothing is written."""
        m = InteractiveMap().points(wells).notes()
        self._put(m, [0.0], [0.0], ["here"])
        assert hv.render(m.render())


class TestShareClicks:
    """One answer to a click on any of several maps."""

    def test_a_click_on_either_map_is_answered(self, wells):
        """With the place clicked last."""
        from holoviews.streams import Tap

        one, two = (InteractiveMap().points(wells) for _ in range(2))
        answer = share_clicks(one, two, callback=lambda x, y: hv.Text(0, 0, f"{x} {y}"))
        assert answer[()].text == "None None"
        for place, m in ((1.0, one), (2.0, two)):
            (tap,) = [s for s in Tap.registry[m.layers[-1]] if type(s) is Tap]
            tap.event(x=place, y=place)
            assert answer[()].text == f"{place} {place}"

    def test_maps_that_cannot_share_are_refused(self, wells):
        """One alone, one without a layer, and one in another CRS."""
        m, empty = InteractiveMap().points(wells), InteractiveMap()
        other = InteractiveMap(crs=4326).points(wells)
        for maps, named in (
            ((m,), "two maps"),
            ((m, empty), "a layer"),
            ((m, other), "one CRS"),
        ):
            with pytest.raises(ValueError, match=named):
                share_clicks(*maps, callback=max)


class TestDashboardSpec:
    """A dashboard written to a file and built again."""

    @pytest.fixture
    def spec(self, wells, tmp_path):
        """A dashboard over a file of wells."""
        file = tmp_path / "wells.geojson"
        wells.to_crs(4326).to_file(file, driver="GeoJSON")
        m = InteractiveMap().points(str(file), column="depth", name="wells")
        widgets = [
            "alpha",
            RangeControl("wells", "depth"),
            ColumnControl("wells", ("depth", "old")),
        ]
        return DashboardSpec(m.figure_spec, widgets, title="Wells", sidebar=False)

    def test_it_comes_back_as_it_was(self, spec, tmp_path):
        """And builds the same widgets."""
        file = spec.write(tmp_path / "wells.dashboard.json")
        again = DashboardSpec.read(file)
        assert again == spec
        names = {w.name for w in again.build(width=300).select(pn.widgets.Widget)}
        assert {"Opacity", "depth", "Colour by"} <= names

    def test_a_file_can_name_only_the_controls_there_are(self, spec):
        """It chooses among them, and runs nothing else."""
        written = json.loads(json.dumps(spec.to_dict()))
        written["widgets"] = [{"control": "NamedControl", "name": "cmap"}]
        with pytest.raises(ValueError, match="RangeControl"):
            DashboardSpec.from_dict(written)
        written = {**spec.to_dict(), "colour": "red"}
        with pytest.raises(ValueError, match="colour"):
            DashboardSpec.from_dict(written)

    def test_what_cannot_be_written_is_refused(self, spec, wells):
        """A control of the caller's own, and data that is only in memory."""

        class Mine(ViewControl):
            """Does nothing."""

            key = "mine"

            def build(self, pn, scene):
                """Build nothing."""

            def contribute(self, state, value):
                """Change nothing."""
                return state

        own = DashboardSpec(spec.figure, (Mine(),))
        with pytest.raises(ValueError, match="Mine"):
            own.to_dict()
        memory = DashboardSpec(InteractiveMap().points(wells).figure_spec)
        with pytest.raises(ValueError):
            memory.to_dict()
