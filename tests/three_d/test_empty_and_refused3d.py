"""What the 3-D verbs do with nothing to draw, and with what they cannot use."""

import logging

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, Point, Polygon

from digitalearth.base.crs import OffLimbError
from digitalearth.three_d import Scene3D
from digitalearth.three_d.render.exporters import PlotterExporter

pv = pytest.importorskip("pyvista")

NOWHERE = np.full((4, 4), np.nan)
CUBE = np.ones((3, 3, 3))
SQUARE = Polygon([(0, 0), (1, 0), (1, 1), (0, 1)])


def _frame(shapes=(), **columns):
    """Return features without a CRS."""
    return gpd.GeoDataFrame(columns, geometry=list(shapes))


EMPTY = {
    "contours of nothing": lambda s: s.contours(NOWHERE),
    "contours that are not crossed": lambda s: s.contours(np.eye(4), levels=[7]),
    "a flow without values": lambda s: s.flow_texture(NOWHERE, NOWHERE),
    "slices beside the cube": lambda s: s.slices(CUBE, at=[99]),
    "no paths": lambda s: s.trajectories(_frame()),
    "no trips": lambda s: s.trips(_frame(t=[]), timestamps="t"),
    "columns of no height": lambda s: s.columns(
        _frame([Point(0, 0)]), height=0, radius=1
    ),
    "no tensors": lambda s: s.tensors(np.empty((0, 3)), np.empty((0, 3, 3))),
}

REFUSED = {
    "a trajectory without its column": (
        lambda s: s.trajectories(_frame([LineString([(0, 0), (1, 1)])]), values="v"),
        KeyError,
        "'v' is not a property",
    ),
    "columns that name none": (
        lambda s: s.curtain([(0, 0)], np.ones((2, 2)), top=1),
        ValueError,
        "curtain line must be at least two points",
    ),
    "text of nothing": (
        lambda s: s.text(0, 0, " ", solid=True, letter_height=1),
        ValueError,
        "nothing to draw",
    ),
    "an inset of itself": (lambda s: s.inset(s), ValueError, "another scene"),
}


class TestNothingToDraw:
    """A layer without content is skipped, or refused by a strict scene."""

    @pytest.mark.parametrize("name", EMPTY)
    def test_it_is_skipped_with_a_word(self, name, caplog):
        """And leaves no layer behind."""
        with caplog.at_level(logging.WARNING), Scene3D(off_screen=True) as scene:
            EMPTY[name](scene)
            assert scene.layer_ids == []
        assert "nothing drawn" in caplog.text

    @pytest.mark.parametrize("name", EMPTY)
    def test_a_strict_scene_refuses_it(self, name):
        """As it does every empty layer."""
        with Scene3D(off_screen=True, strict=True) as scene:
            with pytest.raises(OffLimbError):
                EMPTY[name](scene)


class TestRefused:
    """What cannot be drawn is refused before anything is added."""

    @pytest.mark.parametrize("name", REFUSED)
    def test_it_says_why(self, name):
        """In words about what was given."""
        build, error, message = REFUSED[name]
        with Scene3D(off_screen=True) as scene:
            with pytest.raises(error, match=message):
                build(scene)
            assert scene.layer_ids == []

    @pytest.mark.parametrize(
        "area, message",
        [
            ([(0, 0), (1, 1)], "at least 3 corners"),
            (gpd.GeoDataFrame(geometry=[]), "no polygon in it"),
        ],
    )
    def test_an_area_to_cut_along(self, area, message):
        """Too few corners, or none."""
        with Scene3D(off_screen=True) as scene:
            scene.terrain(np.zeros((4, 4)), name="ground")
            with pytest.raises(ValueError, match=message):
                scene.clip_to("ground", area)
            assert scene.actor_of("ground").GetVisibility()

    def test_cutting_everything_away_leaves_nothing(self):
        """No copy is drawn for a layer that lies outside."""
        with Scene3D(off_screen=True) as scene:
            scene.terrain(np.zeros((4, 4)), name="ground")
            corners = [(50, 50), (60, 50), (60, 60)]
            assert scene.clip_to("ground", corners) is None

    def test_a_layer_of_points(self, tmp_path):
        """Has no profile, no place in an `.stl`, and is written whole to the others."""
        with Scene3D(off_screen=True) as scene:
            scene.points(np.array([[0, 0], [5, 0], [5, 5]]), name="spots")
            with pytest.raises(ValueError, match="no surface to read"):
                scene.profile("spots", [(0, 0), (1, 1)])
            with pytest.raises(ValueError, match="points or lines and no surface"):
                scene.save(tmp_path / "x.stl")
            for suffix in (".ply", ".vtp"):
                file = scene.save(tmp_path / f"x{suffix}")
                assert pv.read(file).n_points == 3

    def test_an_exporter_this_pyvista_lacks(self, tmp_path):
        """Is named, rather than failing on an attribute."""
        exporter = PlotterExporter("export_dream")
        with Scene3D(off_screen=True) as scene:
            scene.polygons(_frame([SQUARE]))
            with pytest.raises(ValueError, match="no Plotter.export_dream"):
                exporter.write(scene, tmp_path / "x.dream")
