"""A scanned scene in the page: `gaussian_splats()`."""

import base64
import json
import shutil
import subprocess

import numpy as np
import pytest

pytest.importorskip("maplibre", reason="the web tier needs the web environment")

from digitalearth.base.crs import OffLimbError
from digitalearth.base.splats import Splats
from digitalearth.web import WebMap
from digitalearth.web.builders.splats import packed
from digitalearth.web.output import htmldoc

UTRECHT = (5.1214, 52.0907)


@pytest.fixture
def scan():
    """Return a map with two splats."""
    return WebMap().gaussian_splats(
        [[0, 0, 0], [100, 50, 10]], [1, 2], at=UTRECHT, name="scan"
    )


def _added(web_map):
    """Return what the page is told to add, by layer id."""
    calls = web_map._build_map_widget().to_dict()["calls"]
    return {args[0]: args[1] for name, args in calls if name == "addSplats"}


def _node(script):
    """Run `script` after the page's splat code, and return what it prints as JSON."""
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not installed")
    assets = [htmldoc._asset(name) for name in ("de_columns.js", "de_splats.js")]
    source = "\n".join(["globalThis.DE = { calls: {} };", *assets, script])
    result = subprocess.run(
        [node, "-"], input=source, capture_output=True, encoding="utf-8", check=False
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout)


class TestThePage:
    """What it is given."""

    def test_it_is_told_where_the_scan_stands(self, scan):
        """And carries 32 bytes for each splat."""
        added = _added(scan)["scan"]
        assert (added["at"], added["altitude"]) == (list(UTRECHT), 0.0)
        assert len(base64.b64decode(added["splats"])) == 64

    def test_a_place_in_another_crs_is_placed_where_it_is(self):
        """The Dutch grid's own origin, on the church tower in Amersfoort."""
        m = WebMap().gaussian_splats([[0, 0, 0]], 1, at=(155000, 463000), crs=28992)
        (added,) = _added(m).values()
        assert added["at"] == pytest.approx([5.3872, 52.1552], abs=1e-3)

    def test_the_map_opens_on_the_scan(self, scan):
        """A hundred metres east is a little more than a thousandth of a degree there."""
        west, south, east, north = scan._map_view()["bounds"]
        assert west < 5.1214 < 5.1228 < east < 5.1230
        assert south < 52.0907 < 52.0911 < north < 52.0913

    def test_a_hidden_scan_is_added_hidden(self, scan):
        """And shown again by the same call."""
        assert _added(scan.set_visible("scan", False))["scan"]["visible"] is False
        assert _added(scan.set_visible("scan", True))["scan"]["visible"] is True


class TestOtherData:
    """`set_data()` on a scan."""

    def test_another_scan_replaces_it(self, scan):
        """At the same place."""
        scan.set_data("scan", Splats.read([[0, 0, 0]] * 3, 1))
        assert len(base64.b64decode(_added(scan)["scan"]["splats"])) == 96

    def test_anything_else_is_refused(self, scan):
        """And the scan stays."""
        places = np.zeros((2, 3))
        with pytest.raises(TypeError, match="draws splats"):
            scan.set_data("scan", places)
        assert len(base64.b64decode(_added(scan)["scan"]["splats"])) == 64


class TestNothingToDraw:
    """A scan without splats."""

    def test_it_is_skipped(self):
        """With a warning, as a raster nobody can place is."""
        m = WebMap().gaussian_splats(np.empty((0, 3)), 1, at=UTRECHT)
        assert m.layer_ids == []

    def test_a_strict_map_raises(self):
        """The same, for a caller who wants to know."""
        m = WebMap(strict=True)
        nothing = np.empty((0, 3))
        with pytest.raises(OffLimbError, match="no splats"):
            m.gaussian_splats(nothing, 1, at=UTRECHT)


class TestThePagesScript:
    """The part of `de_splats.js` that needs no graphics card."""

    def test_it_reads_what_python_packed(self):
        """Place, size, rotation and colour, to the precision of a byte."""
        turn = np.array([0.5, -0.5, 0.5, 0.5])
        scan = Splats.read(
            [[1, 2, 3]], [[4, 5, 6]], rotations=turn, colors=[255, 0, 51], opacities=0.2
        )
        script = f"""
        const held = DE.unpackSplats({json.dumps(packed(scan))});
        console.log(JSON.stringify([held.count, [...held.places], [...held.texels.slice(0, 16)]]));
        """
        count, places, texels = _node(script)
        assert (count, places) == (1, [1, 2, 3])
        assert texels[:3] + texels[4:7] == [1, 2, 3, 4, 5, 6]
        assert texels[8:12] == pytest.approx(turn, abs=0.01)
        assert texels[12:] == pytest.approx([1, 0, 0.2, 0.2], abs=0.001)

    def test_it_draws_from_back_to_front(self):
        """The order is by distance along the view, whichever way that is."""
        places = np.random.default_rng(1).normal(size=(200, 3)) * 50
        away = np.array([0.6, 0.0, -0.8])
        script = f"""
        const order = DE.splatOrder(new Float32Array({json.dumps(places.ravel().tolist())}), 200, [0.6, 0, -0.8]);
        console.log(JSON.stringify([...order]));
        """
        order = _node(script)
        assert sorted(order) == list(range(200))
        distance = (places @ away)[order]
        assert (np.diff(distance) < 0.01).all()

    def test_splats_all_at_one_distance_are_all_drawn(self):
        """There is no nearest and farthest to count between."""
        script = """
        const order = DE.splatOrder(new Float32Array([1, 0, 0, 2, 0, 0]), 2, [0, 0, 1]);
        console.log(JSON.stringify([...order]));
        """
        assert _node(script) == [0, 1]
