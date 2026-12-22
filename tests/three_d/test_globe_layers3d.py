"""Map layers on a globe: every vertex belongs on the sphere, in whichever order the layers were added."""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from shapely.geometry import LineString, Point, Polygon

from digitalearth.three_d import Scene3D

pytest.importorskip("pyvista")

pytest.importorskip("geovista")

BOX = Polygon([(-20, -20), (40, -20), (40, 30), (-20, 30)])


def _frame(*geometries):
    """Return features in degrees with a value and a name."""
    count = len(geometries)
    return gpd.GeoDataFrame(
        {"v": np.arange(count, dtype=float), "name": [f"n{i}" for i in range(count)]},
        geometry=list(geometries),
        crs=4326,
    )


def _world():
    """Return a coarse global raster."""
    return Dataset.from_array(
        np.arange(18 * 36, dtype="float32").reshape(18, 36),
        geo_ref=GeoReference(geo=(-180.0, 10.0, 0.0, 90.0, 0.0, -10.0), epsg=4326),
    )


LAYERS = {
    "points": lambda s: s.points(_frame(Point(10, 50), Point(-60, -30))),
    "polygons": lambda s: s.polygons(_frame(BOX)),
    "choropleth": lambda s: s.choropleth(
        _frame(BOX, Polygon([(60, 0), (90, 0), (90, 40)])), column="v"
    ),
    "lines": lambda s: s.lines(_frame(LineString([(0, 0), (120, 60)]))),
    "labels": lambda s: s.labels(_frame(Point(10, 50)), column="name"),
    "text": lambda s: s.text(10, 50, "here", crs=4326),
    "graticule": lambda s: s.graticule(bbox=(-180, -90, 180, 90)),
    "coastlines": lambda s: s.coastlines(),
    "land": lambda s: s.land(),
}


def _radii(scene, layer_id):
    """Return how far each of a layer's vertices is from the globe's centre."""
    return np.linalg.norm(np.asarray(scene.mesh_of(layer_id).points), axis=1)


class TestLayersOnAGlobe:
    """Map layers drawn with a globe."""

    @pytest.mark.parametrize("name", LAYERS)
    @pytest.mark.parametrize("globe_first", [True, False])
    def test_every_vertex_is_on_the_sphere(self, name, globe_first):
        """Whether the globe came before the layer or after it."""
        with Scene3D() as scene:
            if globe_first:
                scene.globe(_world(), coastlines=False)
            LAYERS[name](scene)
            layer_id = scene.layer_ids[-1]
            if not globe_first:
                scene.globe(_world(), coastlines=False)
            radii = _radii(scene, layer_id)
            assert radii.min() > 0.999, (
                radii.min(),
                radii.max(),
            )
            assert radii.max() < 1.01, (
                radii.min(),
                radii.max(),
            )

    def test_a_long_line_follows_the_curve(self):
        """Drawn as one straight chord it would pass through the globe."""
        with Scene3D() as scene:
            scene.globe(_world(), coastlines=False)
            scene.lines(_frame(LineString([(0, 0), (90, 0)])))
            mesh = scene.mesh_of(scene.layer_ids[-1])
            steps = np.linalg.norm(np.diff(mesh.points, axis=0), axis=1)
            assert steps.max() < 0.02

    def test_removing_the_globe_puts_the_layer_back_on_the_flat_map(self):
        """The layer is described in degrees, so it can be drawn either way."""
        with Scene3D() as scene:
            scene.points(_frame(Point(10, 50)))
            scene.globe(_world(), coastlines=False)
            scene.remove_layer(scene.layer_ids[-1])
            assert scene.mesh_of(scene.layer_ids[0]).points[0].tolist() == [10, 50, 0]

    def test_a_flat_only_layer_is_refused(self):
        """A terrain has no place on a sphere of radius 1, and the message says what to use."""
        with Scene3D() as scene:
            world = _world()
            scene.globe(world, coastlines=False)
            with pytest.raises(ValueError, match="this scene is a globe"):
                scene.terrain(world)
            assert len(scene.layer_ids) == 1

    def test_the_graticule_covers_the_globe(self):
        """Without a box it spans the whole sphere rather than the unit window around it."""
        with Scene3D() as scene:
            scene.globe(_world(), coastlines=False)
            scene.graticule()
            bounds = scene.mesh_of(scene.layer_ids[-1]).bounds
            assert np.allclose(bounds, [-1, 1, -1, 1, -1, 1], atol=0.01)

    def test_a_later_layer_lies_over_an_earlier_one(self):
        """At one height two overlapping fills flicker into each other."""
        with Scene3D() as scene:
            scene.globe(_world(), coastlines=False)
            scene.polygons(_frame(BOX), name="below")
            scene.polygons(_frame(BOX), name="above")
            assert _radii(scene, "above").min() > _radii(scene, "below").max()
            scene.remove_layer("below")
            scene.polygons(_frame(BOX), name="top")
            assert _radii(scene, "top").min() > _radii(scene, "above").max()
