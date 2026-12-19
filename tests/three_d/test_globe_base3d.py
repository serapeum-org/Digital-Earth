"""Base imagery draped under a globe field (geovista Natural-Earth / Blue-Marble textures).

`globe(imagery=…)` adds a textured base sphere under the field — a `globe_base` layer — carrying one of
geovista's texture functions (`natural_earth_1` / `natural_earth_hypsometric` / `blue_marble` / `checkerboard`).
The sphere is built with `Transform.from_1d` and given texture coordinates computed from its own geometry, then
drawn on the plain plotter (no GeoPlotter). The texture download is stubbed here so no test touches the network.
Headless; needs the `3d` extra (geovista).
"""

# ruff: noqa: E402
import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
pytest.importorskip("geovista")

import geovista as gv

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D


def _global_field():
    """Return a small global field source.

    Returns:
        A `Source` over a cosine-of-latitude field spanning the sphere.
    """
    lon = np.linspace(-180.0, 180.0, 19)
    lat = np.linspace(-90.0, 90.0, 10)
    field = np.add.outer(np.cos(np.deg2rad(lat)), np.zeros(len(lon)))
    return get_source(field, x=lon, y=lat)


@pytest.fixture
def no_network_texture(monkeypatch):
    """Replace every geovista texture function with a synthetic 2x2 RGB `pyvista.Texture` (no download).

    Args:
        monkeypatch: pytest's monkeypatch fixture.

    Returns:
        The synthetic `pyvista.Texture` the stubs return, for identity assertions.
    """
    texture = pv.Texture(np.zeros((2, 2, 3), dtype=np.uint8))
    for fn in (
        "natural_earth_1",
        "natural_earth_hypsometric",
        "blue_marble",
        "checkerboard",
    ):
        monkeypatch.setattr(gv, fn, lambda texture=texture: texture)
    return texture


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        A fresh scene to drape imagery into.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestGlobeBaseImagery:
    """`globe(imagery=…)` drapes a textured base sphere under the field."""

    def test_imagery_adds_a_textured_base_layer(self, scene, no_network_texture):
        """`imagery="natural_earth_1"` adds a `globe_base` layer carrying the texture (GV2).

        Args:
            scene: The scene under test.
            no_network_texture: Stub that returns a synthetic texture instead of downloading.

        Test scenario:
            The field layer plus a `globe_base` layer are drawn; the base sphere carries texture coordinates
            and its actor a texture, with no network access (the fetch is stubbed).
        """
        scene.globe(
            _global_field(), coastlines=False, imagery="natural_earth_1", name="f"
        )
        base = [i for i in scene.layer_ids if scene.get_layer(i).kind == "globe_base"]
        assert base, list(scene.layer_ids)
        mesh = scene.renderer.drawn[base[0]][0]
        assert mesh.active_texture_coordinates is not None, (
            "base sphere has no texture coords"
        )

    def test_texture_coordinates_map_sphere_geometry_to_equirectangular_uv(
        self, scene, no_network_texture
    ):
        """The `u`/`v` coords track the sphere's own geometry — orientation and the antimeridian seam (GV2).

        Args:
            scene: The scene under test.
            no_network_texture: Stub that returns a synthetic texture instead of downloading.

        Test scenario:
            Anchoring each assertion to a raw cartesian extreme (not to a re-derivation of the mapping):
            the north-pole point (max z) carries `v≈1` and the south pole (min z) `v≈0`, so a flipped `v`
            is caught; the prime-meridian equator point (max x) carries `u≈0.5, v≈0.5`, so a `u`/`v` swap is
            caught; and both antimeridian edges exist (`u` spans ~0 to ~1), so a collapsed seam is caught.
            All coords stay within the unit square.
        """
        scene.globe(
            _global_field(), coastlines=False, imagery="natural_earth_1", name="f"
        )
        base = [i for i in scene.layer_ids if scene.get_layer(i).kind == "globe_base"]
        mesh = scene.renderer.drawn[base[0]][0]
        pts = np.asarray(mesh.points, dtype="float64")
        uv = np.asarray(mesh.active_texture_coordinates, dtype="float64")
        assert uv.min() >= -1e-6, uv.min()
        assert uv.max() <= 1.0 + 1e-6, uv.max()
        assert uv[np.argmax(pts[:, 2]), 1] > 0.98, uv[np.argmax(pts[:, 2]), 1]
        assert uv[np.argmin(pts[:, 2]), 1] < 0.02, uv[np.argmin(pts[:, 2]), 1]
        prime = np.argmax(pts[:, 0])
        assert abs(uv[prime, 0] - 0.5) < 0.02, uv[prime, 0]
        assert abs(uv[prime, 1] - 0.5) < 0.02, uv[prime, 1]
        assert uv[:, 0].min() < 0.01, uv[:, 0].min()
        assert uv[:, 0].max() > 0.99, uv[:, 0].max()

    def test_a_field_failure_leaves_no_orphan_base_layer(self, scene):
        """When the field is refused, `imagery=` adds no `globe_base` layer to the scene (GV2).

        Args:
            scene: The scene under test.

        Test scenario:
            A bare Source in a projected CRS (EPSG:3857) cannot be draped, so `globe()` raises. With
            `imagery=` also set, the base sphere must not be committed before that refusal — otherwise the
            scene is left holding a textured sphere with no field. No `globe_base` layer may remain.
        """
        texture = pv.Texture(np.zeros((2, 2, 3), dtype=np.uint8))
        projected = get_source(
            np.zeros((5, 7)),
            x=np.linspace(-300.0, 300.0, 7),
            y=np.linspace(-80.0, 80.0, 5),
            crs="EPSG:3857",
        )
        with pytest.raises(ValueError, match="projected"):
            scene.globe(projected, coastlines=False, imagery=texture)
        assert not [
            i for i in scene.layer_ids if scene.get_layer(i).kind == "globe_base"
        ], list(scene.layer_ids)

    def test_no_imagery_adds_no_base_layer(self, scene):
        """Without `imagery` there is no `globe_base` layer (GV2).

        Args:
            scene: The scene under test.
        """
        scene.globe(_global_field(), coastlines=False, name="f")
        assert not [
            i for i in scene.layer_ids if scene.get_layer(i).kind == "globe_base"
        ]

    def test_an_unknown_imagery_name_is_refused(self, scene):
        """An imagery name geovista does not provide is refused, naming the valid set (GV2).

        Args:
            scene: The scene under test.
        """
        field = _global_field()
        with pytest.raises(ValueError, match="imagery"):
            scene.globe(field, coastlines=False, imagery="not_a_texture")

    def test_base_imagery_refuses_a_non_geographic_scene(self, scene):
        """The base sphere needs an EPSG:4326 scene, so one already in another CRS is refused (GV2).

        Args:
            scene: The scene under test.

        Test scenario:
            With the scene pinned to EPSG:3857 and a ready `pyvista.Texture` passed (no download), the base
            sphere is refused — it drapes on the WGS84 sphere, which the projected scene is not.
        """
        field = _global_field()
        texture = pv.Texture(np.zeros((2, 2, 3), dtype=np.uint8))
        scene.display_crs = "EPSG:3857"
        with pytest.raises(ValueError, match="globe"):
            scene.globe(field, coastlines=False, imagery=texture)

    def test_base_imagery_draws_on_an_already_geographic_scene(self, scene):
        """When the scene is already EPSG:4326, the base sphere draws without re-adopting the CRS (GV2).

        Args:
            scene: The scene under test.
        """
        texture = pv.Texture(np.zeros((2, 2, 3), dtype=np.uint8))
        scene.display_crs = "EPSG:4326"
        scene.globe(_global_field(), coastlines=False, imagery=texture, name="f")
        base = [i for i in scene.layer_ids if scene.get_layer(i).kind == "globe_base"]
        assert base, list(scene.layer_ids)

    def test_a_base_layer_drawn_first_adopts_the_geographic_crs(self, scene):
        """Drawn on its own (no field first), the base sphere adopts EPSG:4326 on a scene with no CRS (GV2).

        Args:
            scene: The scene under test.

        Test scenario:
            `globe()` draws the field first, so the base drawer's own CRS handling is only reached when a
            `globe_base` layer is drawn without a preceding field — e.g. re-rendering a stored figure. On a
            scene with no CRS it adopts EPSG:4326, like every other globe drawer.
        """
        texture = pv.Texture(np.zeros((2, 2, 3), dtype=np.uint8))
        assert scene.display_crs is None, scene.display_crs
        scene._add_described_layer(kind="globe_base", imagery=texture)
        assert scene.display_crs == 4326, scene.display_crs

    def test_a_base_layer_drawn_first_refuses_a_non_geographic_scene(self, scene):
        """Drawn on its own, the base sphere refuses a scene already in another CRS (GV2).

        Args:
            scene: The scene under test.
        """
        texture = pv.Texture(np.zeros((2, 2, 3), dtype=np.uint8))
        scene.display_crs = "EPSG:3857"
        with pytest.raises(ValueError, match="imagery="):
            scene._add_described_layer(kind="globe_base", imagery=texture)
