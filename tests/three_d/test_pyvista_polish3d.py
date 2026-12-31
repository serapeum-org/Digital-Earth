"""PyVista polish toggles and queries on a 3-D scene (PX4 plotter items).

Decoration-style additions: hidden-line removal and the light kit are drawn view state re-applied on each
plotter (like shadows); backdrop and logo are screen-space overlays; depth_image is a query returning the
per-pixel depth buffer. All headless (`off_screen=True`); needs the `3d` extra.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
imageio = pytest.importorskip("imageio")

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D


@pytest.fixture
def scene():
    """Yield an off-screen scene holding a small relief surface, closed on the way out.

    Yields:
        A scene with one terrain layer to decorate.
    """
    built = Scene3D(off_screen=True)
    built.terrain(get_source(np.add.outer(np.arange(6.0), np.arange(6.0))))
    yield built
    built.close()


def _png(tmp_path, level=0):
    """Write an RGB PNG of 120 by 90 pixels and return its path.

    Args:
        tmp_path: pytest temp dir.
        level: Its one shade of grey, from 0 to 255.

    Returns:
        The written PNG path as a string.
    """
    path = tmp_path / "img.png"
    imageio.imwrite(str(path), np.full((90, 120, 3), level, dtype=np.uint8))
    return str(path)


class TestPolishToggles:
    """hidden_line_removal / lightkit are chainable view-state toggles; backdrop/logo/depth_image round out PX4."""

    def test_hidden_line_removal_is_a_chainable_toggle(self, scene):
        """`hidden_line_removal()` returns the scene and records the pass; off clears it (PX4).

        Args:
            scene: The scene under test.
        """
        assert scene.hidden_line_removal() is scene
        assert scene._decoration.get("hidden_line") is True, scene._decoration
        scene.hidden_line_removal(False)
        assert "hidden_line" not in scene._decoration, scene._decoration

    def test_lightkit_restores_the_studio_kit_and_is_never_unlit(self, scene):
        """`lightkit()` (re)applies the five-light studio kit, leaving the scene lit, and chains (PX4).

        Args:
            scene: The scene under test.

        Test scenario:
            `sun()` drops the scene to a single light; `lightkit()` restores the five-light default and returns
            the scene. It is a one-way restore — there is no off path that leaves the scene unlit.
        """
        scene.sun(azimuth=315.0, elevation=60.0)
        scene.screenshot()
        assert len(scene.plotter.renderer.lights) == 1, len(
            scene.plotter.renderer.lights
        )
        assert scene.lightkit() is scene
        assert scene._decoration.get("lightkit") is True, scene._decoration
        scene.screenshot()
        assert len(scene.plotter.renderer.lights) == 5, len(
            scene.plotter.renderer.lights
        )

    def test_lightkit_has_no_unlit_off_path(self, scene):
        """`lightkit` takes no on/off argument — it only restores the kit, never darkens the scene (PX4).

        Args:
            scene: The scene under test.
        """
        with pytest.raises(TypeError):
            scene.lightkit(False)

    def test_backdrop_and_logo_draw_and_chain(self, scene, tmp_path):
        """`backdrop` and `logo` overlay an image and return the scene for chaining (PX4).

        Args:
            scene: The scene under test.
            tmp_path: pytest temp dir for the overlay images.
        """
        png = _png(tmp_path)
        assert scene.backdrop(png) is scene
        assert scene.logo(png) is scene

    def test_depth_image_returns_a_2d_depth_array(self, scene):
        """`depth_image()` returns the per-pixel depth buffer as a 2-D array (PX4).

        Args:
            scene: The scene under test.
        """
        scene.screenshot()
        depth = scene.depth_image()
        assert np.asarray(depth).ndim == 2, np.asarray(depth).shape

    def test_depth_image_tells_near_from_far_and_from_nothing(self):
        """With the default theme, and without a picture having been made first (#902)."""
        with Scene3D(off_screen=True, window_size=(300, 200)) as built:
            for x in (0, 40):
                built.add_mesh(pv.Sphere(radius=5, center=(x / 4, x, 0)))
            built.view_angles(180, 10, distance=60)
            depth = np.abs(built.depth_image())
        seen = depth[np.isfinite(depth)]
        assert 0 < seen.size < depth.size, "the background has a distance"
        assert np.ptp(seen) > 30, "near and far are the same distance"

    @pytest.mark.parametrize(
        "effect", ["depth_of_field", "shadows", "ambient_occlusion", "transparency"]
    )
    def test_depth_image_is_the_same_with_an_effect(self, effect):
        """An effect draws in buffers of its own, where the distances are not found (#902)."""
        found = []
        for asked in (None, effect):
            with Scene3D(off_screen=True, window_size=(300, 200)) as built:
                built.add_mesh(pv.Sphere(radius=5), name="ball")
                built.view_angles(180, 10, distance=60)
                if asked is not None:
                    getattr(built, asked)()
                before = built.screenshot()
                found.append(built.depth_image(fill_value=0))
                assert (built.screenshot() == before).all(), "the picture changed"
        plain, other = found
        seen = [int((depth != 0).sum()) for depth in found]
        assert seen[1] == pytest.approx(seen[0], rel=0.03)
        # At the rim the ball falls away within a pixel, and one kind of smoothing lies half a pixel off the other.
        middle = np.s_[85:115, 135:165]
        assert other[middle] == pytest.approx(plain[middle], abs=0.2)

    def test_depth_image_of_an_open_window_is_of_what_it_shows(self, monkeypatch):
        """No other picture is made for it."""
        with Scene3D(off_screen=True, window_size=(120, 90)) as built:
            built.add_mesh(pv.Sphere())
            built.screenshot()
            monkeypatch.setattr(built.plotter, "off_screen", False)
            monkeypatch.setattr(built, "screenshot", None)
            assert np.isfinite(built.depth_image()).any()

    @pytest.mark.parametrize("effect", ["depth_of_field", "ambient_occlusion"])
    @pytest.mark.parametrize("backdrop_first", [True, False])
    def test_a_backdrop_that_is_lost_is_warned_about(
        self, effect, backdrop_first, tmp_path, caplog
    ):
        """These effects draw nothing behind the scene, which leaves the background black."""
        with Scene3D(off_screen=True, window_size=(120, 90)) as built:
            built.add_mesh(pv.Sphere())
            picture = _png(tmp_path, 120)
            steps = [lambda: built.backdrop(picture), getattr(built, effect)]
            for step in steps if backdrop_first else reversed(steps):
                step()
            assert built.screenshot()[45, 20].max() < 20, "the picture is seen"
        assert caplog.text.count(f"{effect}()") == 1, caplog.text

    def test_a_backdrop_that_is_seen_is_not_warned_about(self, tmp_path, caplog):
        """The other effects leave it where it is."""
        with Scene3D(off_screen=True, window_size=(120, 90)) as built:
            built.add_mesh(pv.Sphere())
            built.backdrop(_png(tmp_path, 120)).shadows().transparency()
            assert built.screenshot()[45, 20].tolist() == [120, 120, 120]
        assert "backdrop" not in caplog.text

    def test_a_backdrop_shows_with_the_default_theme(self, tmp_path):
        """It was black (#902)."""
        from matplotlib.image import imsave

        path = tmp_path / "green.png"
        imsave(path, np.tile([[[0.0, 1.0, 0.0]]], (200, 300, 1)))
        with Scene3D(off_screen=True, window_size=(300, 200)) as built:
            built.add_mesh(pv.Sphere(radius=0.1), color="red")
            built.backdrop(str(path))
            picture = built.screenshot().astype(int)
        green = (picture[..., 1] > 200) & (picture[..., 0] < 60)
        assert green.mean() > 0.5, f"only {green.mean():.0%} shows the picture"


class TestMeshFilterOverlays:
    """feature_edges / slab_clip / threshold_percent / slice_orthogonal / smooth overlay a filtered mesh."""

    def test_feature_edges_overlays_and_chains(self, scene):
        """`feature_edges()` overlays the layer's edges and returns the scene (PX1).

        Args:
            scene: The scene under test (a terrain layer).
        """
        assert scene.feature_edges() is scene

    def test_slab_clip_overlays_a_depth_band(self, scene):
        """`slab_clip(thickness=)` overlays a slab of the layer and returns the scene (PX2).

        Args:
            scene: The scene under test.
        """
        assert scene.slab_clip(thickness=2.0) is scene

    def test_threshold_percent_overlays_top_cells(self, scene):
        """`threshold_percent()` overlays the layer's high-scalar cells and returns the scene (PX4).

        Args:
            scene: The scene under test (terrain carries elevation scalars).
        """
        assert scene.threshold_percent(percent=0.5) is scene

    def test_slice_orthogonal_overlays_three_planes(self, scene):
        """`slice_orthogonal()` overlays three cut planes through the layer and returns the scene (PX4).

        Args:
            scene: The scene under test.
        """
        assert scene.slice_orthogonal() is scene

    def test_smooth_overlays_a_relaxed_surface(self, tmp_path):
        """`smooth()` overlays a Laplacian-smoothed copy of a PolyData layer and returns the scene (PX4).

        Args:
            tmp_path: pytest temp dir for the STL sphere.
        """
        path = tmp_path / "s.stl"
        pv.Sphere(theta_resolution=8, phi_resolution=8).save(str(path))
        built = Scene3D(off_screen=True)
        built.import_model(str(path), name="m")
        try:
            assert built.smooth("m") is built
        finally:
            built.close()

    def test_no_layer_to_filter_is_refused(self):
        """Filtering with no drawn layer is refused (PX1â€“PX4)."""
        built = Scene3D(off_screen=True)
        try:
            with pytest.raises(ValueError, match="no layer"):
                built.feature_edges()
        finally:
            built.close()

    def test_an_unknown_layer_is_refused(self, scene):
        """Naming a layer that was not drawn is refused (PX1â€“PX4).

        Args:
            scene: The scene under test.
        """
        with pytest.raises(ValueError, match="not a drawn layer"):
            scene.feature_edges("not-a-layer")
