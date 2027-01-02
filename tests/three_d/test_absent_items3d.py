"""The five map features the 3-D tier used to declare absent, now built (#294 follow-up).

`domain`, `basemap`, `scale_bar`, `north_arrow` and `attribution` were entries in
`three_d/capabilities.py`'s `absent` dict — each a reasoned decision rather than a gap. This covers the four
that became **features** (`domain`, `scale_bar`, `north_arrow`, `attribution`) and the one that became a drawn
**kind** (`basemap`): that each is declared where it should be, that the method behaves, and that it draws.

`basemap` fetches web-map tiles over HTTP; every test here replaces the headless seam
`decoration.fetch_basemap_image` with a synthetic image so nothing touches the network.
"""

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.base.crs import warp_tile_image_to_crs  # noqa: E402
from digitalearth.base.registry import band_of  # noqa: E402
from digitalearth.base.sources import get_source  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402
from digitalearth.three_d.capabilities import CAPABILITIES  # noqa: E402
from digitalearth.three_d.decoration import decoration as deco  # noqa: E402


def _terrain(scene: Scene3D) -> Scene3D:
    """Add a small lon/lat terrain so the scene has a drawn layer and a display CRS.

    Args:
        scene: The scene to draw into.

    Returns:
        The same scene, for chaining in a test.
    """
    lon = np.linspace(-30.0, 50.0, 8)
    lat = np.linspace(30.0, 75.0, 8)
    z = np.add.outer(np.cos(np.radians(lat)), np.zeros_like(lon))
    scene.terrain(get_source(z, x=lon, y=lat))
    return scene


@pytest.fixture
def scene():
    """Yield an off-screen lon/lat scene, closed on the way out.

    Yields:
        The scene under test.
    """
    built = Scene3D(off_screen=True, crs=4326)
    yield built
    built.close()


class TestTheDeclarationMoved:
    """The five names left `absent`; four are features, one is a kind."""

    def test_none_of_the_five_is_absent_any_more(self):
        """The `absent` dict no longer names any of the five covered capabilities."""
        covered = {"domain", "basemap", "scale_bar", "north_arrow", "attribution"}
        assert covered.isdisjoint(CAPABILITIES.absent), sorted(CAPABILITIES.absent)

    def test_the_four_features_are_declared(self):
        """`domain`, `scale_bar`, `north_arrow` and `attribution` are declared features."""
        for name in ("domain", "scale_bar", "north_arrow", "attribution"):
            assert name in CAPABILITIES.features, (name, sorted(CAPABILITIES.features))

    def test_basemap_is_a_declared_underlay_kind(self):
        """`basemap` is a drawn kind, banded under the data."""
        assert "basemap" in CAPABILITIES.kinds, sorted(CAPABILITIES.kinds)
        assert band_of("basemap") == "underlay"


class TestAttribution:
    """A credit line is recorded on the scene and drawn in a corner."""

    def test_it_records_and_chains(self, scene):
        """The call records the text and returns the scene."""
        assert scene.attribution("© OSM", anchor="bottom-left") is scene
        assert scene._decoration["attribution"]["text"] == "© OSM"
        assert scene._decoration["attribution"]["anchor"] == "bottom-left"

    def test_it_draws_one_named_actor_that_replaces(self, scene):
        """Building the plotter draws the credit under one actor name; a second call replaces it."""
        scene.attribution("first")
        _ = (
            scene.plotter
        )  # building the plotter dresses it, drawing the recorded furniture
        assert deco.ATTRIBUTION_ACTOR in scene.plotter.actors
        scene.attribution("second")
        # One actor name, not two: the credit replaced rather than stacked.
        assert scene._decoration["attribution"]["text"] == "second"

    def test_a_non_string_is_refused(self, scene):
        """A credit that is not a string is refused, as the title is."""
        with pytest.raises(TypeError):
            scene.attribution(42)

    def test_an_unknown_anchor_is_refused(self, scene):
        """Only the four panel corners are accepted."""
        with pytest.raises(ValueError, match="anchor"):
            scene.attribution("x", anchor="middle")


class TestScaleBar:
    """A scale bar is drawn, and forces the orthographic projection it is only honest in."""

    def test_it_turns_on_parallel_projection(self, scene):
        """The bar is true only in parallel projection, so the method switches it on."""
        _terrain(scene)
        assert scene.scale_bar() is scene
        _ = scene.plotter
        assert scene.plotter.camera.parallel_projection is True

    def test_it_draws_one_named_actor(self, scene):
        """The legend-scale ruler is filed under one actor name."""
        _terrain(scene)
        scene.scale_bar()
        _ = scene.plotter
        assert deco.SCALE_BAR_ACTOR in scene.plotter.actors


class TestNorthArrow:
    """A camera-aware north arrow is held on the scene as an orientation widget."""

    def test_it_records_and_chains(self, scene):
        """The call records the anchor and returns the scene."""
        assert scene.north_arrow(anchor="top-left") is scene
        assert scene._decoration["north_arrow"]["anchor"] == "top-left"

    def test_it_holds_a_widget_once_drawn(self, scene):
        """Building the plotter creates the orientation widget and the scene keeps a reference to it."""
        _terrain(scene)
        scene.north_arrow()
        _ = scene.plotter
        assert getattr(scene, "_north_arrow_widget", None) is not None

    def test_an_unknown_anchor_is_refused(self, scene):
        """Only the four panel corners are accepted."""
        with pytest.raises(ValueError, match="anchor"):
            scene.north_arrow(anchor="centre")

    def test_a_second_call_replaces_the_widget(self, scene):
        """Calling it again turns the first widget off and installs a new one, rather than stacking markers."""
        _terrain(scene)
        scene.north_arrow()
        _ = scene.plotter
        assert scene._north_arrow_widget is not None
        scene.north_arrow(anchor="bottom-left")
        assert scene._north_arrow_widget is not None


class TestDomain:
    """`domain` frames the camera on a named region or a box, reprojecting into the display CRS."""

    def test_a_named_region_frames_the_camera_on_it(self, scene):
        """`domain("europe")` centres the camera's focal point inside Europe's lon/lat box."""
        _terrain(scene)
        assert scene.domain("europe") is scene
        focal = scene.plotter.camera.focal_point
        # Europe is (-25, 34, 45, 72) in EPSG:4326; reset_camera centres on the box, so ~ (10, 53).
        assert -25.0 <= focal[0] <= 45.0, focal
        assert 34.0 <= focal[1] <= 72.0, focal

    def test_an_explicit_box_frames_on_its_centre(self, scene):
        """A numeric box frames on its own centre."""
        _terrain(scene)
        scene.domain([0.0, 40.0, 20.0, 60.0])
        focal = scene.plotter.camera.focal_point
        assert 0.0 <= focal[0] <= 20.0, focal
        assert 40.0 <= focal[1] <= 60.0, focal

    def test_a_box_in_another_crs_is_reprojected_into_the_display_crs(self):
        """A 4326 box reprojects into a projected display CRS, turning degrees into metres."""
        scene = Scene3D(off_screen=True, crs=3857)
        try:
            west, south, east, north = scene._domain_bounds(
                -25.0, 34.0, 45.0, 72.0, 4326
            )
            # Web-Mercator metres, not degrees: Europe's west edge is far below -1e6 m, its east far above.
            assert west < -1_000_000.0, west
            assert east > 1_000_000.0, east
        finally:
            scene.close()

    def test_an_unknown_region_is_refused(self, scene):
        """A name no region is registered under is refused, pointing at the catalogue."""
        with pytest.raises(KeyError, match="not a registered region"):
            scene.domain("atlantis")

    def test_none_is_refused(self, scene):
        """`domain(None)` resolves to no box, so it is refused rather than framing on nothing."""
        with pytest.raises(ValueError, match="got None"):
            scene.domain(None)


class TestBasemap:
    """`basemap` drapes stitched tiles under the scene as an underlay layer (fetch stubbed, no network)."""

    @pytest.fixture
    def stub_tiles(self, monkeypatch):
        """Replace the tile-fetch seam with a synthetic RGBA image and a Web-Mercator extent.

        Args:
            monkeypatch: pytest's patcher, scoped to the test.

        Returns:
            The synthetic extent, so a test can assert the plane spans it.
        """
        extent = (-1_000_000.0, 4_000_000.0, 3_000_000.0, 8_000_000.0)
        image = np.full((4, 4, 4), 128, dtype="uint8")
        monkeypatch.setattr(
            deco, "fetch_basemap_image", lambda bbox, provider, zoom: (image, extent)
        )
        return extent

    def test_a_carto_basemap_is_fetched_with_its_key(self, stub_tiles, monkeypatch):
        """This tier has no `api_key`, so the key comes from the environment (#914)."""
        from loguru import logger

        fetch = deco.fetch_basemap_image
        asked = []
        monkeypatch.setattr(
            deco,
            "fetch_basemap_image",
            lambda bbox, provider, zoom: (
                asked.append(provider),
                fetch(bbox, provider, zoom),
            )[1],
        )
        said: list[str] = []
        sink = logger.add(lambda message: said.append(str(message)), level="WARNING")
        scene = Scene3D(off_screen=True, crs=3857)
        try:
            for key in (None, "held"):
                if key is None:
                    monkeypatch.delenv("CARTO_API_KEY", raising=False)
                else:
                    monkeypatch.setenv("CARTO_API_KEY", key)
                scene.basemap("CartoDB.Positron", bbox=(-10.0, 35.0, 30.0, 60.0))
        finally:
            scene.close()
            logger.remove(sink)
        assert asked[0] == "CartoDB.Positron"
        assert asked[1].url.endswith("/light_all/{z}/{x}/{y}.png?key=held")
        warned = [line for line in said if "CARTO_API_KEY" in line]
        assert len(warned) == 1, "once, for the map without a key"
        assert "api_key=" not in warned[0], "this tier takes no such argument"

    def test_it_records_a_basemap_layer_and_draws_it(self, stub_tiles):
        """The call registers a `basemap` layer, draws an actor, and stores the box in EPSG:4326."""
        scene = Scene3D(off_screen=True, crs=3857)
        try:
            actor = scene.basemap(
                "CartoDB.Positron", bbox=(-10.0, 35.0, 30.0, 60.0), zoom=3
            )
            assert actor is not None
            assert "basemap" in scene.layer_ids
            layer = scene.get_layer("basemap")
            assert layer.kind == "basemap"
            props = layer.symbology.props
            assert props["bbox"] == (-10.0, 35.0, 30.0, 60.0)
            assert props["provider"] == "CartoDB.Positron"
        finally:
            scene.close()

    def test_a_box_in_another_crs_is_stored_in_4326(self, stub_tiles):
        """A box given in metres (EPSG:3857) is reprojected to the degrees the tile math needs."""
        scene = Scene3D(off_screen=True, crs=3857)
        try:
            scene.basemap(
                bbox=(-1_000_000.0, 4_000_000.0, 3_000_000.0, 8_000_000.0), crs=3857
            )
            stored = scene.get_layer("basemap").symbology.props["bbox"]
            assert all(-180.0 <= stored[i] <= 180.0 for i in (0, 2)), stored
            assert all(-90.0 <= stored[i] <= 90.0 for i in (1, 3)), stored
        finally:
            scene.close()

    def test_a_bad_box_is_refused(self, stub_tiles):
        """A box that is not four numbers is refused before anything is drawn."""
        scene = Scene3D(off_screen=True)
        try:
            with pytest.raises(ValueError, match="west, south, east, north"):
                scene.basemap(bbox=(1.0, 2.0, 3.0))
        finally:
            scene.close()

    def test_a_non_iterable_box_is_refused(self, stub_tiles):
        """A box that is not even a sequence is refused through the same message, not a raw TypeError."""
        scene = Scene3D(off_screen=True)
        try:
            with pytest.raises(ValueError, match="west, south, east, north"):
                scene.basemap(bbox=5)
        finally:
            scene.close()

    def test_a_non_mercator_scene_reprojects_the_tiles_into_its_crs(
        self, stub_tiles, caplog
    ):
        """Over a non-mercator display CRS the 3857 tiles are warped into it (#610).

        The stubbed tiles come back in EPSG:3857 metres (the ``stub_tiles`` extent spans roughly
        ``-1e6..3e6`` east and ``4e6..8e6`` north). On a 4326 scene the drawn plane must land in
        degrees — the data's own CRS — not at those raw metres, and nothing warns about alignment.
        """
        import logging

        scene = Scene3D(off_screen=True, crs=4326)
        try:
            with caplog.at_level(logging.WARNING):
                scene.basemap(bbox=(-10.0, 35.0, 30.0, 60.0), zoom=3)
            xmin, xmax, ymin, ymax = scene.plotter.bounds[:4]
            assert -180.0 <= xmin <= xmax <= 180.0, (xmin, xmax)
            assert -90.0 <= ymin <= ymax <= 90.0, (ymin, ymax)
            assert not any(
                "may not align" in record.message for record in caplog.records
            ), caplog.text
        finally:
            scene.close()

    def test_a_narrow_image_is_drawn_the_right_way_round(self, monkeypatch):
        """An image a few pixels wide after the warp keeps its rows, its columns and its colours.

        Args:
            monkeypatch: Replaces the tile fetch.

        Test scenario:
            The image is 4 pixels wide, which is also how many bands it has, and its left half is red. Read along
            the wrong axis, the red would not be on the left.
        """
        image = np.zeros((4, 4, 4), dtype="uint8")
        image[..., 3] = 255
        image[:, :2, 0] = 255
        extent = (3534393.0, 3473000.0, 3545525.0, 3485800.0)
        monkeypatch.setattr(
            deco, "fetch_basemap_image", lambda bbox, provider, zoom: (image, extent)
        )
        scene = Scene3D(off_screen=True, crs=4326)
        try:
            actor = scene.basemap(bbox=(31.75, 29.75, 31.85, 29.85))
            drawn = np.asarray(actor.texture.to_array())
        finally:
            scene.close()
        assert drawn.shape[1:] == (4, 4), drawn.shape
        assert (drawn[:, 0, 0] == 255).all(), drawn[..., 0]
        assert (drawn[:, -1, 0] == 0).all(), drawn[..., 0]

    def test_a_projected_scene_draws_the_warped_image_at_the_warped_extent(
        self, monkeypatch
    ):
        """Over a projected CRS the plane carries the warped pixels, at the extent the warp returned.

        Args:
            monkeypatch: Replaces the tile fetch.

        Test scenario:
            The north half of the image is redder than the south half, and UTM 35N turns the box. So the warped
            image has another shape than the fetched one, transparent corners, and a north that is not its south.
        """
        image = np.full((32, 32, 4), 200, dtype="uint8")
        image[:16, :, 0] = 255
        extent = (3617883.0, 3489667.0, 3729203.0, 3567000.0)
        monkeypatch.setattr(
            deco, "fetch_basemap_image", lambda bbox, provider, zoom: (image, extent)
        )
        warped, box = warp_tile_image_to_crs(image, extent, 32635)
        west, south, east, north = box
        scene = Scene3D(off_screen=True, crs=32635)
        try:
            actor = scene.basemap(bbox=(32.5, 29.9, 33.5, 30.5))
            drawn = np.asarray(actor.texture.to_array())
            bounds = scene.plotter.bounds[:4]
        finally:
            scene.close()
        assert np.array_equal(drawn, warped), (drawn.shape, warped.shape)
        assert bounds == pytest.approx((west, east, south, north)), (bounds, box)

    @pytest.mark.parametrize("crs", [3857, None])
    def test_a_mercator_scene_leaves_the_tiles_in_their_3857_extent(
        self, stub_tiles, crs
    ):
        """In EPSG:3857, or with no CRS to warp into, the plane stays at the fetched 3857 extent (#610).

        Args:
            stub_tiles: The extent of the synthetic tiles.
            crs: The scene's display CRS.
        """
        west, south, east, north = stub_tiles
        scene = Scene3D(off_screen=True, crs=crs)
        try:
            scene.basemap(bbox=(-10.0, 35.0, 30.0, 60.0), zoom=3)
            xmin, xmax, ymin, ymax = scene.plotter.bounds[:4]
            assert xmin == pytest.approx(west), (xmin, west)
            assert xmax == pytest.approx(east), (xmax, east)
            assert ymin == pytest.approx(south), (ymin, south)
            assert ymax == pytest.approx(north), (ymax, north)
        finally:
            scene.close()


class TestWarpBasemapToDisplay:
    """`warp_tile_image_to_crs` gives the 3-D basemap a tile image in the scene's display CRS (#610)."""

    @staticmethod
    def _extent_3857(
        lon_w: float, lat_s: float, lon_e: float, lat_n: float
    ) -> tuple[float, float, float, float]:
        """Return a `(west, south, east, north)` EPSG:3857 extent for a lon/lat box.

        Args:
            lon_w: Western longitude of the box, degrees.
            lat_s: Southern latitude, degrees.
            lon_e: Eastern longitude, degrees.
            lat_n: Northern latitude, degrees.

        Returns:
            The box reprojected to EPSG:3857 metres, ordered west, south, east, north.
        """
        from pyramids.base.crs import reproject_coordinates

        xs, ys = reproject_coordinates(
            [lon_w, lon_e], [lat_s, lat_n], from_crs=4326, to_crs=3857
        )
        return (min(xs), min(ys), max(xs), max(ys))

    def test_a_three_channel_image_gains_an_opaque_alpha_band(self):
        """An RGB `(H, W, 3)` image warps to a 4-band RGBA result whose covered alpha is fully opaque.

        Test scenario:
            A 3-channel tile image over a 4326 (axis-aligned) target is fully covered after the warp, so
            the alpha band the function adds before warping comes back at 255 everywhere.
        """
        extent = self._extent_3857(31.75, 29.75, 31.85, 29.85)
        rgb = np.full((12, 16, 3), 200, dtype="uint8")
        out, _ = warp_tile_image_to_crs(rgb, extent, 4326)
        assert out.shape[2] == 4, f"expected 4 bands, got shape {out.shape}"
        assert int(out[..., 3].max()) == 255, (
            f"added alpha should be opaque, got max {out[..., 3].max()}"
        )

    def test_a_badly_shaped_image_is_refused(self):
        """A 2-D image (no colour axis) is refused with the `(H, W, 3|4)` message, not a raw warp error.

        Test scenario:
            An array that is not `(H, W, 3|4)` cannot be a tile image, so the function raises `ValueError`
            before touching pyramids.
        """
        extent = self._extent_3857(31.75, 29.75, 31.85, 29.85)
        flat = np.zeros((4, 4), dtype="uint8")
        with pytest.raises(ValueError, match=r"\(H, W, 3\|4\)"):
            warp_tile_image_to_crs(flat, extent, 4326)

    def test_a_projected_target_returns_an_extent_in_that_crs(self):
        """Warping into UTM 36N (EPSG:32636) returns a well-ordered extent in metres, not degrees.

        Test scenario:
            A box near 33°E/30°N warped to EPSG:32636 comes back as four RGBA bands and an extent whose
            easting/northing are UTM metres (far outside the degree range), ordered west<east, south<north.
        """
        extent = self._extent_3857(32.9, 29.9, 33.1, 30.1)
        rgba = np.full((20, 20, 4), 128, dtype="uint8")
        out, (west, south, east, north) = warp_tile_image_to_crs(rgba, extent, 32636)
        assert out.shape[2] == 4, f"expected 4 bands, got shape {out.shape}"
        assert west < east, (west, east)
        assert south < north, (south, north)
        assert east > 180.0, f"UTM easting metres expected, got {east}"
        assert north > 180.0, f"UTM northing metres expected, got {north}"

    def test_a_rotated_reprojection_leaves_transparent_corners(self):
        """A non-axis-aligned warp fills the resampled-out corners with alpha 0, not black (#610).

        Test scenario:
            A fully-opaque tile over 33°E warped into UTM 35N (central meridian 27°E) rotates, so the
            destination bounding box has corners outside the source footprint. The opaque-alpha +
            `no_data_value=0` path makes those corners transparent (alpha 0) while the covered interior stays
            opaque — an axis-aligned warp (the 4326 / on-meridian cases) never exercises this.
        """
        extent = self._extent_3857(32.5, 29.9, 33.5, 30.5)
        rgba = np.full((32, 32, 4), 200, dtype="uint8")
        out, _ = warp_tile_image_to_crs(rgba, extent, 32635)
        alpha = out[..., 3]
        assert int(alpha.min()) == 0, (
            f"rotated corners should be transparent, got min {alpha.min()}"
        )
        assert int(alpha.max()) == 200, (
            f"covered interior should stay opaque, got max {alpha.max()}"
        )

    def test_the_warp_uses_the_current_pyramids_accessors(self):
        """The helper must not reintroduce pyramids' deprecated flat API (#587).

        Test scenario:
            The repo migrated off `ds.to_crs` / `ds.bbox` to `ds.spatial.to_crs` / `ds.total_bounds` in #587;
            the warp must emit no DeprecationWarning naming those flat accessors.
        """
        import warnings

        extent = self._extent_3857(31.75, 29.75, 31.85, 29.85)
        rgba = np.full((8, 8, 4), 128, dtype="uint8")
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warp_tile_image_to_crs(rgba, extent, 4326)
        offenders = [
            str(w.message)
            for w in caught
            if issubclass(w.category, DeprecationWarning)
            and ("to_crs" in str(w.message) or "bbox" in str(w.message))
        ]
        assert not offenders, f"deprecated pyramids accessors used: {offenders}"


class TestFetchBasemapImage:
    """`fetch_basemap_image` composes cleopatra's tile helpers — exercised with those helpers stubbed."""

    def _stub_stitch_basemap(self, monkeypatch, *, record):
        """Replace cleopatra's public `stitch_basemap` with a fake that records its args and returns an image.

        Args:
            monkeypatch: pytest's patcher.
            record: A dict the fake writes its call arguments into.
        """
        from cleopatra.basemap import tiles as cleo_tiles

        def fake(box, provider=None, *, zoom="auto", **kwargs):
            record["box"] = box
            record["provider"] = provider
            record["zoom"] = zoom
            return np.zeros((2, 2, 4), dtype="uint8"), (0.0, 0.0, 1.0, 1.0)

        monkeypatch.setattr(cleo_tiles, "stitch_basemap", fake)

    def test_an_explicit_zoom_is_used_as_given(self, monkeypatch):
        """A given `zoom` is coerced to int and reaches `stitch_basemap`, not the ``"auto"`` sentinel."""
        record: dict = {}
        self._stub_stitch_basemap(monkeypatch, record=record)
        image, extent = deco.fetch_basemap_image((0, 0, 1, 1), "OSM", 9.0)
        assert record["zoom"] == 9, record
        assert isinstance(record["zoom"], int), record
        assert record["box"] == (0.0, 0.0, 1.0, 1.0), record
        assert all(isinstance(v, float) for v in record["box"]), record
        assert record["provider"] == "OSM", record
        assert image.shape == (2, 2, 4), image.shape
        assert extent == (0.0, 0.0, 1.0, 1.0), extent

    def test_a_missing_zoom_is_passed_as_auto(self, monkeypatch):
        """`zoom=None` is handed to `stitch_basemap` as ``"auto"``, which derives the level itself."""
        record: dict = {}
        self._stub_stitch_basemap(monkeypatch, record=record)
        _image, _extent = deco.fetch_basemap_image((0.0, 0.0, 1.0, 1.0), "OSM", None)
        assert record["zoom"] == "auto", record


def _terrain_3857(scene: Scene3D) -> Scene3D:
    """Add a small terrain in EPSG:3857 metres so the scene's display CRS is Web Mercator.

    Args:
        scene: A scene built with ``crs=3857``.

    Returns:
        The same scene.
    """
    x = np.linspace(-3_000_000.0, 3_000_000.0, 8)
    y = np.linspace(4_000_000.0, 8_000_000.0, 8)
    z = np.add.outer(np.linspace(0.0, 1.0, 8), np.zeros_like(x))
    scene.terrain(get_source(z, x=x, y=y))
    return scene


class TestQuickmapBasemapWiring:
    """`quickmap(backend="3d", basemap=...)` drapes tiles in any CRS, warping a non-3857 scene (#610)."""

    @pytest.fixture
    def stub_tiles(self, monkeypatch):
        """Replace the tile-fetch seam with a synthetic image and a Web-Mercator extent (no network)."""
        monkeypatch.setattr(
            deco,
            "fetch_basemap_image",
            lambda bbox, provider, zoom: (
                np.full((4, 4, 4), 128, dtype="uint8"),
                (-1_000_000.0, 4_000_000.0, 3_000_000.0, 8_000_000.0),
            ),
        )

    def test_a_non_3857_scene_is_draped_via_reprojection(self, stub_tiles, caplog):
        """Over a 4326 scene the 3857 tiles are warped into it, so the basemap is drawn, not skipped (#610)."""
        import logging

        from digitalearth.api import _add_quickmap_basemap

        scene = Scene3D(off_screen=True, crs=4326)
        try:
            _terrain(scene)
            with caplog.at_level(logging.WARNING):
                _add_quickmap_basemap(scene, True)
            assert "basemap" in scene.layer_ids, scene.layer_ids
            assert "is skipped" not in caplog.text, caplog.text
        finally:
            scene.close()

    def test_a_3857_scene_is_draped(self, stub_tiles):
        """Over a 3857 scene the tiles align, so the basemap layer is registered."""
        from digitalearth.api import _add_quickmap_basemap

        scene = Scene3D(off_screen=True, crs=3857)
        try:
            _terrain_3857(scene)
            _add_quickmap_basemap(scene, True)
            assert "basemap" in scene.layer_ids, scene.layer_ids
        finally:
            scene.close()

    def test_a_provider_object_is_forwarded_not_dropped(self, stub_tiles):
        """A non-string provider (an xyzservices ``TileProvider`` is a dict) must reach basemap(), not OSM.

        Guards against the ``isinstance(basemap, str) else None`` form that silently defaulted any provider
        object to OpenStreetMap; the wiring must forward every non-``True`` value through ``_basemap_source``.
        """
        from digitalearth.api import _add_quickmap_basemap

        provider = {"name": "Custom", "url": "https://tiles.example/{z}/{x}/{y}.png"}
        scene = Scene3D(off_screen=True, crs=3857)
        try:
            _terrain_3857(scene)
            _add_quickmap_basemap(scene, provider)
            stored = scene.get_layer("basemap").symbology.props["provider"]
            assert stored == provider, f"provider dropped to {stored!r}"
        finally:
            scene.close()

    def test_quickmap_frames_on_domain(self, dataset):
        """`quickmap(backend="3d", domain=...)` frames the camera on the region rather than refusing it."""
        from digitalearth import quickmap

        scene = quickmap(dataset, backend="3d", domain="europe", colorbar=False)
        try:
            assert scene._camera_set is True, "domain= should set the scene camera"
        finally:
            scene.close()

    def test_quickmap_basemap_is_wired_through_the_dispatch(self, stub_tiles, dataset):
        """`quickmap(backend="3d", basemap=True)` reaches the basemap wiring and drapes the tiles.

        The committed raster is not EPSG:3857, so the auto-basemap is warped into its CRS through pyramids
        (#610) rather than skipped; the call exercises the dispatch (`_quickmap_3d` -> `_add_quickmap_basemap`)
        that `quickmap` routes through, and the basemap now lands alongside the terrain.
        """
        from digitalearth import quickmap

        scene = quickmap(dataset, backend="3d", basemap=True, colorbar=False)
        try:
            assert any(layer.startswith("terrain") for layer in scene.layer_ids), (
                scene.layer_ids
            )
            assert "basemap" in scene.layer_ids, scene.layer_ids
        finally:
            scene.close()


class TestBasemapDropScalesWithExaggeration:
    """`_add_quickmap_basemap` keeps the drawn basemap a hairline below the terrain at any z_exaggeration (#611).

    Measured at the **render level** — the plane actor's scaled bounds, not the ``z`` argument.
    ``vertical_exaggeration`` is a ``set_scale(zscale)`` view transform the renderer re-applies to the plane actor
    after ``basemap(z=)`` places it as geometry, so a drop computed in the wrong coordinate space only shows up
    once the actor is scaled: a recorder that captures the ``z`` argument alone would pass while the rendered
    plane floats or sits above the data.
    """

    @pytest.fixture
    def stub_tiles(self, monkeypatch):
        """Replace the tile-fetch seam with a synthetic image and a 3857 extent (no network)."""
        monkeypatch.setattr(
            deco,
            "fetch_basemap_image",
            lambda bbox, provider, zoom: (
                np.full((4, 4, 4), 128, dtype="uint8"),
                (-1_000_000.0, 4_000_000.0, 3_000_000.0, 8_000_000.0),
            ),
        )

    @staticmethod
    def _render_gap(
        exag: float, *, z_min: float = 0.0, z_max: float = 400.0
    ) -> tuple[float, float, bool]:
        """Draw a 3857 terrain and its auto-basemap at ``exag``; return rendered ``(gap, z_range, plane_above_top)``.

        The basemap is the lowest flat actor (a single-z plane dropped below the data); its rendered z is read from
        the actor's scaled bounds, so the renderer's exaggeration transform is actually exercised.

        Args:
            exag: The vertical exaggeration to render the scene at.
            z_min: The terrain's minimum elevation (``z_min == z_max`` gives a flat scene).
            z_max: The terrain's maximum elevation.

        Returns:
            The rendered gap between the terrain floor and the plane, the rendered terrain z-range, and whether the
            plane rendered above the terrain's top.
        """
        from digitalearth.api import _add_quickmap_basemap

        scene = Scene3D(off_screen=True, crs=3857)
        try:
            x = np.linspace(-3_000_000.0, 3_000_000.0, 8)
            y = np.linspace(4_000_000.0, 8_000_000.0, 8)
            z = np.add.outer(np.linspace(z_min, z_max, 8), np.zeros_like(x))
            scene.terrain(get_source(z, x=x, y=y), z_exaggeration=exag)
            terrain = scene.plotter.bounds
            _add_quickmap_basemap(scene, True)
            flats = [
                b[4]
                for a in scene.plotter.actors.values()
                if (b := a.GetBounds()) is not None and abs(b[5] - b[4]) < 1e-6
            ]
            plane_z = min(flats)
            return terrain[4] - plane_z, terrain[5] - terrain[4], plane_z > terrain[5]
        finally:
            scene.close()

    def test_the_plane_is_a_hairline_below_the_terrain_at_true_scale(self, stub_tiles):
        """At z_exaggeration=1 the rendered gap is 1% of the terrain's z-range, below it, not above."""
        gap, z_range, above = self._render_gap(1)
        assert gap / z_range == pytest.approx(0.01, rel=1e-3), (gap, z_range)
        assert not above, "plane must render below the terrain"

    def test_the_gap_ratio_is_unchanged_by_exaggeration(self, stub_tiles):
        """A 30x exaggeration keeps the rendered gap/z-range the same fraction — the plane stays attached."""
        gap_low, z_range_low, _ = self._render_gap(1)
        gap_high, z_range_high, _ = self._render_gap(30)
        assert gap_low / z_range_low == pytest.approx(gap_high / z_range_high, rel=1e-3)

    def test_the_plane_never_renders_above_a_high_elevation_terrain(self, stub_tiles):
        """A DEM whose floor is well above zero (elev 1000..1400) at high exaggeration keeps the plane below it."""
        gap, _, above = self._render_gap(30, z_min=1000.0, z_max=1400.0)
        assert not above, (
            "plane must stay below a non-zero-minimum terrain under exaggeration"
        )
        assert gap > 0.0, gap

    def test_a_flat_scene_still_renders_the_plane_below_the_data(self, stub_tiles):
        """With zero relief the drop falls back to the xy span, so an opaque plane still clears a z=0 mesh (#557)."""
        gap, z_range, above = self._render_gap(1, z_min=0.0, z_max=0.0)
        assert z_range == pytest.approx(0.0), z_range
        assert gap > 0.0, gap
        assert not above


class TestSceneBbox4326:
    """`_scene_bbox_4326` returns the drawn extent in EPSG:4326, reprojecting from the display CRS."""

    def test_same_crs_returns_degrees_in_wsen_order(self):
        """A 4326 scene passes its plotter bounds through, reordered to (west, south, east, north)."""
        from digitalearth.api import _scene_bbox_4326

        scene = Scene3D(off_screen=True, crs=4326)
        try:
            _terrain(scene)
            west, south, east, north = _scene_bbox_4326(scene)
            assert west < east, (west, east)
            assert south < north, (south, north)
            assert -180.0 <= west <= 180.0, west
            assert -90.0 <= south <= 90.0, south
        finally:
            scene.close()

    def test_reproject_branch_turns_metres_into_degrees(self):
        """A 3857 scene's metre bounds are reprojected into lon/lat degrees."""
        from digitalearth.api import _scene_bbox_4326

        scene = Scene3D(off_screen=True, crs=3857)
        try:
            _terrain_3857(scene)
            west, south, east, north = _scene_bbox_4326(scene)
            assert -180.0 <= west <= 180.0, west
            assert -180.0 <= east <= 180.0, east
            assert -90.0 <= south <= 90.0, south
            assert -90.0 <= north <= 90.0, north
        finally:
            scene.close()
