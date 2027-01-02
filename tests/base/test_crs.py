"""Tests for the engine-neutral CRS layer: the readers, and the off-limb signal ``reproject`` raises.

The readers are ``source_epsg``, ``declared_crs``, ``is_geographic`` and ``authority_code``. ``reproject`` is
tested here on **real** off-limb geometry rather than a patched warp, because the vector half of the contract
is precisely that nothing raises on its own: geopandas warps an unplaceable geometry to ``inf`` and reports
success, so only real data proves the guard reads it.
"""

import geopandas as gpd
import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference
from pyramids.feature import FeatureCollection
from shapely.geometry import Point

from digitalearth.base.crs import (
    OffLimbError,
    authority_code,
    declared_crs,
    is_geographic,
    reproject,
    skips_off_limb,
    source_epsg,
    warp_tile_image_to_crs,
)
from digitalearth.base.custom import MissingObject

#: An orthographic projection centred on the Gulf of Guinea — everything past a quarter turn from (0, 0) is
#: behind its limb, which is what makes "visible" and "hidden" fixtures a matter of longitude alone.
ATLANTIC = "+proj=ortho +lat_0=0 +lon_0=0"


def _points(*lonlat):
    """A lon/lat ``FeatureCollection`` of the given points.

    Args:
        *lonlat: One ``(lon, lat)`` pair per point.

    Returns:
        pyramids.feature.FeatureCollection: the points, in EPSG:4326.
    """
    geometry = [Point(lon, lat) for lon, lat in lonlat]
    return FeatureCollection(gpd.GeoDataFrame(geometry=geometry, crs=4326))


class _FakeCRS:
    """Stand-in for a pyproj CRS exposing only to_epsg()."""

    def __init__(self, code):
        self._code = code

    def to_epsg(self):
        """Return the configured EPSG code (or None)."""
        return self._code


class _FakeFeatures:
    """Stand-in for a FeatureCollection/GeoDataFrame with .epsg and .crs attributes."""

    def __init__(self, epsg=None, crs=None):
        self.epsg = epsg
        self.crs = crs


class TestSourceEpsg:
    """Tests for source_epsg."""

    def test_prefers_epsg_attribute(self):
        """source_epsg returns the .epsg attribute when present.

        Test scenario:
            With .epsg set, .crs is never consulted (even if it would give a different code).
        """
        feats = _FakeFeatures(epsg=32618, crs=_FakeCRS(4326))
        assert source_epsg(feats) == 32618, "should return the .epsg attribute first"

    def test_falls_back_to_crs_to_epsg(self):
        """source_epsg derives the code from .crs when .epsg is None.

        Test scenario:
            With .epsg None but .crs.to_epsg() yielding a code, that code is returned.
        """
        feats = _FakeFeatures(epsg=None, crs=_FakeCRS(4326))
        assert source_epsg(feats) == 4326, "should fall back to crs.to_epsg()"

    def test_returns_default_when_unresolved(self):
        """source_epsg returns the default when neither .epsg nor .crs gives a code.

        Test scenario:
            .epsg None and .crs.to_epsg() None -> the (default None) is returned.
        """
        feats = _FakeFeatures(epsg=None, crs=_FakeCRS(None))
        assert source_epsg(feats) is None, (
            "unresolved CRS should give the default (None)"
        )

    def test_custom_default(self):
        """source_epsg returns a custom default when nothing resolves.

        Test scenario:
            With no .epsg and no .crs at all, the explicit default (4326) is returned.
        """
        feats = _FakeFeatures(epsg=None, crs=None)
        assert source_epsg(feats, 4326) == 4326, "should return the supplied default"


#: Every spelling ``Source.crs`` is documented to accept, paired with the answer it must give.
CRS_SPELLINGS = [
    (4326, True),
    (3857, False),
    ("EPSG:4326", True),
    ("EPSG:3857", False),
    ("epsg:4326", True),
    ("epsg:3857", False),
    ("+proj=longlat +datum=WGS84 +no_defs", True),
    ("+proj=ortho +lat_0=53 +lon_0=4", False),
]


class TestIsGeographic:
    """Tests for is_geographic — the geographic/projected question, read by pyramids."""

    @pytest.mark.parametrize("crs, geographic", CRS_SPELLINGS)
    def test_every_documented_spelling_is_read(self, crs, geographic):
        """Each form the ``Source.crs`` contract blesses answers the same way.

        Test scenario:
            The contract allows an EPSG int, an ``"EPSG:<code>"`` string (either case) and a proj4/WKT
            definition. A reader that understood only the int spelling answered "unknown" for the rest, which
            let a projected source spelled ``"EPSG:3857"`` through globe()'s geographic gate.
        """
        assert is_geographic(crs) is geographic, (
            f"{crs!r} should read as geographic={geographic}, got {is_geographic(crs)!r}"
        )

    def test_wkt_is_read_too(self):
        """A CRS given as WKT — what a warped pyramids dataset reports — is read like any other spelling.

        Test scenario:
            ``declared_crs`` falls back to the projection definition, which pyramids hands over as WKT, so
            that spelling has to reach the same answer as the code it was built from.
        """
        from pyramids.base.crs import crs_from_user_input

        assert is_geographic(crs_from_user_input(4326).to_wkt()) is True, (
            "WGS84 as WKT is geographic"
        )
        assert is_geographic(crs_from_user_input(32618).to_wkt()) is False, (
            "UTM 18N as WKT is projected"
        )

    @pytest.mark.parametrize("crs", [None, "not-a-crs", "", True, False, object()])
    def test_an_unreadable_crs_is_unknown_not_projected(self, crs):
        """Anything pyramids cannot interpret is ``None`` — never a confident "projected".

        Test scenario:
            Callers branch on the three answers; reporting an unreadable CRS as ``False`` would refuse data
            over a CRS nobody ever read. Booleans are ``int`` subclasses in Python, so they have to be
            rejected rather than resolved as the codes 0/1.
        """
        assert is_geographic(crs) is None, (
            f"{crs!r} is not a readable CRS, so the answer must be None"
        )


class TestDeclaredCrs:
    """Tests for declared_crs — an input's own CRS: its code, else its definition."""

    def test_a_coded_raster_reports_its_code(self):
        """A raster with an authority code answers with the code itself.

        Test scenario:
            The common case: pyramids resolves the code, and the code is the most useful spelling.
        """
        dataset = Dataset.from_array(
            np.ones((4, 4), "float32"),
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 0.0, 0.0, -1.0), epsg=4326),
        )
        assert declared_crs(dataset) == 4326, "an EPSG raster reports its code"

    def test_a_code_less_projection_reports_its_definition(self):
        """With no authority code the projection definition is reported, not ``None``.

        Test scenario:
            A warp into an orthographic CRS leaves ``epsg is None``; answering ``None`` there would claim the
            CRS is unknown when the coordinates plainly have an address — and is_geographic could then never
            tell the globe that such a source is projected.
        """
        warped = Dataset.from_array(
            np.ones((20, 20), "float32"),
            geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
        ).spatial.to_crs("+proj=ortho +lat_0=53 +lon_0=4")
        assert warped.epsg is None, "the fixture must be the code-less case"
        definition = declared_crs(warped)
        assert definition, "a code-less projection must still report its definition"
        assert is_geographic(definition) is False, (
            f"the reported definition must read as projected, got {definition!r}"
        )

    def test_an_input_declaring_no_crs_is_unknown(self):
        """A raw array declares no CRS at all — the one case that means "unknown".

        Test scenario:
            ``None`` is reserved for genuinely unknown, which is what keeps the globe's coordinate-range
            fallback reachable for raw arrays.
        """
        assert declared_crs(np.zeros((2, 2))) is None, (
            "a bare numpy array declares no CRS"
        )


class TestPlacedNowhereIsUnreadable:
    """An extent that cannot be read answers nothing, rather than reporting off-limb."""

    def test_an_object_with_no_extent_is_not_called_off_limb(self):
        """A value with no ``total_bounds`` is not off-limb — it is simply not a collection.

        Test scenario:
            The check exists to catch data that warped to nowhere. Anything it cannot read must fall through
            silently, because inventing an off-limb report for an unreadable object would refuse layers that
            were never the subject of the rule.
        """
        from digitalearth.base.crs import _placed_nowhere

        assert _placed_nowhere(object()) is False, (
            "an object with no total_bounds must not be reported as off-limb"
        )

    def test_an_extent_that_raises_is_not_called_off_limb(self):
        """An extent whose access raises is treated the same way as one that is absent.

        Test scenario:
            ``total_bounds`` is a property on a real collection and can raise for a malformed frame; the
            guard must answer "nothing to say" rather than turn an unrelated failure into an OffLimbError.
        """
        from digitalearth.base.crs import _placed_nowhere

        class Exploding:
            """A stand-in whose extent cannot be read."""

            @property
            def total_bounds(self):
                """Raise, as a malformed collection's extent would."""
                raise RuntimeError("malformed frame")

        assert _placed_nowhere(Exploding()) is False, (
            "an unreadable extent must not be reported as off-limb"
        )


class TestReprojectOffLimb:
    """Tests for reproject — the one signal both data families reach when nothing lands in view."""

    def test_a_vector_layer_behind_the_limb_is_reported_off_limb(self):
        """Real off-limb geometry raises, without anything monkeypatched.

        Test scenario:
            The raster half of the contract is GDAL raising and the wording being translated. The vector
            half has no exception to translate: geopandas warps every unplaceable point to ``(inf, inf)``
            and calls that a success, so a guard reading only exceptions could never fire for a vector
            layer — and the decorator every vector builder carries would have meant nothing.
        """
        far_side = _points((175.0, 5.0), (170.0, 10.0))
        with pytest.raises(OffLimbError, match="finite coordinate"):
            reproject(far_side, ATLANTIC)

    def test_a_visible_vector_layer_comes_back_warped(self):
        """Geometry the projection can place is returned, with a finite extent.

        Test scenario:
            The guard must not cost the ordinary case anything: the same call on the near side returns the
            warped layer rather than raising.
        """
        warped = reproject(_points((0.0, 0.0), (5.0, 5.0)), ATLANTIC)
        assert np.isfinite(np.asarray(warped.total_bounds, dtype="float64")).all(), (
            f"a visible layer must warp to a finite extent, got {warped.total_bounds}"
        )

    def test_a_partly_hidden_vector_layer_is_not_off_limb(self):
        """A layer with even one placeable geometry is returned, not skipped.

        Test scenario:
            "Off-limb" means *nothing* landed, exactly as it does for a raster — a warp that hides half the
            points still has something to draw, and reporting it as empty would drop the visible half.
        """
        warped = reproject(_points((0.0, 0.0), (175.0, 5.0)), ATLANTIC)
        assert np.isfinite(np.asarray(warped.total_bounds, dtype="float64")).any(), (
            f"the visible point must survive, got {warped.total_bounds}"
        )

    def test_an_empty_layer_is_not_blamed_on_the_projection(self):
        """An empty collection warps to an empty one instead of being called off-limb.

        Test scenario:
            An empty layer has a non-finite extent too (``total_bounds`` is all-NaN), so a guard reading the
            output alone would accuse the projection of hiding data that was never there. The input's own
            extent is what tells the two apart.
        """
        warped = reproject(_points(), ATLANTIC)
        assert len(warped) == 0, f"an empty layer must stay empty, got {len(warped)}"

    def test_a_raster_off_the_limb_still_reports_gdal_s_case(self):
        """The raster half is untouched: GDAL's refusal is still translated, in its own wording.

        Test scenario:
            The two readings share one exception type, so the raster message has to stay distinguishable —
            it is what tells a maintainer which half of the guard fired.
        """
        raster = Dataset.from_array(
            np.ones((20, 20), "float32"),
            geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
        )
        with pytest.raises(OffLimbError, match="too few sample points"):
            reproject(raster, "+proj=ortho +lat_0=15 +lon_0=-175")


class _Scene:
    """A scene with the one hook the decorator calls, and builders that end in each way one can."""

    def __init__(self, strict=False):
        """Start with nothing skipped.

        Args:
            strict: Whether the hook raises the error it is given.
        """
        self.strict = strict
        self.skipped = []

    def _skip_off_limb(self, layer, error):
        """Record the skip, or refuse it.

        Args:
            layer: The builder's name.
            error: What it raised.

        Returns:
            Nothing a caller should see.

        Raises:
            OffLimbError: the error itself, when the scene is strict.
        """
        if self.strict:
            raise error
        self.skipped.append((layer, error))
        return "the hook's own answer"

    @skips_off_limb
    def points(self, data, *, name=None):
        """Draw points.

        Args:
            data: An exception to raise, or what to return.
            name: Returned beside `data`.

        Returns:
            Both arguments.
        """
        if isinstance(data, Exception):
            raise data
        return data, name


class TestSkipsOffLimb:
    """`skips_off_limb` — a layer with nothing to draw is the scene's to answer."""

    def test_a_builder_that_draws_is_left_alone(self):
        """Its arguments go in and its answer comes out."""
        answer = _Scene().points("wells", name="w")
        assert answer == ("wells", "w"), answer

    def test_an_off_limb_layer_reaches_the_hook_by_name(self):
        """The hook is told which method the caller used and what went wrong."""
        scene = _Scene()
        error = OffLimbError("behind the limb")
        scene.points(error)
        assert scene.skipped == [("points", error)], scene.skipped

    def test_a_skip_answers_with_the_scene(self):
        """What the hook returns is not what the caller gets, so a chain goes on."""
        scene = _Scene()
        answer = scene.points(OffLimbError("behind the limb"))
        assert answer is scene, repr(answer)

    def test_a_missing_object_is_skipped_too(self):
        """It derives from `OffLimbError`: either way the layer has nothing to draw."""
        scene = _Scene()
        error = MissingObject("the object of layer 'wells' is not in this process")
        scene.points(error)
        assert scene.skipped == [("points", error)], scene.skipped

    def test_a_hook_that_raises_is_heard(self):
        """Which is how a scene built with `strict=True` refuses the layer."""
        error = OffLimbError("behind the limb")
        scene = _Scene(strict=True)
        with pytest.raises(OffLimbError) as refusal:
            scene.points(error)
        assert refusal.value is error, repr(refusal.value)

    @pytest.mark.parametrize(
        "error",
        [
            ValueError("a bad keyword"),
            KeyError("column"),
            RuntimeError("the engine failed"),
        ],
        ids=lambda error: type(error).__name__,
    )
    def test_any_other_error_is_the_callers(self, error):
        """A mistake in the call is never skipped, and neither is a failure of the engine.

        Args:
            error: What the builder raises. `OffLimbError` is a `RuntimeError`, and a plain one is not a layer
                with nothing to draw.
        """
        scene = _Scene()
        with pytest.raises(type(error)):
            scene.points(error)
        assert scene.skipped == [], scene.skipped

    def test_the_builder_keeps_its_name_and_docstring(self):
        """The docs and a traceback show the builder, not the wrapper."""
        named = (_Scene.points.__name__, _Scene.points.__doc__.splitlines()[0])
        assert named == ("points", "Draw points."), named

    def test_the_guard_can_be_found_on_a_builder(self):
        """A test that asks which builders carry it looks for `__wrapped__`."""
        assert hasattr(_Scene.points, "__wrapped__"), "set by `functools.wraps`"


class TestAuthorityCode:
    """Tests for authority_code — the EPSG code read out of a definition, by pyramids."""

    def test_a_definition_is_read_down_to_its_authority_block(self):
        """WKT carrying an authority block answers with that code.

        Test scenario:
            ``declared_crs`` hands a warped dataset's WKT on to ``Source``, so the code-or-None question is
            regularly asked of a full definition rather than an ``"EPSG:<code>"`` string.
        """
        from pyramids.base.crs import crs_from_user_input

        assert authority_code(crs_from_user_input(3857).to_wkt()) == 3857, (
            "Web Mercator as WKT still names EPSG:3857"
        )

    @pytest.mark.parametrize(
        "crs", ["+proj=ortho +lat_0=53 +lon_0=4", "not-a-crs", "", None]
    )
    def test_anything_without_a_code_is_none(self, crs):
        """A code-less projection, and anything unreadable, answer ``None``.

        Args:
            crs: The CRS under test.

        Test scenario:
            ``None`` has to keep meaning "no code to name" — the reader may not guess one for a projection
            that genuinely has none, nor raise on input it cannot parse.
        """
        assert authority_code(crs) is None, f"{crs!r} names no authority code"


class TestWarpTileImageToCrs:
    """`warp_tile_image_to_crs` reprojects a Web-Mercator tile image into a display CRS through pyramids."""

    def test_rgb_image_gains_an_opaque_alpha_band(self):
        """A 3-band RGB tile comes back 4-band RGBA with a fully opaque alpha where it was painted.

        Test scenario:
            An `(H, W, 3)` image has no alpha; the warp adds an opaque one before reprojecting so the
            resampled-out corners (filled with the `0` no-data value) read transparent, not black. The image
            is wider than it is high, so the alpha band has to be cut to its rows and columns in that order.
        """
        image = np.full((12, 16, 3), 200, dtype="uint8")
        warped, _ = warp_tile_image_to_crs(image, (0.0, 0.0, 1113.0, 1113.0), 4326)
        assert warped.shape[2] == 4, (
            f"a warped tile must be RGBA, got shape {warped.shape}"
        )
        assert warped.dtype == np.uint8, (
            f"a warped tile must be uint8, got {warped.dtype}"
        )
        assert int(warped[..., 3].max()) == 255, (
            f"the added alpha must be opaque where painted, got max {int(warped[..., 3].max())}"
        )

    def test_rgba_image_keeps_its_own_alpha(self):
        """A 4-band RGBA tile is warped as-is, its alpha carried through, not overwritten with 255.

        Test scenario:
            Passing an image that already has an alpha band must skip the opaque-band step; a semi-opaque
            alpha of 128 survives the bilinear warp in the image interior.
        """
        image = np.dstack(
            [np.full((8, 8), 200, "uint8")] * 3 + [np.full((8, 8), 128, "uint8")]
        )
        warped, _ = warp_tile_image_to_crs(image, (0.0, 0.0, 1113.0, 1113.0), 4326)
        assert warped.shape[2] == 4, (
            f"a warped RGBA tile stays 4-band, got shape {warped.shape}"
        )
        painted = warped[..., 3][warped[..., 3] > 0]
        assert 120 <= int(np.median(painted)) <= 136, (
            f"the original alpha of 128 must be preserved, got median {int(np.median(painted))}"
        )

    def test_extent_comes_back_in_the_display_crs(self):
        """The returned extent is in the target CRS units: a tiny 3857 metre box becomes ~0.01 degrees.

        Test scenario:
            A 1113 m square at the EPSG:3857 origin reprojects to about 0.01 degrees in EPSG:4326, so the
            returned ``(west, south, east, north)`` is degree-scaled, not metre-scaled.
        """
        _, (west, south, east, north) = warp_tile_image_to_crs(
            np.zeros((4, 4, 3), "uint8"), (0.0, 0.0, 1113.0, 1113.0), 4326
        )
        assert round(west, 3) + 0.0 == 0.0, f"west must stay at the origin, got {west}"
        assert round(south, 3) + 0.0 == 0.0, (
            f"south must stay at the origin, got {south}"
        )
        assert round(east, 3) == 0.01, (
            f"a 1113 m box must reproject east to ~0.01 degrees, got {east}"
        )
        assert round(north, 3) == 0.01, (
            f"a 1113 m box must reproject north to ~0.01 degrees, got {north}"
        )

    @pytest.mark.parametrize(
        "bad",
        [
            np.zeros((4, 4), "uint8"),
            np.zeros((4, 4, 5), "uint8"),
            np.zeros((4, 4, 1), "uint8"),
        ],
        ids=["2d", "5-band", "1-band"],
    )
    def test_a_non_rgb_image_is_refused(self, bad):
        """An array that is not ``(H, W, 3|4)`` raises ``ValueError`` naming its shape.

        Args:
            bad: An image array of an unsupported shape.

        Test scenario:
            Only RGB/RGBA tile images can be warped; anything else must fail fast rather than mangle bands.
        """
        with pytest.raises(ValueError, match=r"\(H, W, 3\|4\) RGB") as exc:
            warp_tile_image_to_crs(bad, (0.0, 0.0, 1113.0, 1113.0), 4326)
        assert str(bad.shape) in str(exc.value), (
            f"the error must name the offending shape {bad.shape}, got: {exc.value}"
        )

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
