"""Tests for DC.1-DC.3 — named projections, projection_frame, graticule."""

import numpy as np
import pytest

from digitalearth.static.view import projections


class TestRegistry:
    """Tests for the named-projection registry."""

    def test_epsg_projection(self):
        """An EPSG-coded projection resolves to its integer code."""
        assert projections.get("web_mercator") == 3857
        assert projections.get("polar_south") == 3031

    def test_parametrised_proj4(self):
        """orthographic builds a proj4 string with the given centre."""
        spec = projections.get("orthographic", lon=-9, lat=39)
        assert "+proj=ortho" in spec
        assert "+lat_0=39" in spec
        assert "+lon_0=-9" in spec

    def test_case_insensitive(self):
        """Name lookup is case-insensitive."""
        assert projections.get("Robinson") == projections.robinson()

    def test_unknown_raises(self):
        """An unregistered name raises KeyError."""
        with pytest.raises(KeyError, match="unknown projection"):
            projections.get("atlantis")

    def test_polar_north_epsg(self):
        """polar_north resolves to the NSIDC north EPSG code (3413)."""
        assert projections.get("polar_north") == 3413
        assert projections.polar_north() == 3413

    def test_mollweide_proj4(self):
        """mollweide builds a centred equal-area proj4 string."""
        spec = projections.get("mollweide", lon=20)
        assert "+proj=moll" in spec
        assert "+lon_0=20" in spec


class TestNewNamedProjections:
    """Tests for PAR-E1 — the added named projection constructors."""

    def test_geostationary(self):
        """geostationary builds a geos proj4 string with the satellite height and sub-point longitude."""
        spec = projections.get("geostationary", lon=-75)
        assert "+proj=geos" in spec
        assert "+lon_0=-75" in spec
        assert "+h=" in spec

    def test_nearside_perspective(self):
        """nearside_perspective builds an nsper proj4 string centred on the viewpoint."""
        spec = projections.get("nearside_perspective", lon=5, lat=40, height=2000000)
        assert "+proj=nsper" in spec
        assert "+lat_0=40" in spec
        assert "+lon_0=5" in spec
        assert "+h=2000000" in spec

    def test_utm_north_epsg(self):
        """A northern UTM zone resolves to its WGS84 EPSG code (326zz)."""
        assert projections.get("utm", zone=31) == 32631
        assert projections.utm(zone=1) == 32601

    def test_utm_south_epsg(self):
        """A southern UTM zone resolves to the 327zz band."""
        assert projections.get("utm", zone=31, south=True) == 32731

    def test_utm_rejects_bad_zone(self):
        """A zone outside 1..60 is rejected before building a bogus code."""
        with pytest.raises(ValueError, match="UTM zone"):
            projections.utm(zone=0)

    def test_stereographic(self):
        """stereographic builds a stere proj4 string centred on (lon, lat)."""
        spec = projections.get("stereographic", lon=10, lat=-70)
        assert "+proj=stere" in spec
        assert "+lat_0=-70" in spec
        assert "+lon_0=10" in spec

    def test_albers_equal_area(self):
        """albers_equal_area carries both standard parallels and the origin."""
        spec = projections.get("albers_equal_area", lat_1=29.5, lat_2=45.5, lon_0=-96)
        assert "+proj=aea" in spec
        assert "+lat_1=29.5" in spec
        assert "+lat_2=45.5" in spec
        assert "+lon_0=-96" in spec

    def test_lambert_conformal(self):
        """lambert_conformal carries both standard parallels."""
        spec = projections.get("lambert_conformal", lat_1=33, lat_2=45, lon_0=-100)
        assert "+proj=lcc" in spec
        assert "+lat_1=33" in spec
        assert "+lat_2=45" in spec

    def test_sinusoidal(self):
        """sinusoidal builds an equal-area sinu proj4 string centred on lon."""
        spec = projections.get("sinusoidal", lon=15)
        assert "+proj=sinu" in spec
        assert "+lon_0=15" in spec

    def test_equal_earth(self):
        """equal_earth builds an eqearth proj4 string centred on lon."""
        spec = projections.get("equal_earth", lon=-20)
        assert "+proj=eqearth" in spec
        assert "+lon_0=-20" in spec

    def test_all_new_names_registered(self):
        """Every new constructor is reachable through the registry and exported."""
        for name in (
            "geostationary",
            "nearside_perspective",
            "utm",
            "stereographic",
            "albers_equal_area",
            "lambert_conformal",
            "sinusoidal",
            "equal_earth",
        ):
            assert name in projections.PROJECTIONS, name
            assert name in projections.__all__, name


class TestConvexHull:
    """Tests for the pure-numpy convex-hull helper (degenerate small-point cases)."""

    def test_single_point_closes_to_itself(self):
        """A single point returns itself repeated (a closed degenerate ring)."""
        ring = projections._convex_hull(np.array([[1.0, 2.0]]))
        assert ring.shape[1] == 2
        assert len(ring) == 2
        np.testing.assert_allclose(ring[0], ring[-1])

    def test_two_points_close(self):
        """Two distinct points return a 2-vertex ring (fewer than 3 points -> no hull)."""
        ring = projections._convex_hull(np.array([[0.0, 0.0], [1.0, 1.0]]))
        assert len(ring) == 3
        assert ring.shape[1] == 2

    def test_empty_returns_empty(self):
        """Zero points return an empty (0, 2) array without raising."""
        ring = projections._convex_hull(np.empty((0, 2)))
        assert ring.shape == (0, 2)


class TestProjectionFrame:
    """Tests for projection_frame."""

    def test_orthographic_is_circular(self):
        """The orthographic boundary is ~circular: x/y spans are about equal and centred near 0."""
        ring, xlim, ylim = projections.projection_frame(
            projections.orthographic(0, 0), n=180
        )
        assert ring.ndim == 2
        assert ring.shape[1] == 2
        xspan, yspan = xlim[1] - xlim[0], ylim[1] - ylim[0]
        assert abs(xspan - yspan) / max(xspan, yspan) < 0.05  # near-equal => disc
        assert abs(xlim[0] + xlim[1]) < 0.02 * xspan  # centred on 0

    def test_mercator_is_rectangular(self):
        """A cylindrical CRS boundary is a rectangle (corners near the limit box)."""
        ring, xlim, ylim = projections.projection_frame(3857, n=180)
        assert xlim[0] < 0 < xlim[1]
        assert ylim[0] < 0 < ylim[1]

    def test_ring_is_closed(self):
        """The boundary ring is closed (first vertex repeated at the end)."""
        ring, _, _ = projections.projection_frame(
            projections.orthographic(-9, 39), n=120
        )
        np.testing.assert_allclose(ring[0], ring[-1])

    def test_empty_domain_raises_clearly(self, mocker):
        """A CRS that projects every sample to non-finite coords raises a clear error, not min() on empty."""
        mocker.patch(
            "digitalearth.static.view.projections.reproject_coordinates",
            return_value=([float("inf")] * 4, [float("nan")] * 4),
        )
        with pytest.raises(ValueError, match="no finite projected domain"):
            projections.projection_frame(3857, n=4)


class TestGraticule:
    """Tests for graticule."""

    def test_returns_polylines(self):
        """graticule returns a non-empty list of (M, 2) polylines."""
        lines = projections.graticule(3857, lon_step=60, lat_step=30)
        assert lines
        assert all(line.shape[1] == 2 and len(line) > 1 for line in lines)

    def test_orthographic_confined_to_disc(self):
        """Orthographic graticule points stay within the projection boundary bbox."""
        crs = projections.orthographic(0, 0)
        _, xlim, ylim = projections.projection_frame(crs, n=180)
        lines = projections.graticule(crs, lon_step=30, lat_step=30)
        pts = np.vstack(lines)
        # the boundary is a hull of coarse samples; allow a small fraction of the radius as slack
        pad = 0.01 * (xlim[1] - xlim[0])
        assert pts[:, 0].min() >= xlim[0] - pad and pts[:, 0].max() <= xlim[1] + pad
        assert pts[:, 1].min() >= ylim[0] - pad and pts[:, 1].max() <= ylim[1] + pad

    def test_no_finite_gaps_within_a_polyline(self):
        """Each returned polyline is fully finite (splitting removed off-domain gaps)."""
        lines = projections.graticule(projections.orthographic(0, 0))
        assert all(np.isfinite(line).all() for line in lines)


class TestDensifyLonlat:
    """Tests for densify_lonlat (#43 T2 — globe polygon fill)."""

    def test_inserts_intermediate_vertices(self):
        """A long edge is split so no sub-segment exceeds step_deg, preserving the endpoints."""
        out = projections.densify_lonlat(
            np.array([[0.0, 0.0], [3.0, 0.0]]), step_deg=1.0
        )
        assert out[:, 0].tolist() == [0.0, 1.0, 2.0, 3.0], (
            f"unexpected densified xs: {out[:, 0]}"
        )

    def test_preserves_original_vertices(self):
        """Each original vertex survives densification (the polyline shape is unchanged)."""
        ring = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 2.0]])
        out = projections.densify_lonlat(ring, step_deg=0.5)
        for v in ring:
            assert np.any(np.all(np.isclose(out, v), axis=1)), (
                f"vertex {v} lost in densification"
            )

    @pytest.mark.parametrize("pts", [np.empty((0, 2)), np.array([[1.0, 2.0]])])
    def test_short_input_returned_unchanged(self, pts):
        """Fewer than two vertices cannot be densified and are returned as-is.

        Args:
            pts: A 0- or 1-vertex array.
        """
        out = projections.densify_lonlat(pts, step_deg=1.0)
        assert out.shape == pts.shape, (
            f"short input changed shape: {out.shape} != {pts.shape}"
        )


class TestBoundaryArcHelpers:
    """Tests for _nearest_boundary_index and _boundary_arc (shorter-arc closure)."""

    def _octagon(self):
        """Eight points on a unit circle (open ring) for arc-direction tests."""
        ang = np.linspace(0, 2 * np.pi, 8, endpoint=False)
        return np.column_stack([np.cos(ang), np.sin(ang)])

    def test_nearest_index_picks_closest_vertex(self):
        """_nearest_boundary_index returns the index of the geometrically closest boundary vertex."""
        ring = self._octagon()
        idx = projections._nearest_boundary_index(ring, np.array([1.0, 0.05]))
        assert idx == 0, f"expected vertex 0 nearest, got {idx}"

    def test_arc_takes_forward_when_shorter(self):
        """When the forward hop count is <= backward, the forward arc i..j is returned."""
        ring = self._octagon()
        arc = projections._boundary_arc(ring, 0, 2)
        assert len(arc) == 3, f"forward arc 0->2 should have 3 vertices, got {len(arc)}"
        np.testing.assert_allclose(arc[0], ring[0])
        np.testing.assert_allclose(arc[-1], ring[2])

    def test_arc_takes_backward_when_shorter(self):
        """When the backward hop count is shorter, the wrap-around arc is returned instead."""
        ring = self._octagon()
        arc = projections._boundary_arc(
            ring, 0, 6
        )  # fwd=6, bwd=2 -> backward [0, 7, 6]
        assert len(arc) == 3, (
            f"backward arc 0->6 should have 3 vertices, got {len(arc)}"
        )
        np.testing.assert_allclose(arc[-1], ring[6])


class TestCloseVisibleRuns:
    """Tests for close_visible_runs (re-close limb-crossing fill rings)."""

    def test_fully_finite_ring_closed_unchanged(self):
        """A ring entirely on the near side is returned as a single closed ring (no boundary arc added)."""
        boundary, _, _ = projections.projection_frame(3857, n=120)
        x = np.array([0.0, 1.0, 1.0, 0.0])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        rings = projections.close_visible_runs(x, y, boundary)
        assert len(rings) == 1, f"expected one ring, got {len(rings)}"
        np.testing.assert_allclose(rings[0][0], rings[0][-1])
        assert len(rings[0]) == 5, (
            f"closed quad should have 5 vertices, got {len(rings[0])}"
        )

    def test_all_far_side_returns_empty(self):
        """A ring with no finite vertices (all far-side) yields no fill rings."""
        boundary, _, _ = projections.projection_frame(
            projections.orthographic(0, 0), n=120
        )
        x = np.full(6, np.inf)
        y = np.full(6, np.inf)
        assert projections.close_visible_runs(x, y, boundary) == []

    @pytest.mark.parametrize("closed", [False, True], ids=["open-ring", "closed-ring"])
    def test_a_ring_starting_on_the_near_side_is_one_piece(self, closed):
        """A ring whose data begins on the visible side re-closes as one fill ring, not two.

        Args:
            closed: Whether the ring repeats its first vertex at the end, as GeoJSON rings do.

        Test scenario:
            The rectangle over 60..120 east starts at lon 60, which an orthographic view centred on
            (0, 0) can see. Split as a straight line, its visible stretch was cut at the seam into two
            runs, each closed along the boundary on its own — two pieces and a spur, where there is one.
        """
        crs = projections.orthographic(0, 0)
        boundary, _, _ = projections.projection_frame(crs, n=360)
        lons = np.linspace(60, 120, 40)
        ring = np.vstack(
            [
                np.column_stack([lons, np.full_like(lons, -30.0)]),
                np.column_stack([lons[::-1], np.full_like(lons, 30.0)]),
            ]
        )
        if closed:
            ring = np.vstack([ring, ring[:1]])
        x, y = projections.reproject_coordinates(
            ring[:, 0].tolist(), ring[:, 1].tolist(), from_crs=4326, to_crs=crs
        )
        rings = projections.close_visible_runs(
            np.asarray(x, float), np.asarray(y, float), boundary
        )
        assert len(rings) == 1, f"the visible part is one piece, got {len(rings)}"

    def test_a_lone_visible_vertex_encloses_nothing(self):
        """A single finite vertex between far-side ones yields no fill ring.

        Test scenario:
            One point is not an area, so it is dropped — as the straight-line split always dropped it.
        """
        boundary, _, _ = projections.projection_frame(
            projections.orthographic(0, 0), n=120
        )
        x = np.array([np.inf, 1.0e6, np.inf, np.inf])
        y = np.array([np.inf, 1.0e6, np.inf, np.inf])
        assert projections.close_visible_runs(x, y, boundary) == [], (
            "a lone visible vertex should not become a ring"
        )

    def test_limb_crossing_is_finite_closed_in_disc(self):
        """A limb-crossing ring re-closes into finite rings that stay within the projection disc."""
        crs = projections.orthographic(0, 0)
        boundary, xlim, ylim = projections.projection_frame(crs, n=360)
        lons = np.linspace(60, 120, 40)
        ring = np.vstack(
            [
                np.column_stack([lons, np.full_like(lons, -30.0)]),
                np.column_stack([lons[::-1], np.full_like(lons, 30.0)]),
            ]
        )
        x, y = projections.reproject_coordinates(
            ring[:, 0].tolist(), ring[:, 1].tolist(), from_crs=4326, to_crs=crs
        )
        rings = projections.close_visible_runs(
            np.asarray(x, float), np.asarray(y, float), boundary
        )
        allv = np.vstack(rings)
        assert rings, "expected at least one closed visible ring"
        assert np.isfinite(allv).all(), "closure emitted inf/nan"
        assert all(np.allclose(r[0], r[-1]) for r in rings), "rings not closed"
        radius = max(xlim[1], ylim[1])
        assert (np.hypot(allv[:, 0], allv[:, 1]) <= radius * 1.001).all(), (
            "ring left the disc"
        )
