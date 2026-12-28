"""Tests for DC.5/DC.6 — Map(globe=) projection frame, graticule, set_global."""

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference

from digitalearth.static import Map
from digitalearth.static.view import projections


def test_globe_frame_applied_on_render(dataset):
    """A globe Map draws a boundary patch and equal aspect after render()."""
    m = Map(crs=projections.orthographic(lon=-9, lat=39), globe=True)
    m.field(dataset)
    assert not m.ax.patches  # frame not applied until render
    m.render()
    assert m.ax.patches  # boundary patch added
    assert m.ax.get_aspect() == 1.0
    assert m._framed is True


def test_globe_frame_idempotent(dataset):
    """render() applies the frame once (no duplicate boundary patches)."""
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    m.field(dataset)
    m.render()
    n = len(m.ax.patches)
    m.render()
    assert len(m.ax.patches) == n


def test_non_globe_map_unframed(dataset):
    """A plain (globe=False) Map adds no boundary patch."""
    m = Map(crs=dataset.epsg)
    m.field(dataset)
    m.render()
    assert not m.ax.patches


def test_graticule_drawn_in_frame(dataset):
    """graticule() lines are drawn when the globe frame is applied."""
    m = Map(crs=projections.orthographic(-9, 39), globe=True)
    m.field(dataset)
    m.graticule(lon_step=30, lat_step=30)
    before = len(m.ax.lines)
    m.render()
    assert len(m.ax.lines) > before


def test_set_global_sets_full_domain():
    """set_global sets the axes extent to the projection's full domain.

    Both pairs are asserted whole. Reading one end of each passes under a transposed argument order — the x
    pair becomes ``(-a, -b)`` so ``[0]`` is still ``-a``, and the y pair trips the ``north < south`` flip so
    ``[1]`` is still ``b`` — which is how the re-order that `set_global` exists to satisfy went unguarded on
    its only production caller (review H4).
    """
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    m.set_global()
    _, xlim, ylim = projections.projection_frame(m.crs)
    assert m.ax.get_xlim() == pytest.approx(xlim, rel=1e-6), (
        f"x limits {m.ax.get_xlim()} are not the projection's {xlim}"
    )
    assert m.ax.get_ylim() == pytest.approx(ylim, rel=1e-6), (
        f"y limits {m.ax.get_ylim()} are not the projection's {ylim}"
    )


def test_polar_stereographic_reprojects(dataset):
    """An EPSG-coded projection (polar south, 3031) reprojects and frames without proj4."""
    m = Map(crs=projections.polar_south(), globe=True)
    m.field(dataset)
    m.render()
    assert len(m.layers) == 1
    assert m.ax.patches


def test_globe_coastlines(dataset):
    """Globe coastlines project per-line and split at the limb (real 110m data, seeded cache)."""
    m = Map(crs=projections.orthographic(10, 25), globe=True)
    m.field(dataset)
    m.coastlines(resolution="110m", name="coast")
    segs = m.artist("coast")
    assert segs, "the coastline layer must hand back the polylines it drew"
    assert m.ax.lines
    pts = np.vstack([line.get_xydata() for line in m.ax.lines])
    assert np.isfinite(pts).all()  # no inf/nan reached the axes


def test_ocean_fills_disc_on_globe():
    """ocean() fills the whole projection disc on a globe with a single finite ring (no network)."""
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    m.ocean(name="sea")
    pc = m.artist("sea")
    assert len(pc.get_paths()) == 1, f"the disc is one ring, got {len(pc.get_paths())}"
    verts = np.vstack([p.vertices for p in pc.get_paths()])
    assert np.isfinite(verts).all()


@pytest.fixture
def global_field():
    """A 2-degree global lon/lat raster (covers the whole sphere, so a globe has a far side).

    Returns:
        Dataset: a global EPSG:4326 field.
    """
    ny, nx = 90, 180
    lat = np.linspace(90, -90, ny)[:, None]
    z = (np.cos(np.deg2rad(lat)) * 30) * np.ones((ny, nx), "float32")
    return Dataset.from_array(
        arr=z.astype("float32"),
        geo_ref=GeoReference(geo=(-180.0, 2.0, 0.0, 90.0, 0.0, -2.0), epsg=4326),
    )


def test_finite_polygons_drops_nonfinite():
    """_finite_polygons drops rings with any inf/nan vertex and the matching values."""
    good = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]])
    bad = np.array([[0.0, 0.0], [np.inf, 0.0], [1.0, 1.0]])
    polys, vals, holes = Map._finite_polygons(
        [good, bad, good], np.array([10.0, 20.0, 30.0])
    )
    assert len(polys) == 2
    assert vals.tolist() == [10.0, 30.0]
    assert holes is None
    polys_only, none_vals, _ = Map._finite_polygons([good, bad])
    assert len(polys_only) == 1
    assert none_vals is None


def test_globe_choropleth_drops_far_side():
    """choropleth on a globe drops polygons whose vector reprojection lands off the disc (no inf vertices)."""
    from pyramids.feature import FeatureCollection

    fc = FeatureCollection.read_file("tests/data/points.geojson")
    fc = fc.to_crs(4326)
    fc["geometry"] = fc.geometry.buffer(2.0)  # ~2-degree polygons in lon/lat
    fc["val"] = range(len(fc))
    m = Map(crs=projections.orthographic(lon=-9, lat=39), globe=True)
    m.choropleth(fc, column="val")
    pc = m.artist()
    verts = (
        np.vstack([p.vertices for p in pc.get_paths()])
        if pc.get_paths()
        else np.zeros((1, 2))
    )
    assert np.isfinite(verts).all()  # no inf reached the PolyCollection


def test_globe_grid_cells_finite(global_field):
    """grid_cells on a globe renders finite cells (raster reprojection yields a finite projected grid)."""
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    m.grid_cells(global_field)
    pc = m.artist()
    verts = np.vstack([p.vertices for p in pc.get_paths()])
    assert len(pc.get_paths()) > 0 and np.isfinite(verts).all()


def test_globe_tricontourf_finite(global_field):
    """tricontourf on a globe triangulates only finite points."""
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    m.tricontourf(global_field)
    assert len(m.layers) == 1


def test_globe_save(dataset, tmp_path):
    """A globe map saves a non-empty PNG (frame applied on save)."""
    m = Map(crs=projections.orthographic(-9, 39), globe=True)
    m.field(dataset)
    m.coastlines() if False else None  # coastlines need network; covered elsewhere
    m.graticule()
    out = tmp_path / "globe.png"
    m.save(str(out))
    assert out.exists() and out.stat().st_size > 0


def test_globe_show_applies_frame(dataset):
    """show() applies the projection frame for a globe map (Agg backend -> no window)."""
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    m.field(dataset)
    assert not m.ax.patches
    m.show()  # MPLBACKEND=Agg makes this a no-op draw, but the frame must still be applied
    assert m.ax.patches
    assert m._framed is True


def test_frame_is_memoised(dataset):
    """_frame caches projection_frame per CRS: a second call returns the same cached tuple."""
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    first = m._frame()
    assert m._frame_cache is not None
    assert m._frame_cache[0] == m.crs
    second = m._frame()  # cache hit branch — no recompute
    assert second is first


def test_grid_cells_without_nodata(global_field, mocker):
    """grid_cells skips the nodata mask when the dataset declares no nodata value.

    Uses a matching display CRS (no reprojection) and a ``no_data_value`` of ``None`` so the
    ``nodata is None`` branch (which leaves every cell value intact) is exercised.
    """
    m = Map(crs=4326)  # matches the field's CRS -> _reproject returns it unchanged
    reprojected = m._reproject(global_field)
    mocker.patch.object(
        type(reprojected),
        "no_data_value",
        new_callable=mocker.PropertyMock,
        return_value=[None],
    )
    mocker.patch.object(m, "_reproject", return_value=reprojected)
    m.grid_cells(global_field)
    pc = m.artist()
    assert len(pc.get_paths()) > 0


def test_project_line_features_skips_empty(mocker):
    """_project_line_features ignores empty coordinate arrays and projects the rest."""
    parts = [np.empty((0, 2)), np.array([(-9, 39), (-8, 40)], dtype=float)]
    m = Map(crs=projections.orthographic(-9, 39), globe=True)
    segs = m._project_line_features(parts)
    assert all(s.shape[1] == 2 and len(s) > 1 for s in segs)


def _add_features_drawing(*verts):
    """Build an ``add_features`` stand-in that draws ``verts`` as a LineCollection, preserving the view.

    Mirrors the real ``cleopatra.basemap.reference.add_features`` contract used by the flat ``_natural_earth`` path:
    it adds an artist to the axes and holds the current limits, so the decoration's own autoscale-when-empty
    logic is what gets exercised — all without touching the network.
    """
    from matplotlib.collections import LineCollection

    def fake(ax, layer="coastline", resolution="110m", *, crs=None, zorder=0, **style):
        xlim, ylim = ax.get_xlim(), ax.get_ylim()
        ax.add_collection(LineCollection([np.asarray(v, dtype=float) for v in verts]))
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        return ax

    return fake


def test_natural_earth_flat_without_data_autoscales_to_layer(mocker):
    """On a flat map with nothing drawn yet, a Natural Earth layer autoscales the view to itself."""
    mocker.patch(
        "digitalearth.static.builders.decoration.add_features",
        side_effect=_add_features_drawing([(-50, -20), (50, 20)]),
    )
    m = Map(crs=4326)  # flat, no field -> had_data is False
    m.coastlines()
    assert m.ax.collections  # the layer drew something
    assert (
        m.ax.get_xlim()[0] <= -50 and m.ax.get_xlim()[1] >= 50
    )  # fitted to the layer, not pinned


# --------------------------------------------------------------------- #43 globe land/ocean fills


@pytest.fixture
def land_fc():
    """Synthetic lon/lat exterior rings (a limb-crossing 'continent'), as ``natural_earth`` now returns.

    Returns:
        list[numpy.ndarray]: closed `(N, 2)` lon/lat rings spanning both hemispheres of an ortho globe —
            the coordinate-array shape ``cleopatra.basemap.reference.natural_earth`` yields for a polygon layer.
    """
    near = np.array(
        [(-20, -20), (20, -20), (20, 20), (-20, 20), (-20, -20)], float
    )  # near side
    straddle = np.array(
        [(60, -30), (120, -30), (120, 30), (60, 30), (60, -30)], float
    )  # crosses the limb
    return [near, straddle]


def test_project_polygon_features_finite_and_closed(land_fc):
    """_project_polygon_features returns finite, closed projected rings for a limb-crossing layer."""
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    rings = m._project_polygon_features(land_fc)
    assert rings, "expected at least one fill ring"
    verts = np.vstack(rings)
    assert np.isfinite(verts).all(), "fill rings must not contain inf/nan"
    assert all(np.allclose(r[0], r[-1]) for r in rings), "fill rings must be closed"


def test_project_polygon_features_skips_empty():
    """_project_polygon_features ignores empty rings and projects the rest."""
    parts = [
        np.empty((0, 2)),
        np.array([(-10, -10), (10, -10), (10, 10), (-10, 10), (-10, -10)], float),
    ]
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    rings = m._project_polygon_features(parts)
    assert len(rings) == 1 and np.isfinite(np.vstack(rings)).all()


def test_project_polygon_features_handles_multiple_parts():
    """Each ring part (e.g. an exploded MultiPolygon) contributes one fill ring."""
    parts = [
        np.array([(-20, -20), (-10, -20), (-10, -10), (-20, -10), (-20, -20)], float),
        np.array([(10, 10), (20, 10), (20, 20), (10, 20), (10, 10)], float),
    ]
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    rings = m._project_polygon_features(parts)
    assert len(rings) == 2 and np.isfinite(np.vstack(rings)).all()


def test_land_fill_finite_on_globe(land_fc, mocker):
    """land() on a globe draws a finite, closed PolyCollection (Natural Earth mocked, no network)."""
    mocker.patch(
        "digitalearth.static.builders.decoration.natural_earth", return_value=land_fc
    )
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    m.land(name="fill")
    pc = m.artist("fill")
    assert pc.get_paths(), "the land fill must have drawn at least one ring"
    verts = np.vstack([p.vertices for p in pc.get_paths()])
    assert np.isfinite(verts).all()


def test_land_fill_preserves_extent_and_zorder(land_fc, dataset, mocker):
    """land() keeps the axes limits and sits below the data raster (background z-order)."""
    mocker.patch(
        "digitalearth.static.builders.decoration.natural_earth", return_value=land_fc
    )
    m = Map(crs=projections.orthographic(-75, 42), globe=True)
    m.field(dataset)
    img = m.artist()
    xlim0, ylim0 = m.ax.get_xlim(), m.ax.get_ylim()
    m.land(name="fill")
    pc = m.artist("fill")
    assert m.ax.get_xlim() == xlim0, "land() blew out the x extent"
    assert m.ax.get_ylim() == ylim0, "land() blew out the y extent"
    assert pc.get_zorder() < img.get_zorder(), "land must draw beneath the data raster"


def test_ocean_below_land_zorder():
    """ocean() draws below land() (ocean is the deepest background layer)."""
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    m.ocean(name="sea")
    ocean = m.artist("sea")
    assert ocean.get_zorder() < -1.5, (
        f"ocean zorder should sit below land (-1.5), got {ocean.get_zorder()}"
    )


def test_ocean_flat_uses_add_features(mocker):
    """On a flat map, ocean() draws the Natural-Earth ocean layer via add_features (not the disc shortcut)."""
    spy = mocker.patch(
        "digitalearth.static.builders.decoration.add_features",
        side_effect=_add_features_drawing([(-10, -10), (10, -10), (10, 10), (-10, 10)]),
    )
    m = Map(crs=4326)  # flat
    m.ocean()
    spy.assert_called_once()
    assert spy.call_args.args[1] == "ocean"  # add_features(ax, "ocean", ...)
    assert m.ax.collections


def test_fill_globe_polygons_empty_returns_none():
    """_fill_globe_polygons short-circuits to None when there are no rings to draw."""
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    assert m._fill_globe_polygons([], facecolor="#ccc", zorder=-1.0) is None


def test_lakes_fill_on_globe_above_land(land_fc, mocker):
    """lakes() fills polygons on a globe and sits just above land (so lakes show on the land)."""
    mocker.patch(
        "digitalearth.static.builders.decoration.natural_earth", return_value=land_fc
    )
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    m.lakes(name="water")
    pc = m.artist("water")
    assert pc.get_paths(), "the lakes fill must have drawn at least one ring"
    assert np.isfinite(np.vstack([p.vertices for p in pc.get_paths()])).all()
    assert pc.get_zorder() > -1.5, "lakes should draw above land (-1.5)"


def test_rivers_drawn_as_lines_on_globe(mocker):
    """rivers() draws projected line segments (split at the limb) on a globe."""
    rv = [np.array([(-9, 39), (-8, 40), (-7, 41)], float)]
    mocker.patch(
        "digitalearth.static.builders.decoration.natural_earth", return_value=rv
    )
    m = Map(crs=projections.orthographic(-9, 39), globe=True)
    m.rivers(name="rv")
    artists = m.artist("rv")
    assert artists, "the rivers layer must hand back the polylines it drew"
    assert m.ax.lines


def test_land_fill_finite_on_cylindrical_frame(land_fc, mocker):
    """land() fills finite rings on a cylindrical (rectangular-boundary) framed map, not just a disc."""
    mocker.patch(
        "digitalearth.static.builders.decoration.natural_earth", return_value=land_fc
    )
    m = Map(crs=3857, globe=True)  # Web-Mercator boundary is a rectangle, not a circle
    m.land(name="fill")
    pc = m.artist("fill")
    assert pc.get_paths(), "the land fill must have drawn at least one ring"
    assert np.isfinite(np.vstack([p.vertices for p in pc.get_paths()])).all()


def test_land_flat_uses_add_features(mocker):
    """On a flat map, land() draws the Natural-Earth polygons via add_features (not the globe path)."""
    spy = mocker.patch(
        "digitalearth.static.builders.decoration.add_features",
        side_effect=_add_features_drawing([(-10, -10), (10, -10), (10, 10), (-10, 10)]),
    )
    m = Map(crs=4326)  # flat -> _natural_earth flat branch even with polygon=True
    m.land()
    spy.assert_called_once()
    assert spy.call_args.args[1] == "land"
    assert m.ax.collections


def test_project_polygon_features_single_exterior_ring(mocker):
    """_project_polygon_features emits one finite ring per exterior ring (holes are dropped at the source)."""
    # natural_earth returns exterior rings only, so a holed polygon arrives here as its exterior alone.
    exterior = np.array([(-20, -20), (20, -20), (20, 20), (-20, 20), (-20, -20)], float)
    m = Map(crs=projections.orthographic(0, 0), globe=True)
    rings = m._project_polygon_features([exterior])
    assert len(rings) == 1, (
        f"a single exterior ring should yield one ring, got {len(rings)}"
    )
    assert np.isfinite(np.vstack(rings)).all(), "exterior ring must be finite"


def test_globe_basemap_with_fills_saves_png(land_fc, dataset, tmp_path, mocker):
    """A globe base map (ocean + land + coastlines + data) frames and saves a non-empty PNG."""
    mocker.patch(
        "digitalearth.static.builders.decoration.natural_earth", return_value=land_fc
    )
    m = Map(crs=projections.orthographic(-30, 20), globe=True)
    m.ocean()
    m.field(dataset)
    m.land()
    out = tmp_path / "globe_fills.png"
    m.save(str(out))
    assert out.exists() and out.stat().st_size > 0
    assert m._framed is True


class TestOffLimbDraw:
    """A draw whose data is wholly behind the visible limb renders empty instead of raising (issue #151)."""

    @pytest.fixture
    def regional(self):
        """A small AOI over the Netherlands (~1.6 x 1.2 degrees).

        Returns:
            Dataset: a regional raster that any far-side orthographic view hides completely.
        """
        _, xx = np.mgrid[0:60, 0:80]
        values = (25 + 8 * np.sin(xx / 14.0)).astype("float32")
        return Dataset.from_array(
            values,
            geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
            no_data_value=-9999.0,
        )

    def test_a_static_off_limb_field_draws_nothing(self, regional):
        """field on a hiding projection draws nothing rather than raising — no animation involved.

        Test scenario:
            The reprojection to the display CRS raises out of GDAL when every sample point falls behind
            the limb. That is a rendering question, not an error: there is simply nothing to draw, so the
            layer is skipped and the frame stays empty.
        """
        m = Map(
            crs=projections.orthographic(lon=-175, lat=15), globe=True, figsize=(4, 4)
        )
        m.field(regional)
        assert m.layer_ids == [], "an off-limb field should draw nothing, not raise"
        assert not m.ax.images, "no raster should have been drawn"

    def test_an_on_limb_field_still_draws(self, regional):
        """The guard must not swallow a view that can see the data."""
        m = Map(crs=projections.orthographic(lon=4, lat=53), globe=True, figsize=(4, 4))
        m.field(regional)
        assert m.artist() is not None, "a visible field must still render"
        assert m.ax.images, "the raster should have been drawn"

    def test_rotate_spins_a_regional_aoi(self, regional, tmp_path):
        """A full sweep passes the far side, which used to surface as 'needs at least one frame'.

        Test scenario:
            rotate's 360-degree sweep guarantees a centre longitude that hides a regional AOI. The frame
            that could not draw aborted the render, and because the default lon0=-180 makes it the *first*
            frame, the writer reported having captured nothing rather than the real cause.
        """
        from matplotlib.animation import PillowWriter

        m = Map(crs=4326, globe=True, figsize=(4, 4))
        anim = m.rotate(regional, n_frames=4, fps=4)
        out = tmp_path / "spin.gif"
        anim.save(str(out), writer=PillowWriter(fps=4))
        assert out.stat().st_size > 0, (
            "a regional AOI should spin, with the hidden frames left empty"
        )

    def test_a_partial_count_is_still_off_limb(self, regional, monkeypatch):
        """GDAL's threshold is `failed > total - 10`, not all of them — the guard must match it.

        Test scenario:
            Keying the guard on N == M left a nine-count window (436/441 … 440/441) in which the raw
            RuntimeError escaped and the reported crash was still reachable. By the time GDAL emits this
            message it has already refused to compute output bounds, so there is no raster either way and
            every count means the same thing: nothing to draw.
        """

        def _partial(*_args, **_kwargs):
            raise RuntimeError(
                "Too many points (438 out of 441) failed to transform, unable to compute output bounds."
            )

        monkeypatch.setattr(type(regional.spatial), "to_crs", _partial)
        m = Map(
            crs=projections.orthographic(lon=-175, lat=15), globe=True, figsize=(4, 4)
        )
        m.field(regional)
        assert m.layer_ids == [], "a partial count must be treated as off-limb too"

    def test_an_unrelated_projection_failure_still_propagates(
        self, regional, monkeypatch
    ):
        """A real projection failure must not be mistaken for an empty view.

        Test scenario:
            The guard keys on GDAL's specific "too few points survived" message. Anything else — a bad
            datum, an unparseable CRS — is a genuine error the caller needs to see, not a blank map.
        """
        from digitalearth.static.builders.base import OffLimbError

        def _broken(*_args, **_kwargs):
            raise RuntimeError("PROJ: proj_create: unrecognized format / unknown name")

        monkeypatch.setattr(type(regional.spatial), "to_crs", _broken)
        m = Map(
            crs=projections.orthographic(lon=-175, lat=15), globe=True, figsize=(4, 4)
        )
        with pytest.raises(RuntimeError) as caught:
            m.field(regional)
        assert not isinstance(caught.value, OffLimbError), (
            "an unrelated failure must stay a plain RuntimeError, not become OffLimbError"
        )
        assert "proj_create" in str(caught.value), (
            f"the original message should survive, got {caught.value}"
        )

    def test_the_off_limb_error_names_the_cause(self, regional):
        """The typed error explains itself, rather than surfacing GDAL's wording."""
        from digitalearth.static.builders.base import OffLimbError

        m = Map(
            crs=projections.orthographic(lon=-175, lat=15), globe=True, figsize=(4, 4)
        )
        with pytest.raises(OffLimbError, match="too few sample points"):
            m._reproject(regional)


class TestOffLimbEveryLayerKind:
    """Every layer that reprojects must answer an off-limb view the same way (issue #151)."""

    @pytest.fixture
    def hidden(self):
        """A Map whose orthographic view hides the regional AOI entirely.

        Returns:
            Map: a globe centred on the far side of the data.
        """
        return Map(
            crs=projections.orthographic(lon=-175, lat=15), globe=True, figsize=(4, 4)
        )

    @pytest.fixture
    def regional(self):
        """A single-band regional raster (~1.6 x 1.2 degrees over the Netherlands).

        Returns:
            Dataset: the raster every far-side view hides.
        """
        _, xx = np.mgrid[0:40, 0:50]
        values = (25 + 8 * np.sin(xx / 14.0)).astype("float32")
        return Dataset.from_array(
            values,
            geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
            no_data_value=-9999.0,
        )

    @pytest.fixture
    def regional_rgb(self, regional):
        """The same AOI as a 3-band raster, for the composite renders.

        Returns:
            Dataset: a 3-band regional raster.
        """
        band = np.nan_to_num(regional.io.read_array(band=0)).astype("float32")
        return Dataset.from_array(
            np.stack([band, band * 0.5, band * 0.25]),
            geo_ref=GeoReference(geo=(4.0, 0.02, 0.0, 53.0, 0.0, -0.02), epsg=4326),
            no_data_value=-9999.0,
        )

    @pytest.mark.parametrize(
        "method", ["field", "contours", "pcolormesh", "grid_points", "grid_cells"]
    )
    def test_single_raster_layers_draw_nothing(self, hidden, regional, method):
        """Every layer taking one raster draws nothing rather than raising."""
        getattr(hidden, method)(regional)
        assert hidden.layer_ids == [], (
            f"{method} should draw nothing when the data is behind the limb"
        )

    @pytest.mark.parametrize("method", ["rgb_composite", "hsv_composite"])
    def test_composites_draw_nothing(self, hidden, regional_rgb, method):
        """The composites reproject before stretching, so they need the same guard."""
        getattr(hidden, method)(regional_rgb)
        assert hidden.layer_ids == [], (
            f"{method} should draw nothing when the data is behind the limb"
        )

    @pytest.mark.parametrize("method", ["quiver", "barbs", "streamplot"])
    def test_vector_field_layers_draw_nothing(self, hidden, regional, method):
        """The u/v vector fields prepare two rasters; either being hidden means nothing to draw."""
        getattr(hidden, method)(regional, regional)
        assert hidden.layer_ids == [], (
            f"{method} should draw nothing when the data is behind the limb"
        )

    @pytest.mark.parametrize("method", ["tricontourf", "tricontour", "tripcolor"])
    def test_unstructured_layers_draw_nothing(self, hidden, regional, method):
        """The triangulated renders read scattered cells out of a reprojected raster."""
        getattr(hidden, method)(regional)
        assert hidden.layer_ids == [], (
            f"{method} should draw nothing when the data is behind the limb"
        )

    def test_stock_img_handles_an_off_limb_backdrop(self, hidden, regional):
        """stock_img answers None for a backdrop the display CRS could not place.

        Test scenario:
            It used to set a z-order on whatever field handed back, so once a hidden layer answered None
            that became "AttributeError: 'NoneType' object has no attribute 'set_zorder'" — the guard
            turning one crash into another. field hands back the map since ST-20, so stock_img reads the
            artist of the layer id that appeared instead, and answers None when no id did.
        """
        assert hidden.stock_img(regional) is None, (
            "an off-limb backdrop should be absent, not an AttributeError"
        )

    def test_spaghetti_keeps_one_entry_per_drawn_member(
        self, hidden, regional, tmp_path
    ):
        """spaghetti draws only the members it can see, so a hidden one leaves no artist behind.

        Test scenario:
            It drew one entry per member regardless, so an off-limb collection produced [None, None] in
            the list it returned then — breaking the one-artist-per-registered-layer pairing its callers
            rely on. spaghetti hands back the map since ST-20, so that pairing is read here as the
            artists on the axes against the layers the scene registered.
        """
        from pyramids.dataset.collection import DatasetCollection

        paths = []
        for index in range(2):
            path = tmp_path / f"member{index}.tif"
            regional.io.to_file(str(path))
            paths.append(str(path))
        collection = DatasetCollection.from_files(paths)
        hidden.spaghetti(collection)
        drawn_on_axes = list(hidden.ax.collections)
        assert drawn_on_axes == [], (
            f"nothing is on the view, so the axes should be empty: {drawn_on_axes}"
        )
        assert len(drawn_on_axes) == len(hidden.layers), (
            f"artists on the axes ({len(drawn_on_axes)}) must match registered layers "
            f"({len(hidden.layers)})"
        )

    @pytest.mark.parametrize("method", ["tricontourf", "tricontour", "tripcolor"])
    def test_off_limb_features_do_not_break_triangulation(self, hidden, method):
        """A FeatureCollection off the view leaves too few points to triangulate, not a crash.

        Test scenario:
            A vector reprojection does not raise the way a raster warp does — it sends the points to
            infinity, and the finite filter then removes them. Triangulation needs three, so an off-limb
            FeatureCollection died with "x and y arrays must have a length of at least 3" instead of
            drawing nothing like every other hidden layer.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import Point

        gdf = gpd.GeoDataFrame(
            {"v": [1.0, 2.0, 3.0]},
            geometry=[Point(4.0, 53.0), Point(4.5, 53.2), Point(4.2, 53.4)],
            crs=4326,
        )
        getattr(hidden, method)(FeatureCollection(gdf))
        assert hidden.layer_ids == [], (
            f"{method} should draw nothing when its features are off the view"
        )

    def test_a_skipped_layer_says_so_in_the_log(self, hidden, regional, caplog):
        """A blank map should be diagnosable: the skip leaves a record naming the layer and the CRS.

        Test scenario:
            Sixteen draw paths swallow the off-limb case, so a mis-specified projection renders an empty
            figure that looks like a data problem. Debug rather than warning because a rotation sweep
            passes the far side every run and would otherwise spam.
        """
        import logging

        with caplog.at_level(logging.DEBUG, logger="digitalearth.static.builders.base"):
            hidden.field(regional)
        assert any("nothing drawn" in record.message for record in caplog.records), (
            f"the skip should be logged, got {[r.message for r in caplog.records]}"
        )
        assert any("field" in record.getMessage() for record in caplog.records), (
            "the log line should name the public method, not the private helper behind it"
        )

    @pytest.mark.parametrize(
        "method", ["field", "contours", "pcolormesh", "grid_points", "grid_cells"]
    )
    def test_the_same_layers_still_draw_when_visible(self, regional, method):
        """The positive control: every layer asserted to draw nothing above must draw when it can see.

        Test scenario:
            The builders hand back the map whether or not they drew, so without this a regression that
            made them draw nothing unconditionally would satisfy the whole off-limb suite while silently
            drawing nothing anywhere.
        """
        visible = Map(
            crs=projections.orthographic(lon=4, lat=53), globe=True, figsize=(4, 4)
        )
        getattr(visible, method)(regional)
        assert visible.layer_ids, (
            f"{method} must register a layer when the data is on the view"
        )
        assert visible.artist(visible.layer_ids[-1]) is not None, (
            f"{method} must hand its registered layer a drawn artist"
        )

    def test_a_broken_raster_on_an_unclipped_crs_warns(self, caplog):
        """Off-limb is normal on a globe and suspicious anywhere else, so the severity differs.

        Test scenario:
            The guard swallows any warp that places none of the data, and it cannot tell a hidden
            hemisphere from a mislabelled raster — GDAL reports that too few points survived, not why. On
            an unclipped projection there is no limb to hide behind, so this is nearly always broken
            georeferencing, and a debug line nobody sees would leave a blank figure as the only symptom.
        """
        import logging

        mislabelled = Dataset.from_array(
            np.ones((20, 20), "float32"),
            geo_ref=GeoReference(
                geo=(500000.0, 30.0, 0.0, 4649776.0, 0.0, -30.0), epsg=4326
            ),
            no_data_value=-9999.0,
        )
        with caplog.at_level(logging.DEBUG, logger="digitalearth.static.builders.base"):
            assert Map(crs=3857, figsize=(4, 4)).field(mislabelled).layer_ids == []
        warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert warnings, (
            f"an unclipped projection that places no data should warn, got {caplog.records}"
        )
        assert "geo-transform" in warnings[0].getMessage(), (
            f"the warning should name the likely cause, got {warnings[0].getMessage()}"
        )

    def test_a_hidden_globe_layer_does_not_warn(self, hidden, regional, caplog):
        """A rotation passes the far side every run, so those skips must stay at debug."""
        import logging

        with caplog.at_level(logging.DEBUG, logger="digitalearth.static.builders.base"):
            hidden.field(regional)
        assert not [r for r in caplog.records if r.levelno >= logging.WARNING], (
            "a hidden hemisphere is expected on a globe and must not warn"
        )

    @pytest.mark.parametrize("method", ["tricontourf", "tricontour", "tripcolor"])
    def test_too_few_points_is_a_caller_error_not_an_empty_view(self, method):
        """Two points can never be triangulated, and saying "outside the view" would be a lie.

        Test scenario:
            The off-limb arm fires when the reprojection loses the points. If there were never three to
            begin with, no projection can fix that — reporting it as a hidden layer would both swallow a
            caller error and log a misleading reason for a map that is looking straight at the data.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import Point

        two = FeatureCollection(
            gpd.GeoDataFrame(
                {"v": [1.0, 2.0]}, geometry=[Point(0, 0), Point(1, 1)], crs=4326
            )
        )
        render = getattr(Map(crs=4326, figsize=(4, 4)), method)
        with pytest.raises(ValueError, match="at least three points"):
            render(two)

    @pytest.mark.parametrize("method", ["rgb_composite", "hsv_composite"])
    def test_composites_still_draw_when_visible(self, regional_rgb, method):
        """Positive control for the composites asserted to draw nothing above."""
        visible = Map(
            crs=projections.orthographic(lon=4, lat=53), globe=True, figsize=(4, 4)
        )
        getattr(visible, method)(regional_rgb)
        assert visible.layer_ids, (
            f"{method} must register a layer when the data is on the view"
        )
        assert visible.artist(visible.layer_ids[-1]) is not None, (
            f"{method} must hand its registered layer a drawn artist"
        )

    @pytest.mark.parametrize("method", ["quiver", "barbs", "streamplot"])
    def test_vector_fields_still_draw_when_visible(self, regional, method):
        """Positive control for the u/v vector fields."""
        visible = Map(
            crs=projections.orthographic(lon=4, lat=53), globe=True, figsize=(4, 4)
        )
        getattr(visible, method)(regional, regional)
        assert visible.layer_ids, (
            f"{method} must register a layer when the data is on the view"
        )
        assert visible.artist(visible.layer_ids[-1]) is not None, (
            f"{method} must hand its registered layer a drawn artist"
        )

    @pytest.mark.parametrize("method", ["tricontourf", "tricontour", "tripcolor"])
    def test_triangulated_renders_still_draw_when_visible(self, regional, method):
        """Positive control for the triangulated renders."""
        visible = Map(
            crs=projections.orthographic(lon=4, lat=53), globe=True, figsize=(4, 4)
        )
        getattr(visible, method)(regional)
        assert visible.layer_ids, (
            f"{method} must register a layer when the data is on the view"
        )
        assert visible.artist(visible.layer_ids[-1]) is not None, (
            f"{method} must hand its registered layer a drawn artist"
        )

    def test_stock_img_and_spaghetti_still_draw_when_visible(self, regional, tmp_path):
        """Positive control for the two remaining layers asserted to draw nothing above."""
        from pyramids.dataset.collection import DatasetCollection

        visible = Map(
            crs=projections.orthographic(lon=4, lat=53), globe=True, figsize=(4, 4)
        )
        assert visible.stock_img(regional) is not None, "a visible backdrop must draw"

        paths = []
        for index in range(2):
            path = tmp_path / f"visible{index}.tif"
            regional.io.to_file(str(path))
            paths.append(str(path))
        visible.spaghetti(DatasetCollection.from_files(paths))
        members = [
            layer_id
            for layer_id in visible.layer_ids
            if layer_id.startswith("contours")
        ]
        assert len(members) == 2, f"both visible members should register, got {members}"
        drawn_on_axes = list(visible.ax.collections)
        assert len(drawn_on_axes) == len(members), (
            f"artists on the axes ({len(drawn_on_axes)}) must match the registered "
            f"members ({len(members)})"
        )
        missing = [layer_id for layer_id in members if visible.artist(layer_id) is None]
        assert missing == [], (
            f"every registered member must have a drawn artist, these have none: {missing}"
        )

    def test_the_figure_is_still_usable_afterwards(self, hidden, regional):
        """An off-limb draw leaves a clean, still-drawable Map rather than a half-built one."""
        hidden.field(regional)
        assert hidden.layer_ids == []
        assert not hidden.ax.images, "nothing should have been drawn"
        assert hidden.layers == [], "no layer should have been registered"


def _far_side() -> Map:
    """A globe Map whose orthographic view hides the Netherlands fixtures entirely.

    Returns:
        Map: a globe centred on the far side of the data.
    """
    return Map(
        crs=projections.orthographic(lon=-175, lat=15), globe=True, figsize=(4, 4)
    )


def _draw(m: Map, method: str, points, polygons, lines):
    """Call one vector builder on ``m`` with the fixture its geometry type requires.

    Args:
        m: The Map to draw on.
        method: The public builder's name.
        points: A point ``FeatureCollection`` carrying a numeric ``v``.
        polygons: A polygon ``FeatureCollection`` carrying a numeric ``v``.
        lines: A line ``FeatureCollection`` carrying a numeric ``v``.

    Returns:
        The map the builder hands back (ST-20). What was *drawn* is read off the map — `layer_ids` for
        whether the layer survived, `artist()` for the artist it owns — rather than off this return value,
        which is the same object for a drawn layer and a skipped one.
    """
    calls = {
        "points": lambda: m.points(points),
        "choropleth": lambda: m.choropleth(polygons, column="v"),
        "polygons": lambda: m.polygons(polygons),
        "voronoi": lambda: m.voronoi(points, column="v"),
        "cartogram": lambda: m.cartogram(polygons, scale="v", column="v"),
        "quadtree": lambda: m.quadtree(points, column="v", nmax=1),
        "kde": lambda: m.kde(points),
        "sankey": lambda: m.sankey(lines, column="v"),
    }
    return calls[method]()


#: Every validating vector builder — the eight that share the ``_vector_input`` preamble.
VECTOR_BUILDERS = [
    # The Core spellings adopted at order 27a: the off-limb signal names the *builder* that drew nothing,
    # so the name a caller is shown is the name of the method they called.
    "points",
    "choropleth",
    "polygons",
    "voronoi",
    "cartogram",
    "quadtree",
    "kde",
    "sankey",
]


class TestOffLimbVectorLayers:
    """The vector builders answer an off-limb view exactly as the raster ones do (H3).

    The contract in ``digitalearth.base.crs`` says one signal covers both data families, and the vector half
    of it was written into :func:`~digitalearth.base.crs.reproject`. This tier never reached it: the shared
    preamble called ``features.to_crs`` directly, so a globe that hides the data gave a raw
    ``ValueError: zero-size array to reduction operation fmin`` from ``choropleth`` and an all-masked layer
    from ``points`` — which ``strict=True`` did not even notice. These tests drive the real orthographic
    warp rather than monkeypatching the reprojection, because the bypass was the bug.
    """

    @pytest.fixture
    def points(self):
        """Five scattered lon/lat points over the Netherlands, with a numeric ``v``.

        Returns:
            FeatureCollection: the point fixture every far-side view hides.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import Point

        coords = [(4.0, 53.0), (4.6, 53.1), (4.2, 53.6), (4.9, 53.7), (4.4, 53.35)]
        return FeatureCollection(
            gpd.GeoDataFrame(
                {"v": [1.0, 2.0, 3.0, 4.0, 5.0]},
                geometry=[Point(x, y) for x, y in coords],
                crs=4326,
            )
        )

    @pytest.fixture
    def polygons(self):
        """Three lon/lat squares over the Netherlands, with a numeric ``v``.

        Returns:
            FeatureCollection: the polygon fixture every far-side view hides.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import box

        return FeatureCollection(
            gpd.GeoDataFrame(
                {"v": [1.0, 2.0, 3.0]},
                geometry=[
                    box(4.0 + i * 0.5, 53.0, 4.4 + i * 0.5, 53.4) for i in range(3)
                ],
                crs=4326,
            )
        )

    @pytest.fixture
    def lines(self):
        """Two lon/lat lines over the Netherlands, with a numeric ``v``.

        Returns:
            FeatureCollection: the line fixture ``sankey`` draws.
        """
        import geopandas as gpd
        from pyramids.feature import FeatureCollection
        from shapely.geometry import LineString

        return FeatureCollection(
            gpd.GeoDataFrame(
                {"v": [1.0, 2.0]},
                geometry=[
                    LineString([(4.0, 53.0), (4.5, 53.3)]),
                    LineString([(4.5, 53.3), (5.0, 53.6)]),
                ],
                crs=4326,
            )
        )

    @pytest.mark.parametrize("method", VECTOR_BUILDERS)
    def test_every_vector_builder_draws_nothing(self, method, points, polygons, lines):
        """A hidden vector layer draws nothing and registers nothing, like every hidden raster layer."""
        m = _far_side()
        _draw(m, method, points, polygons, lines)
        assert m.layer_ids == [], (
            f"{method} should draw nothing when its features are behind the limb"
        )
        assert m.layers == [], f"{method} must not register a layer it could not draw"

    @pytest.mark.parametrize("method", VECTOR_BUILDERS)
    def test_strict_raises_off_limb_naming_the_layer(
        self, method, points, polygons, lines
    ):
        """Under ``strict=True`` the same call raises ``OffLimbError``, naming the layer it dropped."""
        from digitalearth.static import OffLimbError

        m = Map(
            crs=projections.orthographic(lon=-175, lat=15),
            globe=True,
            figsize=(4, 4),
            strict=True,
        )
        with pytest.raises(OffLimbError, match=method):
            _draw(m, method, points, polygons, lines)

    def test_choropleth_no_longer_dies_inside_numpy(self, polygons):
        """The measured symptom: a globe choropleth raised numpy's ``fmin`` complaint, strict or not.

        Test scenario:
            ``_finite_polygons`` dropped every far-side ring, and the empty value array then reached
            ``np.nanmin`` inside the colour scaling — a raw ``ValueError`` naming nothing the caller wrote.
        """
        m = _far_side()
        m.choropleth(polygons, column="v")
        assert m.layer_ids == [], (
            "an off-limb choropleth must skip, not crash in a reduction"
        )

    def test_an_unclipped_projection_warns_and_names_the_layer(self, points, caplog):
        """Off a globe there is no limb to hide behind, so the skip is a warning, not a debug line."""
        import logging

        m = Map(crs=projections.orthographic(lon=-175, lat=15), figsize=(4, 4))
        with caplog.at_level(
            logging.WARNING, logger="digitalearth.static.builders.base"
        ):
            m.points(points)
            assert m.layer_ids == []
        assert any("points" in record.getMessage() for record in caplog.records), (
            f"the warning must name the layer, got {[r.getMessage() for r in caplog.records]}"
        )

    @pytest.mark.parametrize("method", VECTOR_BUILDERS)
    def test_the_same_builders_still_draw_when_visible(
        self, method, points, polygons, lines
    ):
        """The positive control: a guard that drew nothing unconditionally would pass everything above."""
        visible = Map(
            crs=projections.orthographic(lon=4.5, lat=53.3), globe=True, figsize=(4, 4)
        )
        _draw(visible, method, points, polygons, lines)
        assert visible.artist() is not None, (
            f"{method} must still draw when its features are on the view"
        )
        assert len(visible.layers) == 1, f"{method} must register the layer it drew"
