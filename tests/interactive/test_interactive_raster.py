"""DI.1a — interactive raster builders (image / rgb / quadmesh / contours / spaghetti).

Element-type and styling assertions plus matplotlib-backend render smokes — no browser, no network.
Runs in the ``interactive`` pixi env (``pixi run -e interactive test-interactive``); every test
``importorskip``s geoviews so the lean ``dev`` env skips cleanly.
"""

import numpy as np
import pytest

from digitalearth.interactive import InteractiveMap

hv = pytest.importorskip("holoviews")
pytest.importorskip("geoviews")


@pytest.fixture
def m() -> InteractiveMap:
    """A fresh Web-Mercator map for each test."""
    return InteractiveMap()


class TestImage:
    """``image`` — the I1 recipe (Dataset → display-CRS ``hv.Image``)."""

    def test_registers_hv_image_and_chains(self, m, dataset):
        out = m.field(dataset)
        assert out is m, "image() must return the map for chaining"
        assert len(m.layers) == 1
        assert isinstance(m.layers[0], hv.Image), (
            f"expected hv.Image, got {type(m.layers[0])}"
        )

    def test_image_from_source_builds_the_element_without_registering_it(
        self, m, dataset
    ):
        """``_image_from_source`` is the shared I1 recipe: reproject once, then build the image.

        Args:
            m: The map under test.
            dataset: The raster fixture.

        Test scenario:
            The recipe is the seam every raster builder reprojects through, so it has to hand back the
            same element ``image()`` registers — and hand it back without touching the map's layer list,
            which is what lets a builder compose one before deciding whether to add it.
        """
        element = m._image_from_source(m._to_display_source(dataset))
        assert isinstance(element, hv.Image), f"expected hv.Image, got {type(element)}"
        assert m.layers == [], "building an element must not register a layer"

    def test_the_data_taking_wrapper_is_gone(self, m):
        """The recipe has one spelling: ``_image_element`` lost its last caller and was removed.

        Args:
            m: The map under test.

        Test scenario:
            ``_image_element`` survived the ``_image_from_source`` split with no caller anywhere in
            ``src/``, which leaves a second, unused spelling of the recipe reading as a supported seam.
            Pinning the deletion is what stops it drifting back in.
        """
        assert not hasattr(m, "_image_element"), (
            "_image_element is dead — _image_from_source is the one recipe seam"
        )

    def test_image_is_plain_hv_not_gv(self, m, dataset):
        """Option A: pre-reprojected coordinates must NOT carry a GeoViews CRS (no re-projection)."""
        import geoviews as gv

        m.field(dataset)
        assert not isinstance(m.layers[0], gv.element.geo._Element), (
            "raster elements must be plain hv.Image — a gv element would re-project 3857 coords"
        )

    def test_coordinates_are_display_crs(self, m, dataset):
        """The element's x samples must be the reprojected (Web-Mercator) cell centres."""
        m.field(dataset)
        x_samples = m.layers[0].dimension_values("x", expanded=False)
        src = m._to_display_source(dataset)
        assert np.allclose(np.sort(x_samples), np.sort(src.x.values)), (
            "element x coordinates must match the pyramids-reprojected cell centres"
        )

    def test_limits_cmap_and_opacity_are_recorded(self, m, dataset):
        """The Core ``limits``/``opacity`` params record under the engine's own ``clim``/``alpha`` keys (#332)."""
        m.field(dataset, cmap="magma", limits=(0.0, 50.0), opacity=0.5)
        opts = hv.Store.lookup_options("bokeh", m.layers[0], "style").kwargs
        assert opts["cmap"] == "magma", f"cmap not honoured: {opts.get('cmap')}"
        assert opts["alpha"] == 0.5, f"alpha not honoured: {opts.get('alpha')}"
        plot = hv.Store.lookup_options("bokeh", m.layers[0], "plot").kwargs
        assert plot["clim"] == (0.0, 50.0), f"clim not honoured: {plot.get('clim')}"

    def test_bokeh_frame_and_hover_are_bokeh_only(self, m, dataset):
        m.field(dataset)
        plot = hv.Store.lookup_options("bokeh", m.layers[0], "plot").kwargs
        assert plot["width"] == m.width
        assert plot["height"] == m.height
        assert "hover" in plot["tools"], f"hover tool missing: {plot.get('tools')}"

    def test_nodata_renders_as_nan(self, m, dataset):
        """Masked (NoData) cells must become NaN so Bokeh draws them transparent."""
        m.field(dataset)
        values = m.layers[0].dimension_values(2, flat=False)
        assert np.isnan(values).any(), (
            "fixture nodata cells should surface as NaN in the element"
        )

    def test_mpl_backend_render_smoke(self, m, dataset, tmp_path):
        out = tmp_path / "image.png"
        m.field(dataset).save(str(out))
        assert out.exists() and out.stat().st_size > 0


class TestRgb:
    """``rgb`` — three-band composite with a percentile stretch."""

    def test_registers_hv_rgb(self, m, dataset):
        m.rgb(dataset, bands=(1, 1, 1))  # single-band fixture: grey composite
        assert isinstance(m.layers[0], hv.RGB), (
            f"expected hv.RGB, got {type(m.layers[0])}"
        )

    def test_channels_are_stretched_to_unit_range(self, m, dataset):
        m.rgb(dataset, bands=(1, 1, 1))
        red = m.layers[0].dimension_values("R", flat=False)
        finite = red[np.isfinite(red)]
        assert finite.min() >= 0.0 and finite.max() <= 1.0, (
            "channels must be clipped to [0, 1]"
        )

    def test_wrong_band_count_raises(self, m, dataset):
        with pytest.raises(ValueError, match="three bands"):
            m.rgb(dataset, bands=(1, 2))

    def test_frozen_limits_hold_the_stretch(self, m, dataset):
        """limits= replaces the per-call percentiles, so the interactive tier can hold a sequence steady.

        Test scenario:
            A white point far above the data renders it near black; the per-call stretch would push the same
            data to the full [0, 1] range. This is what lets a caller drive several frames on one stretch,
            the HoloViz counterpart of what Map.animate freezes for a composite.
        """
        m.rgb(dataset, bands=(1, 1, 1), limits=[(0.0, 1e9)] * 3)
        red = m.layers[0].dimension_values("R", flat=False)
        finite = red[np.isfinite(red)]
        assert finite.max() < 0.01, (
            f"a white point of 1e9 should render near black, got {finite.max()}"
        )

    def test_malformed_limits_are_refused(self, m, dataset):
        """The shared length check reaches the interactive kwarg, not just the matplotlib one."""
        with pytest.raises(ValueError, match="3 channels"):
            m.rgb(dataset, bands=(1, 1, 1), limits=[(0.0, 1.0)])

    def test_an_infinite_cell_does_not_become_the_white_point(self, m, dataset):
        """Sharing base/stretch changed inf handling here: nanpercentile kept it, finite() drops it.

        Test scenario:
            The old inline stretch used np.nanpercentile, which ignores NaN but not inf, so a single
            infinite cell dragged the white point to infinity and flattened the whole channel to zero.
        """
        import numpy as np_local
        from pyramids.dataset import Dataset, GeoReference

        values = np_local.arange(300.0, dtype="float32").reshape(3, 10, 10)
        values[0, 0, 0] = np_local.inf
        spiked = Dataset.from_array(
            arr=values,
            geo_ref=GeoReference(geo=(0.0, 1.0, 0.0, 10.0, 0.0, -1.0), epsg=4326),
        )
        m.rgb(spiked)
        red = m.layers[0].dimension_values("R", flat=False)
        finite = red[np_local.isfinite(red)]
        assert finite.max() > 0.5, (
            f"one inf cell must not flatten the channel, got max {finite.max()}"
        )

    def test_already_display_crs_skips_reproject(self, m, dataset, monkeypatch):
        """A dataset already in 3857 must not be warped again on the rgb path."""
        mercator = dataset.spatial.to_crs(3857)

        def _boom(*a, **k):  # pragma: no cover - only fires on regression
            raise AssertionError(
                "to_crs must not run for data already in the display CRS"
            )

        monkeypatch.setattr(type(mercator.spatial), "to_crs", _boom)
        m.rgb(mercator, bands=(1, 1, 1))
        assert isinstance(m.layers[0], hv.RGB)

    def test_off_crs_input_warps_exactly_once(self, m, dataset, monkeypatch):
        """An off-CRS rgb input must be reprojected exactly once (H1 — no double / no missed warp)."""
        assert dataset.epsg != 3857, "fixture must start off the display CRS"
        calls = {"n": 0}
        real_to_crs = type(dataset.spatial).to_crs

        def _counting_to_crs(self, *a, **k):
            calls["n"] += 1
            return real_to_crs(self, *a, **k)

        monkeypatch.setattr(type(dataset.spatial), "to_crs", _counting_to_crs)
        m.rgb(dataset, bands=(1, 1, 1))
        assert calls["n"] == 1, (
            f"rgb() must warp the dataset exactly once, warped {calls['n']}x"
        )

    def test_constant_channel_stretch_does_not_divide_by_zero(
        self, m, dataset, monkeypatch
    ):
        """A constant (zero-span) channel must stretch without NaN/inf from a 0 or NaN scale (M1)."""
        import numpy as np

        import digitalearth.base.sources as sources_mod

        src = m._to_display_source(dataset)
        rows, cols = src.z.values.shape
        constant = np.full((rows, cols), 7.0)  # zero-span channel: low == high
        monkeypatch.setattr(
            sources_mod, "get_stack", lambda data, bands: np.dstack([constant] * 3)
        )
        m.rgb(dataset, bands=(1, 1, 1))
        red = m.layers[0].dimension_values("R", flat=False)
        assert np.isfinite(red).all(), (
            "a constant channel must yield finite values, not NaN/inf"
        )


class TestQuadmeshAndContours:
    """``quadmesh`` / ``contours``, lines and filled bands."""

    def test_quadmesh_type(self, m, dataset):
        m.quadmesh(dataset)
        assert isinstance(m.layers[0], hv.QuadMesh), f"got {type(m.layers[0])}"

    def test_quadmesh_auto_rasterizes_above_threshold(self, m, dataset):
        """A cell count above big_data_threshold routes quadmesh through rasterize (#708 DG-5)."""
        m.quadmesh(dataset, big_data_threshold=1)
        assert isinstance(m.layers[0], hv.DynamicMap)
        assert (
            m.figure_spec.layers.get(m.layer_ids[0]).symbology.props["via"]
            == "rasterize"
        )

    def test_quadmesh_rasterize_false_stays_a_quadmesh(self, m, dataset):
        """rasterize=False keeps the cell-per-glyph QuadMesh even above the threshold (#708 DG-5)."""
        m.quadmesh(dataset, rasterize=False, big_data_threshold=1)
        assert isinstance(m.layers[0], hv.QuadMesh)
        assert (
            m.figure_spec.layers.get(m.layer_ids[0]).symbology.props["via"]
            == "quadmesh"
        )

    def test_small_quadmesh_stays_a_quadmesh(self, m, dataset):
        """A small grid (182 cells < default threshold) is not rasterized (#708 DG-5)."""
        m.quadmesh(dataset)
        assert (
            m.figure_spec.layers.get(m.layer_ids[0]).symbology.props["via"]
            == "quadmesh"
        )

    def test_contours_type_and_levels(self, m, dataset):
        m.contours(dataset, levels=5)
        assert isinstance(m.layers[0], hv.element.Contours), f"got {type(m.layers[0])}"

    def test_filled_contours_are_polygons(self, m, dataset):
        m.contours(dataset, levels=5, filled=True)
        assert isinstance(m.layers[0], hv.element.Polygons), f"got {type(m.layers[0])}"

    def test_contours_mpl_render_smoke(self, m, dataset, tmp_path):
        out = tmp_path / "contours.png"
        m.contours(dataset, levels=4).save(str(out))
        assert out.exists() and out.stat().st_size > 0


class TestSpaghetti:
    """``spaghetti`` — one contour layer per collection member."""

    def test_one_layer_per_member(self, m):
        from pyramids.dataset.collection import DatasetCollection

        dc = DatasetCollection.from_files(["examples/data/acc4000.tif"] * 3)
        m.spaghetti(dc, levels=4)
        assert len(m.layers) == 3, f"expected 3 contour layers, got {len(m.layers)}"
        assert all(isinstance(layer, hv.element.Contours) for layer in m.layers)

    def test_members_get_distinct_colours(self, m):
        """Each ensemble member gets its own colour from the cycle (L1 — not monochrome)."""
        from pyramids.dataset.collection import DatasetCollection

        dc = DatasetCollection.from_files(["examples/data/acc4000.tif"] * 3)
        m.spaghetti(dc, levels=4)
        colours = [
            hv.Store.lookup_options("bokeh", layer, "style").kwargs.get("color")
            for layer in m.layers
        ]
        assert len(set(colours)) == 3, (
            f"members must be distinct colours, got {colours}"
        )

    def test_explicit_color_disables_cycle(self, m):
        from pyramids.dataset.collection import DatasetCollection

        dc = DatasetCollection.from_files(["examples/data/acc4000.tif"] * 2)
        m.spaghetti(dc, levels=4, color="black")
        colours = {
            hv.Store.lookup_options("bokeh", layer, "style").kwargs.get("color")
            for layer in m.layers
        }
        assert colours == {"black"}, (
            f"explicit color must win over the cycle, got {colours}"
        )
