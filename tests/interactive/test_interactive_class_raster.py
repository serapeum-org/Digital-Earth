"""DI.1a — class_raster: categorical multiband raster composited via hv.ImageStack (#708 DG-13).

Type-level + categorical-scale assertions, no browser. The raster is built through pyramids
(``Dataset.from_array``), so no raw GDAL leaks into the test.
"""

import numpy as np
import pytest

hv = pytest.importorskip("holoviews")
gv = pytest.importorskip("geoviews")

from digitalearth.interactive import InteractiveMap


@pytest.fixture
def class_ds():
    """A seeded 3-band class-membership raster (EPSG:4326): water / urban / forest."""
    from pyramids.dataset import Dataset, GeoReference

    arr = np.zeros((3, 10, 10), "float32")
    arr[0, :5, :] = 1.0  # water in the top half
    arr[1, 5:, :5] = 1.0  # urban bottom-left
    arr[2, 5:, 5:] = 1.0  # forest bottom-right
    return Dataset.from_array(
        arr, geo_ref=GeoReference(geo=(0.0, 0.1, 0.0, 1.0, 0.0, -0.1), epsg=4326)
    )


class TestClassRaster:
    """``class_raster`` composites per-class bands into a coloured ``ImageStack`` with a categorical scale."""

    def test_records_class_stack_via_and_categories(self, class_ds):
        m = InteractiveMap(crs=4326).class_raster(
            class_ds, bands=[1, 2, 3], class_names=["water", "urban", "forest"]
        )
        symbology = m.figure_spec.layers.get(m.layer_ids[0]).symbology
        assert symbology.props["via"] == "class_stack"
        assert symbology.encoding("color").scale.categories == (
            "water",
            "urban",
            "forest",
        )

    def test_colors_are_recorded(self, class_ds):
        m = InteractiveMap(crs=4326).class_raster(
            class_ds, bands=[1, 2, 3], colors=["#0000ff", "#808080", "#008000"]
        )
        colors = m.figure_spec.layers.get(m.layer_ids[0]).symbology.props["colors"]
        assert list(colors) == ["#0000ff", "#808080", "#008000"]

    def test_default_colors_sample_a_categorical_palette(self, class_ds):
        m = InteractiveMap(crs=4326).class_raster(class_ds, bands=[1, 2, 3])
        colors = m.figure_spec.layers.get(m.layer_ids[0]).symbology.props["colors"]
        assert len(colors) == 3
        assert all(c.startswith("#") for c in colors)

    def test_draws_an_imagestack(self, class_ds):
        m = InteractiveMap(crs=4326).class_raster(class_ds, bands=[1, 2, 3])
        assert isinstance(m.layers[0], hv.ImageStack)

    def test_single_band_is_redirected_to_field(self, class_ds):
        m = InteractiveMap(crs=4326)
        with pytest.raises(ValueError, match="field"):
            m.class_raster(class_ds, bands=[1])

    def test_color_count_mismatch_raises(self, class_ds):
        m = InteractiveMap(crs=4326)
        with pytest.raises(ValueError, match="one colour per band"):
            m.class_raster(class_ds, bands=[1, 2, 3], colors=["#0000ff"])

    def test_off_crs_stack_is_read_from_the_warped_raster(self, class_ds, monkeypatch):
        """An off-CRS class raster feeds its band stack from the warped raster, not the original.

        Args:
            class_ds: The EPSG:4326 class-membership fixture.
            monkeypatch: pytest's patcher, recording the CRS each band stack is read in.

        Test scenario:
            Counting warps cannot catch a skipped gate: `_to_display_source` would still warp once for the
            coordinates, leaving 4326 class bands drawn on 3857 axes. The raster handed to `get_stack` can.
        """
        import digitalearth.base.sources as sources_mod

        read_in = []
        real_get_stack = sources_mod.get_stack

        def _recording_get_stack(data, bands):
            read_in.append(data.epsg)
            return real_get_stack(data, bands)

        monkeypatch.setattr(sources_mod, "get_stack", _recording_get_stack)
        m = InteractiveMap(crs=3857).class_raster(class_ds, bands=[1, 2, 3])
        assert isinstance(m.layers[0], hv.ImageStack), "the layer must draw"
        assert set(read_in) == {3857}, (
            f"the class bands must be read in the display CRS, got {read_in}"
        )
