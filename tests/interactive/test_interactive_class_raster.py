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


def _keyed(drawn) -> list[tuple[str, str]]:
    """The name and the colour of each entry in a drawn map's legend."""
    figure = hv.render(drawn.render())
    return [
        (item.label.value, item.renderers[0].glyph.fill_color)
        for legend in figure.legend
        for item in legend.items
    ]


class TestTheLegendOfAClassRaster:
    """Each class has its name beside its colour."""

    def _stack(self, class_ds, names, colors, **options):
        """A map of two classes."""
        m = InteractiveMap(crs=4326)
        return m.class_raster(
            class_ds, [1, 2], class_names=names, colors=colors, **options
        )

    def test_a_class_is_named_beside_its_colour(self, class_ds):
        """The legend holds the classes in order, in the colours of the picture."""
        m = self._stack(class_ds, ["forest", "water"], ["#00ff00", "#0000ff"])
        assert _keyed(m) == [("forest", "#00ff00"), ("water", "#0000ff")]

    def test_two_class_rasters_keep_both_sets_of_names(self, class_ds):
        """The second raster adds its classes to the legend of the first."""
        m = self._stack(class_ds, ["forest", "water"], ["#00ff00", "#0000ff"])
        m.class_raster(
            class_ds, [2, 3], class_names=["urban", "snow"], colors=["#888888", "#fff"]
        )
        assert [name for name, _ in _keyed(m)] == ["forest", "water", "urban", "snow"]

    def test_drawing_a_figure_again_does_not_repeat_the_classes(self, class_ds):
        """The hook runs once per frame of a figure, and the figure keeps its legend."""
        m = self._stack(class_ds, ["forest", "water"], ["#00ff00", "#0000ff"])
        plot = hv.renderer("bokeh").get_plot(m.render())
        plot.refresh()
        assert len(plot.state.legend[0].items) == 2

    def test_a_hidden_raster_has_no_legend(self, class_ds):
        """There is nothing on the map for the names to explain."""
        m = self._stack(
            class_ds, ["forest", "water"], ["#00ff00", "#0000ff"], visible=False
        )
        assert _keyed(m) == []

    def test_legend_moves_and_hides_it(self, class_ds):
        """`legend()` is what switches the key of any other layer of classes."""
        m = self._stack(class_ds, ["forest", "water"], ["#00ff00", "#0000ff"])
        figure = hv.render(m.legend(title="Cover").render())
        assert figure.legend[0].title == "Cover"
        assert _keyed(m.legend(visible=False)) == []

    def test_the_callers_hook_still_runs(self, class_ds):
        """A hook passed for the layer is run before the legend is drawn."""
        seen = []
        m = self._stack(
            class_ds,
            ["forest", "water"],
            ["#00ff00", "#0000ff"],
            hooks=[lambda plot, element: seen.append(plot)],
        )
        assert len(_keyed(m)) == 2
        assert seen

    def _picture(self, m, projected):
        """The axes of the map as matplotlib draws it, for an image or under a projection."""
        from digitalearth.interactive.render.matplotlib_style import drawn_by_matplotlib

        if projected:
            drawn = m.projection("PlateCarree").render()
        else:
            drawn = drawn_by_matplotlib(m.render())
        return hv.render(drawn, backend="matplotlib").axes[0]

    @pytest.mark.parametrize("projected", [False, True], ids=["image", "projected"])
    def test_an_image_has_the_colours_and_the_names(self, class_ds, projected):
        """matplotlib mixes a stack of images in colours of its own, and knows no legend for it."""
        m = self._stack(class_ds, ["forest", "water"], ["#00ff00", "#0000ff"])
        axes = self._picture(m.legend(title="Cover"), projected)
        picture = np.asarray(axes.images[0].get_array())[..., :3]
        assert (picture == [0, 1, 0]).all(axis=-1).any()
        assert not (picture[..., 0] > 0).any()
        legend = axes.get_legend()
        assert [text.get_text() for text in legend.get_texts()] == ["forest", "water"]
        assert legend.get_title().get_text() == "Cover"

    @pytest.mark.parametrize("projected", [False, True], ids=["image", "projected"])
    def test_a_legend_that_is_switched_off_is_not_in_the_image(
        self, class_ds, projected
    ):
        """`legend(visible=False)` holds for both engines."""
        m = self._stack(class_ds, ["forest", "water"], ["#00ff00", "#0000ff"])
        assert self._picture(m.legend(visible=False), projected).get_legend() is None

    def test_two_class_rasters_share_the_legend_of_an_image(self, class_ds):
        """The second adds its names to those of the first."""
        m = self._stack(class_ds, ["forest", "water"], ["#00ff00", "#0000ff"])
        m.class_raster(class_ds, [2, 3], class_names=["urban", "snow"])
        texts = self._picture(m, False).get_legend().get_texts()
        assert [t.get_text() for t in texts] == ["forest", "water", "urban", "snow"]

    def test_the_legend_is_in_a_saved_page(self, class_ds, tmp_path):
        """A page opened without Python has the names too."""
        page = tmp_path / "classes.html"
        self._stack(class_ds, ["forest", "water"], ["#00ff00", "#0000ff"]).save(page)
        text = page.read_text(encoding="utf-8")
        assert '"name":"Legend"' in text
        assert '"value":"forest"' in text
