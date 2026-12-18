"""Named colour scale and rasterized export for `field()` (SMF-3 / SMF-4).

`field(scale="log"|"symlog")` builds the matching matplotlib norm and records the choice as a plain string, so
it survives a figure round trip (a `Normalize` object could not). `field(rasterized=True)` rasterises the drawn
artist so a vector export embeds it as an image; it, too, is recorded and replayed.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest
from matplotlib.colors import LogNorm, SymLogNorm
from pyramids.dataset import Dataset, GeoReference

from digitalearth.base.spec import FigureSpec
from digitalearth.static import Map
from digitalearth.static.builders.raster import _scale_norm


@pytest.fixture
def dem():
    """A small strictly-positive single-band raster (so a log scale is valid).

    Returns:
        Dataset: a 6x8 raster of values 1..48 in EPSG:3857.
    """
    arr = (np.arange(48, dtype="float32") + 1.0).reshape(6, 8)
    return Dataset.from_array(
        arr=arr,
        geo_ref=GeoReference(geo=(0.0, 1000.0, 0.0, 0.0, 0.0, -1000.0), epsg=3857),
    )


class TestLogScale:
    """`field(scale="log")` normalises colour logarithmically and records it."""

    def test_builds_a_lognorm_and_records_the_scale(self, dem):
        """A log field's artist carries a LogNorm and the layer records scale='log'.

        Test scenario:
            `field(scale="log")` draws, the mappable's norm is a `LogNorm`, and the layer's symbology records
            `scale="log"` (a plain string that can travel in a figure).
        """
        m = Map(crs=3857)
        m.field(dem, scale="log")
        layer_id = m.layer_ids[-1]
        assert isinstance(m.artist(layer_id).norm, LogNorm), (
            "a log scale must apply a LogNorm"
        )
        assert m.get_layer(layer_id).symbology.props["scale"] == "log", (
            "scale must be recorded on the layer"
        )
        m.close()

    def test_limits_feed_the_norm(self, dem):
        """limits=(vmin, vmax) set the LogNorm's ends rather than reaching the glyph as a separate clim.

        Test scenario:
            `field(scale="log", limits=(1, 48))` builds a LogNorm bounded at 1 and 48.
        """
        m = Map(crs=3857)
        m.field(dem, scale="log", limits=(1.0, 48.0))
        norm = m.artist(m.layer_ids[-1]).norm
        assert (norm.vmin, norm.vmax) == (1.0, 48.0), (
            f"limits must feed the norm, got {(norm.vmin, norm.vmax)}"
        )
        m.close()


class TestSymlogScale:
    """`field(scale="symlog")` applies a SymLogNorm."""

    def test_builds_a_symlognorm(self, dem):
        """A symlog field's artist carries a SymLogNorm.

        Test scenario:
            `field(scale="symlog")` draws and the mappable's norm is a `SymLogNorm`.
        """
        m = Map(crs=3857)
        m.field(dem, scale="symlog")
        assert isinstance(m.artist(m.layer_ids[-1]).norm, SymLogNorm), (
            "a symlog scale must apply a SymLogNorm"
        )
        m.close()


class TestScaleIsRefusedWithConflictingOptions:
    """`scale=` cannot combine with another colour-normalisation or a classification."""

    def test_unknown_scale_is_refused(self, dem):
        """An unknown scale name is refused, naming the accepted ones.

        Test scenario:
            `field(scale="bogus")` raises ValueError mentioning the valid scales.
        """
        m = Map(crs=3857)
        with pytest.raises(ValueError, match="is not a colour scale") as exc:
            m.field(dem, scale="bogus")
        assert "log" in str(exc.value), "the refusal should list the valid scales"
        m.close()

    def test_scale_with_color_scale_is_refused(self, dem):
        """scale= and color_scale= together are refused.

        Test scenario:
            `field(scale="log", color_scale="midpoint")` raises ValueError.
        """
        m = Map(crs=3857)
        with pytest.raises(ValueError, match="scale= or color_scale"):
            m.field(dem, scale="log", color_scale="midpoint", midpoint=10.0)
        m.close()

    def test_scale_with_scheme_is_refused(self, dem):
        """scale= and a classification scheme= together are refused.

        Test scenario:
            `field(scale="log", scheme="quantiles", k=4)` raises ValueError.
        """
        m = Map(crs=3857)
        with pytest.raises(ValueError, match="scale= or scheme"):
            m.field(dem, scale="log", scheme="quantiles", k=4)
        m.close()


class TestScaleNormGuard:
    """`_scale_norm` refuses a scale it does not build (the guard behind the builder's validation)."""

    def test_unknown_scale_raises(self):
        """`_scale_norm("bogus", ...)` raises ValueError naming the valid scales.

        Test scenario:
            The builder validates first, so this guard is defensive; exercise it directly.
        """
        with pytest.raises(ValueError, match="is not one of"):
            _scale_norm("bogus", None, None)


class TestRasterized:
    """`field(rasterized=True)` rasterises the artist and records it."""

    def test_sets_rasterized_on_the_artist(self, dem):
        """The drawn field artist is rasterised and the choice is recorded.

        Test scenario:
            `field(rasterized=True)` draws an artist whose `get_rasterized()` is True, and the layer records
            `rasterized=True`.
        """
        m = Map(crs=3857)
        m.field(dem, rasterized=True)
        layer_id = m.layer_ids[-1]
        assert m.artist(layer_id).get_rasterized() is True, (
            "rasterized=True must rasterise the artist"
        )
        assert m.get_layer(layer_id).symbology.props["rasterized"] is True, (
            "rasterized must be recorded"
        )
        m.close()

    def test_default_is_not_rasterized(self, dem):
        """Without the flag the field artist is not rasterised.

        Test scenario:
            A plain `field(dem)` leaves the artist non-rasterised (matplotlib's default).
        """
        m = Map(crs=3857)
        m.field(dem)
        assert m.artist(m.layer_ids[-1]).get_rasterized() is False, (
            "the default must not rasterise"
        )
        m.close()


class TestRoundTrip:
    """scale and rasterized survive figure_spec -> to_dict -> from_dict -> draw_figure."""

    def test_scale_and_rasterized_reproduced_from_a_stored_figure(self, dem, tmp_path):
        """A stored figure redraws a log, rasterised field with the same norm and rasterised artist.

        Test scenario:
            A field drawn from a file with `scale="log", rasterized=True` is serialised, read back, and drawn
            into a fresh map; the redrawn artist carries a LogNorm and is rasterised.
        """
        path = tmp_path / "dem.tif"
        dem.io.to_file(str(path))

        src = Map(crs=3857)
        src.field(str(path), scale="log", rasterized=True)
        stored = src.figure_spec.to_dict()
        src.close()

        redrawn = Map(crs=3857).draw_figure(FigureSpec.from_dict(stored))
        art = redrawn.artist(redrawn.layer_ids[-1])
        assert isinstance(art.norm, LogNorm), (
            "the log scale must survive the round trip"
        )
        assert art.get_rasterized() is True, "rasterized must survive the round trip"
        redrawn.close()
