"""`colorbar(histogram=True)` draws the value distribution beside the bar (PAR-B3).

cleopatra 0.47.0 ships ``styling.colorbar.histogram_colorbar``; these tests pin that the static
``colorbar`` builder routes to it only when asked, draws without error, and still records the colour guide.
"""

import matplotlib

matplotlib.use("Agg")

from unittest.mock import patch

import numpy as np
import pytest
from pyramids.dataset import Dataset, GeoReference

import digitalearth.static.legends.legend as legend_module
from digitalearth.static import Map


@pytest.fixture
def dem():
    """A small synthetic single-band raster with spread for a histogram to count.

    Returns:
        A 6×8 ``Dataset`` of distinct values in EPSG:4326.
    """
    arr = np.arange(48, dtype="float32").reshape(6, 8)
    geo = (0.0, 1.0, 0.0, 6.0, 0.0, -1.0)
    return Dataset.from_array(arr=arr, geo_ref=GeoReference(geo=geo, epsg=4326))


class TestColorbarHistogram:
    """The histogram flag routes the key through cleopatra's histogram colorbar."""

    def test_histogram_true_routes_to_the_histogram_colorbar(self, dem):
        """`colorbar(histogram=True)` calls `histogram_colorbar` exactly once and chains.

        Test scenario:
            The flag is the whole of the wiring, so a spy on the cleopatra helper records one call and the
            builder still returns ``self`` for chaining.
        """
        real = legend_module.histogram_colorbar
        calls = []

        def spy(*args, **kwargs):
            calls.append(kwargs)
            return real(*args, **kwargs)

        m = Map(crs=4326)
        m.field(dem, name="d")
        with patch.object(legend_module, "histogram_colorbar", spy):
            returned = m.colorbar(label="h", histogram=True)
        drew = len(calls)
        m.close()
        assert drew == 1, drew
        assert returned is not None

    def test_the_default_colorbar_draws_no_histogram(self, dem):
        """A plain `colorbar()` never reaches `histogram_colorbar`.

        Test scenario:
            The distribution is opt-in, so the default path draws the bar alone and the spy records nothing.
        """
        calls = []
        m = Map(crs=4326)
        m.field(dem, name="d")
        with patch.object(
            legend_module, "histogram_colorbar", lambda *a, **k: calls.append(1)
        ):
            m.colorbar(label="h")
        drew = len(calls)
        m.close()
        assert drew == 0, drew

    def test_the_colour_guide_is_still_recorded(self, dem):
        """The histogram is call-time styling, so the recorded guide is unchanged.

        Test scenario:
            Keying with ``histogram=True`` records the same ``Guide`` a plain key does — the distribution is
            not part of the description and does not travel in the figure.
        """
        m = Map(crs=4326)
        m.field(dem, name="d")
        m.colorbar(label="h", histogram=True)
        guide = m.get_layer("d").symbology.guide()
        m.close()
        assert guide.show is True and guide.title == "h", guide
