"""A choropleth has the same classes on the web tier and on the static one."""

import pytest
from pyramids.feature import FeatureCollection

pytest.importorskip("maplibre")

from digitalearth import Map
from digitalearth.web import WebMap

SCHEMES = [
    "quantiles",
    "percentiles",
    "natural_breaks",
    "fisher_jenks",
    "std_mean",
    "equal_interval",
]


@pytest.fixture(scope="module")
def states():
    """The sixteen German states with the values 0 to 15; they have 116 parts together."""
    read = FeatureCollection.read_file("examples/data/germany_adm1.geojson")
    read = read.to_crs(4326)
    read["size"] = range(len(read))
    return read


def _scale(scene):
    """Return the colour scale the one layer of a map records."""
    return scene.get_layer(scene.layer_ids[0]).symbology.encoding("color").scale


class TestTheSameClasses:
    """One table gives one set of classes, whichever tier draws it (#888)."""

    @pytest.mark.parametrize("scheme", SCHEMES)
    def test_the_limits_agree(self, states, scheme):
        """Areas of several parts have the same limits on both tiers."""
        asked = {"column": "size", "scheme": scheme, "k": 3}
        web = WebMap().choropleth(states, **asked)
        with Map(crs=4326) as static:
            static.choropleth(states, **asked)
            assert _scale(static).breaks == pytest.approx(_scale(web).breaks)
