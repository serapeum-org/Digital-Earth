"""The aliases of the web backend, through `quickmap` and through pyramids' `plot(backend=…)`."""

import pytest

pytest.importorskip("maplibre")

from pyramids.base import _plot_backends  # noqa: E402
from pyramids.dataset import Dataset  # noqa: E402

from digitalearth import api  # noqa: E402
from digitalearth.web import WebMap  # noqa: E402
from tests.base.plot_backend_registry import registry_from_declaration  # noqa: E402

#: Every alias of this backend, read from the table so a new one is checked without being listed here.
ALIASES = sorted(alias for alias, tier in api.BACKEND_ALIASES.items() if tier == "web")


@pytest.fixture
def dem():
    """A single-band raster to draw.

    Returns:
        The bundled accumulation raster.
    """
    return Dataset.read_file("examples/data/acc4000.tif")


class TestTheAliasesOfTheWebBackend:
    """Each engine name this backend answers to builds a `WebMap`, by either route."""

    def test_the_engine_names_are_among_the_aliases(self):
        """The table still holds this backend's engine names, so the cases below are not empty.

        Test scenario:
            The cases are read from the table. Were it to lose this backend's aliases, they would
            all be skipped as an empty set, and nothing would say so.
        """
        assert {"maplibre", "deckgl"} <= set(ALIASES), ALIASES

    @pytest.mark.parametrize("alias", ALIASES)
    def test_quickmap_builds_the_web_scene(self, alias, dem):
        """`quickmap(backend=alias)` builds this backend's scene.

        Args:
            alias: One alias of the web backend.
            dem: The raster fixture.

        Test scenario:
            Resolving in `_canonical_backend` is not the same as being usable: the name has to pass
            `quickmap`'s own validation and reach this backend's builder, with the engine present.
        """
        built = api.quickmap(dem, band=1, backend=alias)
        assert isinstance(built, WebMap), (
            f"backend={alias!r} should have built a WebMap, got {type(built).__name__}"
        )

    @pytest.mark.parametrize("alias", ALIASES)
    def test_pyramids_plot_reaches_the_web_scene(self, alias, dem, monkeypatch):
        """`ds.plot(backend=alias, band=0, title=…)` returns a titled `WebMap`.

        Args:
            alias: One alias of the web backend.
            dem: The raster fixture.
            monkeypatch: pytest's patcher, giving pyramids the registry the declaration describes.

        Test scenario:
            An alias that is not registered takes pyramids' fallback, which forwards the 0-based
            `band=0` unshifted and hands `title` to the raster builder, which has no such keyword.
            Registered, the band is shifted and the title is set on the finished map, as under
            `web`. pyramids is given the registry it would discover from the declared entry
            points, so the test does not wait for the package to be installed again.
        """
        monkeypatch.setattr(_plot_backends, "_CACHE", registry_from_declaration())
        built = dem.plot(backend=alias, band=0, title="Accumulation")
        assert isinstance(built, WebMap), (
            f"backend={alias!r} should have returned a WebMap, got {type(built).__name__}"
        )
        assert len(built.layers) == 1, (
            f"expected one raster layer, got {built.layer_ids}"
        )
        assert "Accumulation" in built.to_html(), "the title should be on the page"
