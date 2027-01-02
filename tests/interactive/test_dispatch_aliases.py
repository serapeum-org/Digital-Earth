"""The aliases of the interactive backend, through `quickmap` and through pyramids' `plot(backend=…)`."""

import pytest

pytest.importorskip("geoviews")

from pyramids.base import _plot_backends  # noqa: E402
from pyramids.dataset import Dataset  # noqa: E402

from digitalearth import api  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402
from tests.base.plot_backend_registry import registry_from_declaration  # noqa: E402

#: Every alias of this backend, read from the table so a new one is checked without being listed here.
ALIASES = sorted(
    alias for alias, tier in api.BACKEND_ALIASES.items() if tier == "interactive"
)


@pytest.fixture
def dem():
    """A single-band raster to draw.

    Returns:
        The bundled accumulation raster.
    """
    return Dataset.read_file("examples/data/acc4000.tif")


class TestTheAliasesOfTheInteractiveBackend:
    """Each engine name this backend answers to builds an `InteractiveMap`, by either route."""

    def test_the_engine_names_are_among_the_aliases(self):
        """The table still holds this backend's engine names, so the cases below are not empty.

        Test scenario:
            The cases are read from the table. Were it to lose this backend's aliases, they would
            all be skipped as an empty set, and nothing would say so.
        """
        assert {"holoviews", "geoviews", "bokeh"} <= set(ALIASES), ALIASES

    @pytest.mark.parametrize("alias", ALIASES)
    def test_quickmap_builds_the_interactive_scene(self, alias, dem):
        """`quickmap(backend=alias)` builds this backend's scene.

        Args:
            alias: One alias of the interactive backend.
            dem: The raster fixture.

        Test scenario:
            Resolving in `_canonical_backend` is not the same as being usable: the name has to pass
            `quickmap`'s own validation and reach this backend's builder, with the engine present.
        """
        built = api.quickmap(dem, band=1, backend=alias)
        assert isinstance(built, InteractiveMap), (
            f"backend={alias!r} should have built an InteractiveMap, got {type(built).__name__}"
        )

    @pytest.mark.parametrize("alias", ALIASES)
    def test_pyramids_plot_reaches_the_interactive_scene(self, alias, dem, monkeypatch):
        """`ds.plot(backend=alias, band=0)` returns an `InteractiveMap` with the first band drawn.

        Args:
            alias: One alias of the interactive backend.
            dem: The raster fixture.
            monkeypatch: pytest's patcher, giving pyramids the registry the declaration describes.

        Test scenario:
            An alias that is not registered takes pyramids' fallback, which forwards the 0-based
            `band=0` unshifted, and the call is refused as band -1. pyramids is given the registry
            it would discover from the declared entry points, so the test does not wait for the
            package to be installed again.
        """
        monkeypatch.setattr(_plot_backends, "_CACHE", registry_from_declaration())
        built = dem.plot(backend=alias, band=0)
        assert isinstance(built, InteractiveMap), (
            f"backend={alias!r} should have returned an InteractiveMap, got {type(built).__name__}"
        )
        assert len(built.layers) == 1, (
            f"expected one raster layer, got {built.layer_ids}"
        )
