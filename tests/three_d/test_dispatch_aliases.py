"""The aliases of the 3-D backend, through `quickmap` and through pyramids' `plot(backend=…)`."""

import pytest

pv = pytest.importorskip("pyvista")

from pyramids.base import _plot_backends  # noqa: E402
from pyramids.dataset import Dataset  # noqa: E402

from digitalearth import api  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402
from tests.base.plot_backend_registry import registry_from_declaration  # noqa: E402

#: Every alias of this backend, read from the table so a new one is checked without being listed here.
ALIASES = sorted(alias for alias, tier in api.BACKEND_ALIASES.items() if tier == "3d")


@pytest.fixture(autouse=True)
def _force_off_screen():
    """Render headless, so the scene a plot call builds never opens a window."""
    previous = pv.OFF_SCREEN
    pv.OFF_SCREEN = True
    yield
    pv.OFF_SCREEN = previous


@pytest.fixture
def dem():
    """A single-band raster to draw.

    Returns:
        The bundled accumulation raster.
    """
    return Dataset.read_file("examples/data/acc4000.tif")


class TestTheAliasesOfThe3DBackend:
    """Each engine name this backend answers to builds a `Scene3D`, by either route."""

    def test_the_engine_names_are_among_the_aliases(self):
        """The table still holds this backend's engine names, so the cases below are not empty.

        Test scenario:
            The cases are read from the table. Were it to lose this backend's aliases, they would
            all be skipped as an empty set, and nothing would say so.
        """
        assert {"pyvista", "vtk"} <= set(ALIASES), ALIASES

    @pytest.mark.parametrize("alias", ALIASES)
    def test_quickmap_builds_the_3d_scene(self, alias, dem):
        """`quickmap(backend=alias)` builds this backend's scene.

        Args:
            alias: One alias of the 3-D backend.
            dem: The raster fixture.

        Test scenario:
            Resolving in `_canonical_backend` is not the same as being usable: the name has to pass
            `quickmap`'s own validation and reach this backend's builder, with the engine present.
        """
        built = api.quickmap(dem, band=1, backend=alias)
        try:
            assert isinstance(built, Scene3D), (
                f"backend={alias!r} should have built a Scene3D, got {type(built).__name__}"
            )
        finally:
            built.close()

    @pytest.mark.parametrize("alias", ALIASES)
    def test_pyramids_plot_reaches_the_3d_scene(self, alias, dem, monkeypatch):
        """`ds.plot(backend=alias, band=0, title=…)` returns a `Scene3D` with one terrain layer.

        Args:
            alias: One alias of the 3-D backend.
            dem: The raster fixture.
            monkeypatch: pytest's patcher, giving pyramids the registry the declaration describes.

        Test scenario:
            An alias that is not registered takes pyramids' fallback, which forwards the 0-based
            `band=0` unshifted and hands `title` to the terrain builder, where the engine refuses
            it. Registered, the band is shifted and the title is set on the finished scene, as
            under `3d`. pyramids is given the registry it would discover from the declared entry
            points, so the test does not wait for the package to be installed again.
        """
        monkeypatch.setattr(_plot_backends, "_CACHE", registry_from_declaration())
        built = dem.plot(backend=alias, band=0, title="Accumulation")
        try:
            assert isinstance(built, Scene3D), (
                f"backend={alias!r} should have returned a Scene3D, got {type(built).__name__}"
            )
            assert len(built.layers) == 1, f"expected one layer, got {built.layer_ids}"
        finally:
            built.close()
