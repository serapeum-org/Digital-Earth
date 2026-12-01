"""Tests for RP.11 — Batch rendering driver (digitalearth.ops.batch)."""

from pathlib import Path

import pytest

from digitalearth.ops.batch import Batch, _default_namer, load_input
from digitalearth.static import Map


class TestDefaultNamer:
    """Tests for the _default_namer helper."""

    @pytest.mark.parametrize(
        "item, index, expected",
        [
            ("data/lisbon_dem.tif", 0, "lisbon_dem"),
            (Path("a/b/acc4000.TIF"), 3, "acc4000"),
            (object(), 7, "figure_007"),
        ],
    )
    def test_naming(self, item, index, expected):
        """_default_namer uses the file stem for paths and figure_<index> otherwise.

        Args:
            item: The input being named (path-like or in-memory object).
            index: The input's position in the batch.
            expected: The expected output stem.
        """
        assert _default_namer(item, index) == expected, (
            f"{item!r} -> {_default_namer(item, index)}"
        )


class TestBatch:
    """Tests for the Batch driver."""

    def test_init_stores_config(self):
        """The constructor strips a leading dot from ext and keeps the shared defaults."""
        b = Batch(crs=3857, kind="contourf", ext=".pdf")
        assert b.ext == "pdf", f"ext should be normalised, got {b.ext!r}"
        assert b.defaults == {"crs": 3857, "kind": "contourf"}, (
            f"unexpected defaults: {b.defaults}"
        )

    def test_render_one_from_object(self, dataset):
        """render_one passes an in-memory pyramids object straight through to the plotter."""
        m = Batch(colorbar=False).render_one(dataset, crs=dataset.epsg)
        assert isinstance(m, Map), "expected one drawn layer on a Map"
        assert len(m.layers) == 1, "expected one drawn layer on a Map"

    def test_render_one_from_path(self, tmp_path, dataset):
        """render_one reads a path input via pyramids before plotting."""
        src = tmp_path / "scene.tif"
        dataset.io.to_file(str(src))
        m = Batch(colorbar=False).render_one(str(src), crs=dataset.epsg)
        assert len(m.layers) == 1, "a path input should be read and drawn"

    def test_run_writes_one_image_per_input(self, tmp_path, dataset):
        """run renders every input, saving one image per input and returning their paths."""
        outdir = tmp_path / "out"
        paths = Batch(crs=dataset.epsg, colorbar=False).run(
            [dataset, dataset], outdir, namer=lambda item, i: f"frame_{i}"
        )
        assert [p.name for p in paths] == ["frame_0.png", "frame_1.png"], (
            f"unexpected names: {paths}"
        )
        assert all(p.exists() and p.stat().st_size > 0 for p in paths), (
            "images must be non-empty"
        )

    def test_run_creates_outdir_and_uses_default_namer(self, tmp_path, dataset):
        """run creates a missing output directory and falls back to figure_<index> names."""
        outdir = tmp_path / "nested" / "out"
        paths = Batch(crs=dataset.epsg, colorbar=False).run([dataset], outdir)
        assert outdir.is_dir(), "run should create the output directory"
        assert paths[0].name == "figure_000.png", (
            f"default namer expected, got {paths[0].name}"
        )

    def test_run_overrides_take_precedence(self, tmp_path, dataset):
        """Per-run overrides win over construction-time defaults (ext from the override)."""
        b = Batch(crs=dataset.epsg, kind="imshow", colorbar=False, ext="png")
        paths = b.run([dataset], tmp_path, kind="contourf")
        assert paths[0].exists(), "the override run should still produce an image"

    def test_run_closes_each_scene_via_its_own_close(self, tmp_path):
        """run frees each scene through its own ``close()`` — so a non-matplotlib scene with no ``.fig``
        (a WebMap/Scene3D/InteractiveMap) is not crashed on the way out (TD-22, #208).

        Test scenario:
            A stub plotter returns a scene that has ``save``/``close`` but deliberately no ``.fig`` — the
            shape of the three engine-backed tiers. The old memory-bounding step reached ``scene.fig``.
        """
        closed: list[bool] = []

        class FiglessScene:
            """A scene that saves and closes but has no matplotlib figure to reach for."""

            def save(self, path):
                """Write a placeholder file so run() records a written path."""
                Path(path).write_text("scene", encoding="utf-8")
                return Path(path)

            def close(self):
                """Record that the driver freed this scene through its own close()."""
                closed.append(True)

        paths = Batch(lambda data, **kwargs: FiglessScene()).run(
            [object()], tmp_path, namer=lambda item, index: "s"
        )
        assert closed == [True], (
            "run must free the scene via scene.close(), not plt.close(scene.fig)"
        )
        assert paths[0].exists(), "the stub scene should still have been saved"

    def test_run_disambiguates_colliding_stems(self, tmp_path, dataset):
        """Inputs whose namer returns the same stem get index-suffixed names — no silent overwrite (L1)."""
        paths = Batch(crs=dataset.epsg, colorbar=False).run(
            [dataset, dataset], tmp_path, namer=lambda item, i: "dup"
        )
        assert [p.name for p in paths] == ["dup.png", "dup_1.png"], (
            f"unexpected names: {paths}"
        )
        assert len({p.name for p in paths}) == 2, (
            "the two outputs must be distinct files"
        )
        assert all(p.stat().st_size > 0 for p in paths), (
            "both images must be written and non-empty"
        )


class TestVectorPaths:
    """Regression tests for #229 — batch opened every path as a raster, so a vector path raised."""

    def test_render_one_opens_a_vector_path(self):
        """A .geojson path renders instead of raising GDAL's "not recognized as a supported file format".

        Test scenario:
            ``render_one`` is handed a vector *path* (not a loaded FeatureCollection), the case that used to
            go straight to ``Dataset.read_file`` and die there.
        """
        scene = Batch(crs=4326, colorbar=False).render_one("tests/data/points.geojson")
        assert len(scene.layers) == 1, (
            f"the vector path should have drawn one layer, got {len(scene.layers)}"
        )

    def test_run_writes_an_image_for_a_vector_path(self, tmp_path):
        """``Batch.run`` writes one non-empty image for a vector path.

        Test scenario:
            The end-to-end batch flow over the same file the CLI's ``plot`` subcommand already accepted.
        """
        paths = Batch(crs=4326, colorbar=False).run(
            ["tests/data/points.geojson"], tmp_path
        )
        assert [p.name for p in paths] == ["points.png"], f"unexpected outputs: {paths}"
        assert paths[0].stat().st_size > 0, "the written image must not be empty"

    def test_loader_chains_both_causes(self, tmp_path):
        """A file that is neither raster nor vector still raises the vector error chained from the raster one.

        Test scenario:
            The chaining the CLI's copy of this loader guaranteed must survive the move into ``batch``.
        """
        bogus = tmp_path / "not_geo.tif"
        bogus.write_text("this is plain text, not a geospatial file", encoding="utf-8")
        as_text = str(bogus)
        with pytest.raises(RuntimeError, match="not recognized") as exc:
            load_input(as_text)
        assert exc.value.__cause__ is not None, (
            "the raster cause should be chained onto the vector error"
        )
