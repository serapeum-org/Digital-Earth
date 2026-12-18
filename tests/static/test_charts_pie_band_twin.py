"""Pie, band (fill_between) and twin-axes charts (SMF-5 partial / SMF-8).

`pie` and `band` wrap cleopatra's `PieGlyph` / `LineGlyph.fill_between`; `twin` returns a dual-unit twinned
Axes. All three are standalone chart functions (like `bar`), returning an Axes, and are exported at the package
root.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pytest
from matplotlib.axes import Axes

import digitalearth
from digitalearth.static.charts.charts import band, pie, twin


class TestPie:
    """`pie` draws one wedge per category."""

    def test_draws_a_wedge_per_category(self):
        """A three-category pie adds three wedge patches.

        Test scenario:
            `pie(["a", "b", "c"], [3, 1, 2])` returns an Axes carrying three wedge patches.
        """
        ax = pie(["a", "b", "c"], [3.0, 1.0, 2.0])
        assert isinstance(ax, Axes), "pie must return the Axes it drew on"
        assert len(ax.patches) == 3, f"expected 3 wedges, got {len(ax.patches)}"
        plt.close(ax.get_figure())

    def test_negative_values_refused(self):
        """A negative slice value is refused by the glyph.

        Test scenario:
            `pie(["a", "b"], [-1, 2])` raises ValueError.
        """
        with pytest.raises(ValueError):
            pie(["a", "b"], [-1.0, 2.0])


class TestBand:
    """`band` fills the envelope between an upper curve and a lower bound."""

    def test_scalar_baseline_fills_one_collection(self):
        """A band to a scalar baseline adds one filled collection.

        Test scenario:
            `band([0, 1, 2], [1, 3, 2], y2=0.0)` returns an Axes with one PolyCollection.
        """
        ax = band([0, 1, 2], [1.0, 3.0, 2.0], y2=0.0)
        assert isinstance(ax, Axes), "band must return the Axes it drew on"
        assert len(ax.collections) == 1, (
            f"expected one filled band, got {len(ax.collections)}"
        )
        plt.close(ax.get_figure())

    def test_array_lower_curve(self):
        """A band between two arrays is a varying-width envelope.

        Test scenario:
            `band([0, 1, 2], [2, 4, 3], y2=[0, 1, 1.5])` returns an Axes with one PolyCollection.
        """
        ax = band([0, 1, 2], [2.0, 4.0, 3.0], y2=[0.0, 1.0, 1.5])
        assert len(ax.collections) == 1, (
            f"expected one filled band, got {len(ax.collections)}"
        )
        plt.close(ax.get_figure())


class TestTwin:
    """`twin` returns a dual-unit twinned Axes."""

    def test_y_twin_shares_position(self):
        """A y-twin is a new Axes at the same position as the original.

        Test scenario:
            `twin(ax)` returns a different Axes whose position matches `ax`.
        """
        fig, ax = plt.subplots()
        right = twin(ax)
        assert right is not ax, "twin must be a new Axes"
        assert right.get_position().bounds == ax.get_position().bounds, (
            "the twin overlays the original"
        )
        plt.close(fig)

    def test_x_twin(self):
        """An x-twin shares the y axis.

        Test scenario:
            `twin(ax, axis="x")` returns a new Axes.
        """
        fig, ax = plt.subplots()
        top = twin(ax, axis="x")
        assert top is not ax, "an x-twin must be a new Axes"
        plt.close(fig)

    def test_bad_axis_refused(self):
        """An axis that is neither x nor y is refused.

        Test scenario:
            `twin(ax, axis="z")` raises ValueError naming the valid axes.
        """
        fig, ax = plt.subplots()
        with pytest.raises(ValueError, match="must be 'x' or 'y'"):
            twin(ax, axis="z")
        plt.close(fig)


class TestRootExports:
    """pie, band and twin are exported at the package root, like bar."""

    def test_importable_from_package_root(self):
        """`digitalearth.pie` / `.band` / `.twin` resolve through the lazy export hook.

        Test scenario:
            Each name is accessible on the top-level package and is callable.
        """
        for name in ("pie", "band", "twin"):
            assert callable(getattr(digitalearth, name)), (
                f"digitalearth.{name} should be callable"
            )
