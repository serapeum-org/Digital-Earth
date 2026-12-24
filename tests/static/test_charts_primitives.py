"""The errorbar/step/stairs/stackplot/violin chart primitives (PAR-G1, #680).

cleopatra 0.47.0 ships the five glyph methods (``LineGlyph.errorbar``/``step``/``stairs``/``stackplot`` and
``ViolinGlyph.violin``); these tests pin the thin standalone ``charts`` functions that wire them and the fact
that each is re-exported at the package root.
"""

import matplotlib

matplotlib.use("Agg")

import numpy as np
import pytest

import digitalearth
from digitalearth.static.charts.charts import (
    errorbar,
    stackplot,
    stairs,
    step,
    violin,
)


class TestErrorbar:
    """errorbar draws a series with error bars."""

    def test_a_constant_error_adds_one_container(self):
        """errorbar(yerr=…) draws one error-bar container on the axes.

        Test scenario:
            A three-point series with a scalar vertical error produces exactly one ErrorbarContainer.
        """
        ax = errorbar([0, 1, 2], [1.0, 3.0, 2.0], yerr=0.5)
        assert len(ax.containers) == 1, ax.containers


class TestStep:
    """step draws a piecewise-constant line."""

    def test_mid_step_adds_one_line(self):
        """step(where="mid") draws one step line.

        Test scenario:
            A four-point series drawn as a mid-step line adds exactly one Line2D.
        """
        ax = step([0, 1, 2, 3], [1.0, 3.0, 2.0, 4.0], where="mid")
        assert len(ax.lines) == 1, ax.lines


class TestStairs:
    """stairs draws a stair outline of bin values."""

    def test_explicit_edges_add_one_patch(self):
        """stairs(values, edges=…) draws one StepPatch.

        Test scenario:
            Five bin values with six explicit edges add exactly one patch.
        """
        ax = stairs([1.0, 3.0, 2.0, 4.0, 2.0], edges=[0, 1, 2, 3, 4, 5])
        assert len(ax.patches) == 1, ax.patches

    def test_mismatched_edges_are_refused(self):
        """stairs refuses an edge array that is not len(values) + 1.

        Test scenario:
            Five values with five edges (not six) is rejected by the glyph rather than drawn.
        """
        with pytest.raises(ValueError, match="edges"):
            stairs([1.0, 3.0, 2.0, 4.0, 2.0], edges=[0, 1, 2, 3, 4])


class TestStackplot:
    """stackplot draws a stacked area chart."""

    def test_two_series_add_two_collections(self):
        """stackplot stacks each series as its own filled collection.

        Test scenario:
            Two series over four x positions add two PolyCollections.
        """
        ax = stackplot([0, 1, 2, 3], [[1.0, 2.0, 3.0, 4.0], [2.0, 1.0, 2.0, 1.0]])
        assert len(ax.collections) == 2, ax.collections


class TestViolin:
    """violin draws one violin per distribution."""

    def test_two_distributions_draw_two_bodies(self):
        """violin draws a body per dataset.

        Test scenario:
            Two seeded normal samples at positions 1 and 2 draw at least two collections (the two bodies).
        """
        rng = np.random.default_rng(0)
        ax = violin([rng.normal(size=50), rng.normal(size=50) + 2.0], positions=[1, 2])
        assert len(ax.collections) >= 2, ax.collections


class TestRootExport:
    """Each primitive is reachable from the package root."""

    @pytest.mark.parametrize(
        "name", ["errorbar", "step", "stairs", "stackplot", "violin"]
    )
    def test_the_primitive_is_exported_at_the_root(self, name):
        """`from digitalearth import <primitive>` resolves to a callable.

        Args:
            name: The primitive under test.

        Test scenario:
            A chart primitive is part of the public surface, so it is both in ``digitalearth.__all__`` and
            importable as an attribute.
        """
        assert name in digitalearth.__all__, name
        assert callable(getattr(digitalearth, name)), name
