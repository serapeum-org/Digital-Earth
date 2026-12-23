"""Tests for PAR-G2 — log/symlog axis scales and axis flip on charts (``axis_scale``)."""

import matplotlib

matplotlib.use("Agg")

import pytest

from digitalearth.static.charts.charts import axis_scale, line


class TestAxisScale:
    """Tests for the standalone ``axis_scale`` chart-axis helper."""

    def test_sets_log_scales(self):
        """A log x and y scale are applied to the axes and the same axes is returned."""
        ax = line([1, 2, 3], [10, 100, 1000])
        out = axis_scale(ax, xscale="log", yscale="log")
        assert out is ax, "axis_scale must return the same axes it was given"
        assert ax.get_xscale() == "log", ax.get_xscale()
        assert ax.get_yscale() == "log", ax.get_yscale()

    def test_symlog_scale(self):
        """A symlog scale (which admits zero/negatives) is honoured."""
        ax = line([-2, 0, 2], [-5, 0, 5])
        axis_scale(ax, yscale="symlog")
        assert ax.get_yscale() == "symlog", ax.get_yscale()

    def test_logit_scale(self):
        """A logit scale (values in (0, 1)) is accepted and applied."""
        ax = line([0, 1, 2], [0.1, 0.5, 0.9])
        axis_scale(ax, yscale="logit")
        assert ax.get_yscale() == "logit", ax.get_yscale()

    def test_xincrease_false_flips_x(self):
        """xincrease=False inverts the x axis (descending left-to-right)."""
        ax = line([0, 1, 2], [0, 1, 2])
        lo, hi = ax.get_xlim()
        axis_scale(ax, xincrease=False)
        lo2, hi2 = ax.get_xlim()
        assert lo2 > hi2, f"x axis should be inverted, got {(lo2, hi2)}"

    def test_yincrease_false_flips_y(self):
        """yincrease=False inverts the y axis (descending bottom-to-top)."""
        ax = line([0, 1, 2], [0, 1, 2])
        axis_scale(ax, yincrease=False)
        lo, hi = ax.get_ylim()
        assert lo > hi, f"y axis should be inverted, got {(lo, hi)}"

    def test_none_leaves_scale_untouched(self):
        """Passing no scale/flip leaves the axes exactly as it was (linear, ascending)."""
        ax = line([0, 1, 2], [0, 1, 2])
        axis_scale(ax)
        assert ax.get_xscale() == "linear"
        lo, hi = ax.get_xlim()
        assert lo < hi

    def test_rejects_unknown_scale(self):
        """An unknown scale name is rejected with a clear error, not passed to matplotlib raw."""
        ax = line([1, 2], [1, 2])
        with pytest.raises(ValueError, match="scale"):
            axis_scale(ax, xscale="bogus")

    def test_exported_from_package_root(self):
        """axis_scale is reachable from the package root like the other chart helpers."""
        import digitalearth

        assert digitalearth.axis_scale is axis_scale
