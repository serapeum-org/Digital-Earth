"""Tests for PAR-H3 big-data density shading — the datashader aggregation module.

The datashader call itself is not installed in the coverage CI envs (it rides the optional ``[datashade]``
extra), so these cover the parts that do not need it: the north-up/empty-mask grid finalisation, the aggregation
validator, and the lazy-import guard (which, with datashader absent, takes its real error path here).
"""

import numpy as np
import pytest

from digitalearth.static.render import datashade


class TestFinalizeGrid:
    """Tests for `_finalize_grid` — datashader's south-first grid to a north-up, empty-blanked one."""

    def test_count_flips_and_masks_zeros(self):
        """A count grid is flipped north-up and its zero bins become NaN."""
        raw = np.array([[0.0, 2.0], [3.0, 0.0]])
        out = datashade._finalize_grid(raw, mask_empty=True)
        assert np.isnan(out[0, 1]), out
        assert out[0, 0] == 3.0, out
        assert out[1, 1] == 2.0, out

    def test_value_reduction_keeps_real_zeros(self):
        """A value reduction only flips; a real 0.0 survives and only pre-existing NaNs stay blank."""
        raw = np.array([[0.0, np.nan], [5.0, 1.0]])
        out = datashade._finalize_grid(raw, mask_empty=False)
        assert out[0, 0] == 5.0, out
        assert out[1, 0] == 0.0, out
        assert np.isnan(out[1, 1]), out


class TestResolveAgg:
    """Tests for `_resolve_agg` — the aggregation-name validator (no datashader needed)."""

    def test_count_is_legal_without_values(self):
        """`count` needs no value column."""
        assert datashade._resolve_agg("count", has_values=False) is None

    def test_value_agg_needs_a_column(self):
        """A value reduction with no column names points()'s column= as the fix."""
        with pytest.raises(ValueError, match="give points\\(\\) a column="):
            datashade._resolve_agg("mean", has_values=False)

    def test_unknown_agg_lists_the_choices(self):
        """An unknown reduction is refused, listing the valid names."""
        with pytest.raises(ValueError, match="unknown shade agg 'median'"):
            datashade._resolve_agg("median", has_values=True)


class TestRequireDatashader:
    """Tests for the lazy-import guard — datashader is absent in this env, so the error path is real."""

    def test_missing_datashader_names_the_extra(self):
        """With datashader not installed, the guard raises an ImportError naming the [datashade] extra."""
        with pytest.raises(ImportError, match="digitalearth\\[datashade\\]"):
            datashade._require_datashader()

    def test_shade_points_validates_agg_before_touching_datashader(self):
        """A bad agg is refused by the validator before the (missing) datashader import is reached."""
        with pytest.raises(ValueError, match="unknown shade agg"):
            datashade.shade_points(
                [0.0], [0.0], agg="median", x_range=(0.0, 1.0), y_range=(0.0, 1.0)
            )
