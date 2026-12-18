"""Mosaic panel layout and data-table furniture (SMF-6 / SMF-7).

`mosaic` lays out named, possibly spanning, panels via matplotlib's `subplot_mosaic` (where `grid` is regular
rows x cols); `table` draws a data table on an axes. Both are standalone functions exported at the package root,
alongside `grid`/`facet` and `bar`/`pie`.
"""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.table import Table

import digitalearth
from digitalearth.static import Map
from digitalearth.static.charts.charts import table
from digitalearth.static.panels.figure import mosaic


class TestMosaic:
    """`mosaic` builds named panels that can span cells, sharing one figure."""

    def test_spanning_panel_and_keys(self):
        """A spanning key yields one Map; every panel shares the figure.

        Test scenario:
            `mosaic([["main", "main"], ["a", "b"]])` returns three Maps keyed main/a/b, all on one figure.
        """
        fig, maps = mosaic([["main", "main"], ["a", "b"]], crs=4326)
        assert sorted(maps) == ["a", "b", "main"], (
            f"unexpected panel keys: {sorted(maps)}"
        )
        assert all(isinstance(m, Map) for m in maps.values()), (
            "each panel must be a Map"
        )
        assert all(m.fig is fig for m in maps.values()), (
            "every panel shares the one figure"
        )
        plt.close(fig)

    def test_suptitle_sets_the_figure_heading(self):
        """`mosaic(..., suptitle=...)` sets the shared figure's heading.

        Test scenario:
            `mosaic([["a"]], suptitle="rainfall")` returns a figure whose suptitle is "rainfall".
        """
        fig, maps = mosaic([["a"]], crs=4326, suptitle="rainfall")
        assert fig.get_suptitle() == "rainfall", (
            f"suptitle should head the figure, got {fig.get_suptitle()!r}"
        )
        plt.close(fig)

    def test_empty_cell_gets_no_panel(self):
        """A '.' cell leaves a gap and produces no Map.

        Test scenario:
            `mosaic([["a", "."], ["a", "b"]])` returns only a/b (the '.' cell is skipped).
        """
        fig, maps = mosaic([["a", "."], ["a", "b"]], crs=4326)
        assert sorted(maps) == ["a", "b"], (
            f"the '.' cell must get no panel, got {sorted(maps)}"
        )
        plt.close(fig)


class TestTable:
    """`table` draws a data table and returns the Table."""

    def test_returns_table_with_cells(self):
        """A two-row table with a header reads back its first data cell.

        Test scenario:
            `table([["a", 1], ["b", 2]], col_labels=["name", "n"])` returns a Table whose (1, 0) cell is 'a'.
        """
        tbl = table(
            [["a", 1], ["b", 2]], col_labels=["name", "n"], row_labels=["r1", "r2"]
        )
        assert isinstance(tbl, Table), "table must return a matplotlib Table"
        assert tbl.get_celld()[(1, 0)].get_text().get_text() == "a", (
            "the first body cell should read 'a'"
        )
        plt.close("all")

    def test_values_are_stringified(self):
        """Mixed numeric/text values share a column as strings.

        Test scenario:
            `table([[1.5], ["n/a"]])` renders the float cell as '1.5'.
        """
        tbl = table([[1.5], ["n/a"]])
        assert tbl.get_celld()[(0, 0)].get_text().get_text() == "1.5", (
            "a float cell should render as '1.5'"
        )
        plt.close("all")

    def test_without_labels_on_an_existing_axes(self):
        """A table with no labels, drawn on a caller's axes, starts its body at row 0.

        Test scenario:
            `table([["a", "b"]], ax=ax)` (no column/row labels, explicit axes) puts the first body row at
            row index 0 and draws on the given axes.
        """
        fig, ax = plt.subplots()
        tbl = table([["a", "b"]], ax=ax)
        assert tbl.get_celld()[(0, 0)].get_text().get_text() == "a", (
            "the body should start at row 0 when there is no header"
        )
        plt.close(fig)


class TestRootExports:
    """mosaic and table are exported at the package root."""

    def test_importable_from_package_root(self):
        """`digitalearth.mosaic` and `digitalearth.table` resolve and are callable.

        Test scenario:
            Both names are accessible on the top-level package through the lazy export hook.
        """
        assert callable(digitalearth.mosaic), "digitalearth.mosaic should be callable"
        assert callable(digitalearth.table), "digitalearth.table should be callable"
