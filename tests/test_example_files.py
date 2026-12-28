"""The example files the notebooks read."""

import warnings
from pathlib import Path

import pytest

DATA = Path("examples/data")


@pytest.mark.parametrize("file", sorted(DATA.glob("*.geojson")), ids=lambda f: f.stem)
def test_a_table_is_read_without_a_warning(file):
    """A warning about the file would be shown under the cell of a notebook that reads it (#934)."""
    gpd = pytest.importorskip("geopandas")
    # Collected, not raised: the reader drops what is raised while it reads.
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        assert len(gpd.read_file(file))
    assert [str(each.message) for each in said] == []
