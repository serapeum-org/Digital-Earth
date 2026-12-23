"""The classes of land-cover maps, and how the shared classifier uses them."""

import re

import numpy as np
import pytest

from digitalearth.base.autostyle import list_styles
from digitalearth.base.landcover import land_cover, land_cover_names
from digitalearth.base.raster_classes import (
    MAX_RASTER_CATEGORIES,
    asks_categorical,
    classify_band,
)


@pytest.mark.parametrize("name", land_cover_names())
def test_every_table_is_whole(name):
    """A code is a whole number, and has a name and a colour no other class has."""
    cover = land_cover(name)
    codes = list(cover.classes)
    assert codes == sorted(codes)
    assert all(isinstance(code, int) for code in codes)
    labels, colors = cover.labels_of(codes), cover.colors_of(codes)
    assert len(set(labels)) == len(codes)
    assert all(labels)
    assert len(set(colors)) == len(codes)
    assert all(re.fullmatch(r"#[0-9a-f]{6}", color) for color in colors)
    assert cover.title
    assert cover.dataset


@pytest.mark.parametrize(
    ("name", "code", "label", "color"),
    [
        ("worldcover", 80, "Permanent water bodies", "#0064c8"),
        ("nlcd", 11, "Open water", "#466b9f"),
        ("corine", 111, "Continuous urban fabric", "#e6004d"),
        ("igbp", 17, "Water Bodies", "#1c0dff"),
        ("dynamic_world", 0, "Water", "#419bdf"),
    ],
)
def test_a_class_is_the_providers_own(name, code, label, color):
    """One class of each table, as its provider publishes it."""
    assert land_cover(name).classes[code] == (label, color)


def test_the_classifier_takes_a_maps_name():
    """In any case, with the codes the band holds. An unknown code is grey and keeps its number."""
    classes = classify_band(np.array([[80, 10], [7, 10]]), "WorldCover", None, None)
    assert classes.scale.categories == (7, 10, 80)
    assert classes.colors == ("#cccccc", "#006400", "#0064c8")
    assert classes.labels == ("7", "Tree cover", "Permanent water bodies")
    assert asks_categorical("NLCD")
    assert not asks_categorical("quantiles")


def test_a_palette_of_the_callers_own_keeps_the_names():
    """`cmap=` still decides the colours."""
    classes = classify_band(
        np.array([10, 80]), "worldcover", None, ["#111111", "#222222"]
    )
    assert classes.colors == ("#111111", "#222222")
    assert classes.labels == ("Tree cover", "Permanent water bodies")


def test_a_map_may_have_more_classes_than_a_palette_can_tell_apart():
    """CORINE has 44, and its key is one its readers know. Nameless codes still stop at the usual number."""
    codes = np.array(list(land_cover("corine").classes))
    assert len(classify_band(codes, "corine", None, None).colors) == 44
    with pytest.raises(ValueError, match=f"at most {MAX_RASTER_CATEGORIES}"):
        classify_band(codes, "categorical", None, None)


def test_the_tables_are_not_styles_of_variables():
    """They sit beside the style library, which reads every other file there."""
    assert not set(land_cover_names()) & set(list_styles())


def test_a_band_of_floats_with_gaps_is_read_as_codes():
    """A masked band often comes as floats, whose missing cells are no class."""
    band = np.array([[10.0, np.nan], [80.0, 10.0]], dtype="float32")
    classes = classify_band(band, "worldcover", None, None)
    assert classes.labels == ("Tree cover", "Permanent water bodies")
    assert classes.colors == ("#006400", "#0064c8")


def test_codes_chosen_beforehand_are_named_and_coloured_in_their_order():
    """Several bands with one key share the codes, whichever of them a band holds."""
    classes = classify_band(
        np.array([10, 10]), "worldcover", None, None, categories=[10, 50, 80]
    )
    assert classes.labels == ("Tree cover", "Built-up", "Permanent water bodies")
    assert classes.colors == ("#006400", "#fa0000", "#0064c8")
