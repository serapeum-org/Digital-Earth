"""Dots placed in areas, as many as their counts ask for."""

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString, MultiPolygon, Polygon, box

from digitalearth.base.dotdensity import dots_for, round_step


@pytest.fixture
def areas():
    """Return two areas: a full one, and one with a small and a missing count."""
    return gpd.GeoDataFrame(
        {"cows": [1000, 30], "pigs": [500, np.nan], "name": ["a", "b"]},
        geometry=[box(5, 52, 6, 53), box(6, 52, 7, 53)],
        crs=4326,
    )


@pytest.mark.parametrize(
    ("total", "step"), [(0, 1), (3, 1), (5000, 1), (5001, 2), (1e6, 200), (1.1e6, 500)]
)
def test_a_step_is_round_and_gives_few_enough_dots(total, step):
    """A dot is never less than one thing."""
    assert round_step(total) == step


def test_each_area_gets_its_own_dots(areas):
    """A hundred and three of cows and fifty of pigs, each inside the area it counts."""
    dots, per_dot = dots_for(areas, ["cows", "pigs"], per_dot=10)
    assert per_dot == 10.0
    assert dots["counted"].value_counts().to_dict() == {"cows": 103, "pigs": 50}
    assert [int(dots.within(area).sum()) for area in areas.geometry] == [150, 3]
    assert dots.crs.to_epsg() == 4326


def test_the_same_seed_gives_the_same_dots(areas):
    """And another seed gives others."""
    first, again, other = (
        dots_for(areas, ["cows"], per_dot=10, seed=seed)[0] for seed in (1, 1, 2)
    )
    assert first.geometry.equals(again.geometry)
    assert not first.geometry.equals(other.geometry)


def test_a_part_of_a_dot_is_drawn_by_chance():
    """A hundred areas with half a dot each get about fifty, not none and not a hundred."""
    many = gpd.GeoDataFrame(
        {"n": [5] * 100}, geometry=[box(i, 0, i + 1, 1) for i in range(100)], crs=4326
    )
    dots, _ = dots_for(many, ["n"], per_dot=10)
    assert 30 < len(dots) < 70


def test_dots_are_even_over_the_ground():
    """In a tall area a degree of longitude is shorter in the north, so fewer dots land there."""
    tall = gpd.GeoDataFrame({"n": [4000]}, geometry=[box(0, 0, 10, 80)], crs=4326)
    dots, _ = dots_for(tall, ["n"], per_dot=1)
    share = float((dots.geometry.y < 40).mean())
    assert share == pytest.approx(
        np.sin(np.radians(40)) / np.sin(np.radians(80)), abs=0.03
    )


@pytest.mark.parametrize(
    ("columns", "options", "error", "message"),
    [
        (["sheep"], {}, KeyError, "'sheep' not found"),
        (["name"], {}, ValueError, "needs numbers in the column 'name'"),
        (["cows"], {"per_dot": 0}, ValueError, "per_dot above zero"),
        (["cows"], {"per_dot": 1e9}, ValueError, "no dot to draw"),
        (["pigs"], {"per_dot": 1e9}, ValueError, "no dot to draw"),
    ],
)
def test_what_cannot_be_drawn_is_refused(areas, columns, options, error, message):
    """Each refusal says what is the matter."""
    with pytest.raises(error, match=message):
        dots_for(areas, columns, **options)


def test_a_negative_count_is_refused(areas):
    """There is no such thing as minus three cows."""
    areas["cows"] = [-3, 1]
    with pytest.raises(ValueError, match="zero and above"):
        dots_for(areas, ["cows"])


def test_lines_are_refused():
    """A line has no inside to put a dot in."""
    lines = gpd.GeoDataFrame(
        {"n": [1]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326
    )
    with pytest.raises(TypeError, match="LineString"):
        dots_for(lines, ["n"])


def test_a_sliver_does_not_take_for_ever():
    """Two borders that do not quite meet leave one, a hair wide and a degree long."""
    sliver = Polygon([(0, 0), (1, 1), (1, 1 + 1e-9), (0, 1e-9)])
    areas = gpd.GeoDataFrame(
        {"n": [3, 5]}, geometry=[sliver, box(2, 0, 3, 1)], crs=4326
    )
    dots, _ = dots_for(areas, ["n"], per_dot=1)
    assert len(dots) == 8
    assert int(dots.within(areas.geometry[1]).sum()) == 5


def test_a_state_of_far_islands_gets_its_dots_on_all_of_them():
    """The box around them is nearly empty, and neither is a sliver."""
    islands = MultiPolygon([box(-179, 0, -178.9, 0.1), box(179, 0, 179.1, 0.3)])
    state = gpd.GeoDataFrame({"n": [400]}, geometry=[islands], crs=4326)
    dots, _ = dots_for(state, ["n"], per_dot=1)
    west = int(dots.within(islands.geoms[0]).sum())
    assert dots.geometry.nunique() == 400
    # The eastern one is three times as large.
    assert 70 < west < 130
    assert int(dots.within(islands.geoms[1]).sum()) == 400 - west


def test_a_dot_stands_for_a_round_number_when_nobody_says(areas):
    """Fifteen hundred and thirty animals fit on a map one by one."""
    dots, per_dot = dots_for(areas, ["cows", "pigs"])
    assert (len(dots), per_dot) == (1530, 1.0)
