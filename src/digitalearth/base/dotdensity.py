"""Turning counts per area into dots: one dot for so many people, cows or hectares, placed at random in the area."""

from collections.abc import Sequence
from typing import Any

import numpy as np

__all__ = ["dots_for", "round_step"]

#: Equal-area, so that a dot is as likely to land on one square kilometre as on any other.
_EQUAL_AREA = 6933

#: The share of the box around it that an area has to fill for dots to be placed at random in it.
_HARDLY = 1e-4

#: About how many dots a map gets when the caller does not say what one stands for.
_DOTS_WANTED = 5000


def round_step(total: float, wanted: int = _DOTS_WANTED) -> float:
    """Return a round number for one dot to stand for.

    Args:
        total: The sum of everything counted.
        wanted: About how many dots to draw at most.

    Returns:
        A 1, 2 or 5 followed by zeros, large enough for no more than `wanted` dots. Never less than 1: a dot is no
        part of a person.

    Examples:
        - A million people in at most five thousand dots:
            ```python
            >>> from digitalearth.base.dotdensity import round_step
            >>> round_step(1_000_000)
            200.0
            >>> round_step(1_100_000)
            500.0

            ```
    """
    least = total / wanted
    if least <= 1:
        return 1.0
    power = 10.0 ** np.floor(np.log10(least))
    # Rounded, because 2.0000000000000004 steps is still two.
    steps = (1.0, 2.0, 5.0, 10.0)
    return float(power * next(s for s in steps if round(least / power, 9) <= s))


def _counts(features: Any, column: str, caller: str) -> np.ndarray:
    """Return a column as counts, with a missing one as zero.

    Args:
        features: The areas.
        column: The column.
        caller: The public method, for the messages.

    Returns:
        One number per area.

    Raises:
        KeyError: when the areas have no such column.
        ValueError: when it holds something other than numbers of zero and above.
    """
    if column not in features.columns:
        raise KeyError(
            f"{caller}: column {column!r} not found in the feature attributes"
        )
    try:
        counts = np.asarray(features[column], dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{caller} needs numbers in the column {column!r}") from None
    counts = np.where(np.isnan(counts), 0.0, counts)
    if not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError(
            f"{caller} needs counts of zero and above in the column {column!r}"
        )
    return counts


def _placed(areas: Any, dots: np.ndarray, rng: np.random.Generator) -> list[Any]:
    """Place dots at random in areas.

    A place is drawn in the box around an area until it falls inside. In an area that is hardly there, such as the
    sliver between two borders that do not quite meet, that would take for ever, so its dots all stand in its middle.

    Args:
        areas: The areas, as a GeoSeries.
        dots: How many dots each gets.
        rng: The random numbers.

    Returns:
        The points.
    """
    # An area of several pieces, such as a state of islands, is divided over them first: the box around them all may be
    # nearly empty, and none of them a sliver.
    pieces: list[Any] = []
    counts: list[int] = []
    for area, count in zip(areas, dots):
        held = list(getattr(area, "geoms", [area]))
        sizes = np.array([each.area for each in held])
        whole = sizes.sum()
        shares = sizes / whole if whole > 0 else np.full(len(held), 1 / len(held))
        pieces.extend(held)
        counts.extend(rng.multinomial(count, shares))
    dots = np.array(counts)
    areas = type(areas)(pieces, crs=areas.crs)[dots > 0]
    dots = dots[dots > 0]
    boxes = areas.envelope.area.to_numpy()
    share = np.divide(
        areas.area.to_numpy(), boxes, out=np.zeros(len(boxes)), where=boxes > 0
    )
    thin = share < _HARDLY
    points = [
        point
        for point, count in zip(areas[thin].representative_point(), dots[thin])
        for _ in range(count)
    ]
    if not thin.all():
        held = areas[~thin].sample_points(size=dots[~thin], rng=rng)
        points.extend(held.explode(ignore_index=True))
    return points


def dots_for(
    features: Any,
    columns: Sequence[str],
    *,
    per_dot: float | None = None,
    seed: int = 0,
    caller: str = "dot_density()",
) -> tuple[Any, float]:
    """Place dots at random inside areas, as many as their counts ask for.

    What is left after dividing decides by chance whether the area gets one more dot. So areas too small for a whole
    dot are not all left empty, and the number of dots matches the total on average.

    Args:
        features: Polygons, as a pyramids `FeatureCollection` or a GeoDataFrame.
        columns: The columns of counts. Each gives its own dots.
        per_dot: What one dot stands for. `None` picks a round number that gives at most about 5000 dots.
        seed: Where the random numbers start, so that the same call gives the same map.
        caller: The public method, for the messages.

    Returns:
        `(dots, per_dot)`: the points in the CRS of the areas, with the name of the column each stands for in a column
        `counted`, and what one stands for.

    Raises:
        KeyError: when a column is not there.
        TypeError: when a shape is not a polygon.
        ValueError: when a column does not hold counts, `per_dot` is not above zero, or there is nothing to draw.

    Examples:
        - Three hundred people at a hundred a dot are three dots, all inside the area:
            ```python
            >>> import geopandas as gpd
            >>> from shapely.geometry import box
            >>> from digitalearth.base.dotdensity import dots_for
            >>> town = gpd.GeoDataFrame({"people": [300]}, geometry=[box(5, 52, 5.1, 52.1)], crs=4326)
            >>> dots, per_dot = dots_for(town, ["people"], per_dot=100)
            >>> len(dots), per_dot, bool(dots.within(town.geometry[0]).all())
            (3, 100.0, True)

            ```
    """
    from pyramids.feature import FeatureCollection

    kinds = set(features.geom_type.dropna()) - {"Polygon", "MultiPolygon"}
    if kinds:
        raise TypeError(f"{caller} fills polygons with dots; got {sorted(kinds)}")
    counts = {column: _counts(features, column, caller) for column in columns}
    if per_dot is None:
        per_dot = round_step(sum(float(each.sum()) for each in counts.values()))
    if not np.isfinite(per_dot) or per_dot <= 0:
        raise ValueError(f"{caller} needs per_dot above zero; got {per_dot!r}")
    rng = np.random.default_rng(seed)
    here = ~(features.geometry.isna() | features.geometry.is_empty).to_numpy()
    areas = FeatureCollection(features[here]).to_crs(_EQUAL_AREA)
    points: list[Any] = []
    named: list[str] = []
    for column, each in counts.items():
        share = each[here] / per_dot
        dots = np.floor(share).astype(int)
        dots += rng.random(len(share)) < share - dots
        some = dots > 0
        if not some.any():
            continue
        placed = _placed(areas.geometry[some], dots[some], rng)
        points.extend(placed)
        named.extend([column] * len(placed))
    if not points:
        raise ValueError(
            f"{caller} has no dot to draw: every count is below what one dot stands for ({per_dot:g})"
        )
    drawn = FeatureCollection(
        {"counted": named}, geometry=points, crs=areas.crs
    ).to_crs(features.crs)
    return drawn, float(per_dot)
