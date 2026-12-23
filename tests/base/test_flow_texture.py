"""flow_texture — the grain runs along the flow, whichever way that is."""

import numpy as np
import pytest

from digitalearth.base.flow_texture import flow_texture


def _roughness(image, down, across):
    """Return how much an image changes from a pixel to the one a step away."""
    rows, columns = image.shape
    return np.nanmean(
        np.abs(
            image[down:, max(across, 0) : columns + min(across, 0)]
            - image[: rows - down, max(-across, 0) : columns - max(across, 0)]
        )
    )


@pytest.mark.parametrize(
    "u, v, along, over",
    [
        (1, 0, (0, 1), (1, 0)),
        (0, 1, (1, 0), (0, 1)),
        (1, -1, (1, 1), (1, -1)),
        (1, 1, (1, -1), (1, 1)),
    ],
)
def test_the_grain_runs_along_the_flow(u, v, along, over):
    """East, north, and both diagonals: towards the south-east is down and to the right."""
    image = flow_texture(np.full((60, 60), float(u)), np.full((60, 60), float(v)))
    assert _roughness(image, *along) * 2 < _roughness(image, *over)


def test_missing_cells_stay_missing_and_stop_the_grain():
    """At the size of the finer picture."""
    u = np.ones((20, 20))
    u[5:10, 5:10] = np.nan
    image = flow_texture(u, np.ones((20, 20)), detail=3)
    assert image.shape == (60, 60)
    assert np.isnan(image[15:30, 15:30]).all()
    assert np.isnan(image).sum() == 15 * 15


def test_the_same_seed_gives_the_same_picture():
    """So a figure drawn twice is one figure."""
    u, v = np.random.default_rng(1).normal(size=(2, 15, 15))
    assert np.array_equal(flow_texture(u, v, seed=4), flow_texture(u, v, seed=4))
    assert not np.array_equal(flow_texture(u, v, seed=4), flow_texture(u, v, seed=5))


def test_still_water_is_plain_noise():
    """There is nowhere for a streak to go."""
    still = np.zeros((30, 30))
    assert np.isfinite(flow_texture(still, still)).all()


def test_parts_of_different_shapes_are_refused():
    """Naming both."""
    u, v = np.ones((3, 4)), np.ones((4, 3))
    with pytest.raises(ValueError, match=r"\(3, 4\) and \(4, 3\)"):
        flow_texture(u, v)
