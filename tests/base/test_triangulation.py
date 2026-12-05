"""The engine-neutral polygon-with-holes triangulator (``base/triangulation.py``, CMF-1 / #597).

A city-model surface is a planar polygon that may carry interior rings (an LoD3 façade's window/door openings).
These pin that the triangulation (a) covers a plain surface, (b) carves each hole so the meshed area equals
``exterior − holes``, (c) works in the surface's own plane (a vertical wall, degenerate in XY), and (d) adds no
vertices. Area is the oracle: the summed triangle area must equal the true surface area.
"""

import numpy as np
import pytest

from digitalearth.base.triangulation import triangulate_surface


def _area(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Summed 3-D area of a triangle mesh."""
    return float(
        sum(
            0.5 * np.linalg.norm(np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a]))
            for a, b, c in triangles
        )
    )


_WALL = [(0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3)]  # a vertical 4x3 façade (area 12), degenerate in XY


def test_plain_convex_surface_triangulates_to_two_triangles():
    vertices, triangles = triangulate_surface(_WALL)
    assert len(vertices) == 4
    assert len(triangles) == 2
    assert abs(_area(vertices, triangles) - 12.0) < 1e-9


def test_a_window_hole_is_carved_out():
    window = [(1, 0, 1), (3, 0, 1), (3, 0, 2), (1, 0, 2)]  # a 2x1 opening -> true area 10
    vertices, triangles = triangulate_surface(_WALL, [window])
    assert len(vertices) == 8  # 4 exterior + 4 hole; ear clipping adds none
    assert abs(_area(vertices, triangles) - 10.0) < 1e-9
    assert triangles.max() < len(vertices) and triangles.min() >= 0


def test_two_holes_are_both_carved():
    holes = [
        [(0.5, 0, 1), (1.5, 0, 1), (1.5, 0, 2), (0.5, 0, 2)],
        [(2.5, 0, 1), (3.5, 0, 1), (3.5, 0, 2), (2.5, 0, 2)],
    ]
    vertices, triangles = triangulate_surface(_WALL, holes)
    assert abs(_area(vertices, triangles) - 10.0) < 1e-9  # 12 - 1 - 1


def test_a_hole_in_a_horizontal_slab_is_carved():
    slab = [(0, 0, 0), (4, 0, 0), (4, 6, 0), (0, 6, 0)]
    hole = [(1, 1, 0), (2, 1, 0), (2, 2, 0), (1, 2, 0)]
    vertices, triangles = triangulate_surface(slab, [hole])
    assert abs(_area(vertices, triangles) - 23.0) < 1e-9  # 24 - 1


def test_a_concave_surface_is_triangulated_without_spilling_outside():
    el = [(0, 0, 0), (3, 0, 0), (3, 1, 0), (1, 1, 0), (1, 3, 0), (0, 3, 0)]  # an L, true area 5
    vertices, triangles = triangulate_surface(el)
    assert abs(_area(vertices, triangles) - 5.0) < 1e-9


def test_a_repeated_closing_vertex_is_tolerated():
    vertices, triangles = triangulate_surface([*_WALL, (0, 0, 0)])
    assert len(vertices) == 4
    assert abs(_area(vertices, triangles) - 12.0) < 1e-9


def test_a_tilted_surface_triangulates_in_its_own_plane():
    tilted = [(0, 0, 0), (4, 0, 0), (4, 2, 2), (0, 2, 2)]  # width 4, slant height sqrt(8)
    vertices, triangles = triangulate_surface(tilted)
    assert abs(_area(vertices, triangles) - 4.0 * np.hypot(2, 2)) < 1e-9


def test_fewer_than_three_vertices_triangulates_to_nothing():
    vertices, triangles = triangulate_surface([(0, 0, 0), (1, 0, 0)])
    assert triangles.shape == (0, 3)


def test_a_collinear_exterior_is_rejected():
    """A collinear (degenerate) ring defines no plane, so triangulation raises rather than guess one."""
    with pytest.raises(ValueError, match="collinear"):
        triangulate_surface([(0, 0, 0), (1, 0, 0), (2, 0, 0)])


def test_winding_does_not_matter():
    """A clockwise ring triangulates to the same area as its counter-clockwise reverse."""
    ccw = [(0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3)]
    v_ccw, t_ccw = triangulate_surface(ccw)
    v_cw, t_cw = triangulate_surface(list(reversed(ccw)))
    assert abs(_area(v_ccw, t_ccw) - 12.0) < 1e-9
    assert abs(_area(v_cw, t_cw) - 12.0) < 1e-9
