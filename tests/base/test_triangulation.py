"""The engine-neutral polygon-with-holes triangulator (``base/triangulation.py``, CMF-1 / #597).

A city-model surface is a planar polygon that may carry interior rings (an LoD3 façade's window/door openings).
These pin that the triangulation (a) covers a plain surface, (b) carves each hole so the meshed area equals
``exterior − holes``, (c) works in the surface's own plane (a vertical wall, degenerate in XY), and (d) adds no
vertices. Area is the oracle: the summed triangle area must equal the true surface area.
"""

import numpy as np
import pytest

import digitalearth.base.triangulation as tri
from digitalearth.base.triangulation import triangulate_surface


def _area(vertices: np.ndarray, triangles: np.ndarray) -> float:
    """Summed 3-D area of a triangle mesh."""
    return float(
        sum(
            0.5
            * np.linalg.norm(
                np.cross(vertices[b] - vertices[a], vertices[c] - vertices[a])
            )
            for a, b, c in triangles
        )
    )


_WALL = [
    (0, 0, 0),
    (4, 0, 0),
    (4, 0, 3),
    (0, 0, 3),
]  # a vertical 4x3 façade (area 12), degenerate in XY


def test_plain_convex_surface_triangulates_to_two_triangles():
    vertices, triangles = triangulate_surface(_WALL)
    assert len(vertices) == 4
    assert len(triangles) == 2
    assert abs(_area(vertices, triangles) - 12.0) < 1e-9


def test_a_window_hole_is_carved_out():
    window = [
        (1, 0, 1),
        (3, 0, 1),
        (3, 0, 2),
        (1, 0, 2),
    ]  # a 2x1 opening -> true area 10
    vertices, triangles = triangulate_surface(_WALL, [window])
    assert len(vertices) == 8  # 4 exterior + 4 hole; ear clipping adds none
    assert abs(_area(vertices, triangles) - 10.0) < 1e-9
    assert triangles.max() < len(vertices)
    assert triangles.min() >= 0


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
    el = [
        (0, 0, 0),
        (3, 0, 0),
        (3, 1, 0),
        (1, 1, 0),
        (1, 3, 0),
        (0, 3, 0),
    ]  # an L, true area 5
    vertices, triangles = triangulate_surface(el)
    assert abs(_area(vertices, triangles) - 5.0) < 1e-9


def test_a_repeated_closing_vertex_is_tolerated():
    vertices, triangles = triangulate_surface([*_WALL, (0, 0, 0)])
    assert len(vertices) == 4
    assert abs(_area(vertices, triangles) - 12.0) < 1e-9


def test_a_tilted_surface_triangulates_in_its_own_plane():
    tilted = [
        (0, 0, 0),
        (4, 0, 0),
        (4, 2, 2),
        (0, 2, 2),
    ]  # width 4, slant height sqrt(8)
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


def test_three_holes_are_all_carved():
    """A façade with three windows carves all three (multi-hole bridging), not just the first."""
    wall = [(0, 0, 0), (6, 0, 0), (6, 0, 2), (0, 0, 2)]  # area 12
    holes = [
        [(1, 0, 0.5), (1.5, 0, 0.5), (1.5, 0, 1.5), (1, 0, 1.5)],
        [(2.5, 0, 0.5), (3, 0, 0.5), (3, 0, 1.5), (2.5, 0, 1.5)],
        [(4, 0, 0.5), (4.5, 0, 0.5), (4.5, 0, 1.5), (4, 0, 1.5)],
    ]
    vertices, triangles = triangulate_surface(wall, holes)
    assert abs(_area(vertices, triangles) - 10.5) < 1e-9  # 12 - 3 * (0.5 * 1)


def test_a_building_scale_geographic_surface_carves_its_hole():
    """A building-scale lon/lat surface (features ~0.001°, the web tier triangulates in raw degrees) carves fully.

    Sub-metre features in raw degrees can lose a triangle to float precision (documented); at building scale —
    and always in a projected CRS, where city models normally live — the carve is exact (review Q2).
    """
    wall = [
        (4.0, 52.0, 0.0),
        (4.001, 52.0, 0.0),
        (4.001, 52.0, 10.0),
        (4.0, 52.0, 10.0),
    ]  # 0.001 x 10
    hole = [
        [
            (4.0003, 52.0, 3.0),
            (4.0007, 52.0, 3.0),
            (4.0007, 52.0, 6.0),
            (4.0003, 52.0, 6.0),
        ]
    ]  # 0.0004 x 3
    vertices, triangles = triangulate_surface(wall, hole)
    assert len(triangles) == 8  # a holed quad -> 8 triangles, none dropped
    assert (
        abs(_area(vertices, triangles) - (0.001 * 10 - 0.0004 * 3)) < 1e-9
    )  # 0.01 - 0.0012 = 0.0088


# --- white-box coverage of the ear-clipper's internal branches (defensive / degenerate paths the public
# area-oracle tests above cannot steer into) -------------------------------------------------------------


def test_in_triangle_rejects_a_point_coincident_with_a_corner():
    """A candidate vertex sitting on a triangle corner is not 'inside' it, so an ear with a repeated bridge
    vertex (holes splice one in) is not falsely rejected as containing a point."""
    a = np.array([0.0, 0.0])
    b = np.array([1.0, 0.0])
    c = np.array([0.0, 1.0])
    assert tri._in_triangle(a, a, b, c) is False  # coincident with corner a
    assert tri._in_triangle(np.array([0.2, 0.2]), a, b, c) is True  # genuinely inside


def test_ear_clip_reverses_a_clockwise_loop():
    """``_ear_clip`` normalises a clockwise loop (negative signed area) to counter-clockwise before clipping,
    so it still triangulates the quad rather than clipping reflex 'ears'."""
    # A unit square listed clockwise -> negative signed area -> the reverse branch fires.
    xy = np.array([[0.0, 0.0], [0.0, 1.0], [1.0, 1.0], [1.0, 0.0]])
    triangles = tri._ear_clip([0, 1, 2, 3], xy)
    assert len(triangles) == 2  # a quad -> two triangles, none dropped


def test_ear_clip_makes_progress_through_a_collinear_dead_end():
    """When no convex ear exists (a fully collinear loop), the clipper force-clips one vertex per pass so it
    terminates instead of spinning on the guard — the numerical-dead-end fallback."""
    # Five collinear points: every vertex is collinear, so the normal ear test never clips.
    xy = np.array([[0.0, 0.0], [1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    triangles = tri._ear_clip([0, 1, 2, 3, 4], xy)
    assert len(triangles) == 3  # n - 2 triangles emitted, loop fully consumed


def test_bridge_holes_reverses_a_ccw_hole_and_skips_an_unbridgeable_one(monkeypatch):
    """A hole wound CCW relative to the CCW exterior is reversed before bridging; and when no valid bridge
    exists the hole is left uncarved rather than corrupting the merged loop."""
    xy = np.array(
        [
            [0.0, 0.0],
            [4.0, 0.0],
            [4.0, 4.0],
            [0.0, 4.0],  # exterior
            [1.0, 1.0],
            [2.0, 1.0],
            [2.0, 2.0],
            [1.0, 2.0],  # a CCW hole (positive signed area)
        ]
    )
    monkeypatch.setattr(tri, "_best_bridge", lambda *a, **k: None)
    loop = tri._bridge_holes([0, 1, 2, 3], [[4, 5, 6, 7]], xy)
    assert loop == [
        0,
        1,
        2,
        3,
    ]  # CCW hole reversed, no bridge found -> exterior unchanged
    # A hole already wound clockwise skips the reverse branch and is likewise left uncarved.
    loop_cw = tri._bridge_holes([0, 1, 2, 3], [[7, 6, 5, 4]], xy)
    assert loop_cw == [0, 1, 2, 3]
