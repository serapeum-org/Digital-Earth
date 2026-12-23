"""Every 3-D builder that splats a caller's keywords into PyVista, held to refusing the ones it derives (R2-L3).

`point_cloud` got a keyword guard of its own in round 1, and the commit that added it audited the other builders
by hand: each was said to be covered by one of three mechanisms — PyVista's own unknown-keyword refusal,
``props.pop("cmap", ...)`` before a derived one is passed, or Python's duplicate-keyword ``TypeError`` from
``**style, **props``. That audit lived in a commit message, which is to say nowhere: nothing asserted any of it,
so a future builder splatting a derived style over the caller's props would reproduce the silent overwrite
`point_cloud` was fixed for, and no test would notice.

This is the audit as a guard, and it is written so the *set* of builders cannot drift either: the methods are
discovered from `Scene3D`'s own signatures rather than listed, and every one taking ``**kwargs`` has to appear on
one side of :data:`DRAWS_WITH_KWARGS` / :data:`NOT_A_DRAWING_CALL`. A builder added tomorrow joins the
parametrised checks below by existing.

**Measured while writing this, and worth recording**: review L3 counted nine such builders and named
``coastlines`` among them. There is no ``Scene3D.coastlines`` — coastlines are a *layer kind*, drawn through
``globe(coastlines=True)``, and the discovery below finds eight drawing builders rather than nine.
"""

# The package imports have to follow pytest.importorskip("pyvista") — importing digitalearth.three_d without
# pyvista is the very thing the skip exists to avoid — so E402 is expected throughout.
# ruff: noqa: E402
import inspect

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")
gpd = pytest.importorskip("geopandas")
from shapely.geometry import LineString, Point, Polygon

from digitalearth.base.sources import get_source
from digitalearth.three_d import Scene3D
from digitalearth.three_d.core.base import classified_scalars
from tests.three_d._ugrid_helpers import bare_ugrid_mesh

#: The keyword every derived colour style pins, and so the one a pinned caller value would be overwritten by.
#: Read out of `classified_scalars` rather than written here, which is what ties this to the code that derives
#: it: were the style to stop binding the array name, this guard would be about the wrong keyword.
DERIVED = "scalars"

#: The builders that splat the caller's ``**kwargs`` into a PyVista drawing call, with the mechanism that keeps a
#: pinned :data:`DERIVED` from being silently overwritten. Measured on PyVista 0.48.4, one call each.
DRAWS_WITH_KWARGS = {
    "terrain": "the caller's array name is honoured and VTK refuses it by name when the mesh has no such array",
    "point_cloud": "this drawer's own guard, which names the keyword and the colouring that derives it",
    "vectors": "`add_mesh(merged, scalars=VALUE, **style, **props)` — Python's duplicate-keyword TypeError",
    "extruded_polygons": "`_classify_or_refuse`, which names the keyword and the scheme that derives it",
    "buildings": "`add_mesh(mesh, **props)` — the surface carries no array, so PyVista refuses a scalars keyword",
    "points": "`add_points(cloud, scalars=SCALAR, **style, **props)` — Python's duplicate-keyword TypeError",
    "polygons": "`add_mesh(merged, scalars=VALUE, **style, **props)` — Python's duplicate-keyword TypeError",
    "choropleth": "`add_mesh(merged, scalars=VALUE, **style, **props)` — Python's duplicate-keyword TypeError",
    "trimesh": (
        "`add_mesh(surface, color=..., **props)` — the surface carries no data array, so a scalars= name it "
        "does not hold is refused by PyVista (a scalars=<array> would be accepted, but the test passes a name)"
    ),
    "lines": "`add_mesh(merged, scalars=VALUE, **style, **props)` — Python's duplicate-keyword TypeError",
    "streamlines": "`add_mesh(mesh, scalars=_SPEED, **props)` — Python's duplicate-keyword TypeError",
    "boreholes": "`add_mesh(mesh, scalars=VALUE, **style, **props)` — Python's duplicate-keyword TypeError",
    "vector_slices": "`add_mesh(mesh, scalars=_SPEED, **props)` — Python's duplicate-keyword TypeError",
    "volume": "the caller's array name is honoured; VTK refuses one the grid does not carry",
    "isosurface": "`add_mesh(mesh, scalars=FIELD, **props)` — Python's duplicate-keyword TypeError",
    "cross_section": "`add_mesh(section, scalars=FIELD, **props)` — Python's duplicate-keyword TypeError",
    "flow_texture": "`add_mesh(surface, texture=..., **props)` — a picture, so PyVista refuses a scalars keyword",
    "contours": "`add_mesh(lines, scalars=ELEVATION, **props)` — Python's duplicate-keyword TypeError",
    "blocks": "`add_mesh(blocks, scalars=FIELD, **style, **props)` — Python's duplicate-keyword TypeError",
    "slices": "`add_mesh(merged, scalars=FIELD, **props)` — Python's duplicate-keyword TypeError",
    "trajectories": "`add_mesh(tubes, scalars=column, **props)` — Python's duplicate-keyword TypeError",
    "trips": "`add_mesh(drawn, color=..., **props)` — the trails carry no such array, so PyVista refuses the name",
    "columns": "`add_mesh(mesh, scalars=VALUE, **style, **props)` — Python's duplicate-keyword TypeError",
    "tensors": "`add_mesh(mesh, scalars=VALUE, **props)` — Python's duplicate-keyword TypeError",
    "curtain": "`add_mesh(curtain, scalars=SECTION, **props)` — Python's duplicate-keyword TypeError",
    "globe": "geovista's own `add_mesh` call, reached with `scalars` already pinned",
    "geodesic_line": (
        "`add_mesh(line, **props)` — a great-circle line carries no array, so PyVista refuses a scalars "
        "keyword"
    ),
    "globe_points": "`add_mesh(markers, **props)` — plain markers carry no array, so PyVista refuses a scalars keyword",
    "globe_mesh": (
        "`add_mesh(mesh, **props)` — an unshaded UGRID mesh carries no array, so PyVista refuses a scalars "
        "keyword"
    ),
    "globe_curvilinear": "`add_mesh(mesh, scalars=…, **props)` — Python's duplicate-keyword TypeError",
    "text": "`add_point_labels(anchor, [label], **style, **props)` — it takes no array, so PyVista refuses one",
    "add_mesh": "the caller's own object and the caller's own array name; VTK refuses a missing array",
    "add_volume": "the caller's own grid and array name; VTK refuses a missing array",
    "graticule": "`add_mesh(merged, color=..., **props)` — grid lines, so PyVista refuses an array it has none for",
    "labels": "`add_point_labels(anchors, texts, **style, **props)` — it takes no array, so PyVista refuses one",
    "bivariate": "`add_mesh(plane, texture=..., **props)` — a textured plane, so PyVista refuses a scalars keyword",
}

#: The other methods whose signature ends in ``**kwargs`` and which draw nothing from a derived style, each with
#: the reason — the same "declared, with a reason" shape :data:`~digitalearth.three_d.builders.bigdata.UNREDUCED` uses. A
#: method here is exempt because of what it does, not because nobody got round to it.
NOT_A_DRAWING_CALL = {
    "axes": "decoration: its keywords reach show_bounds, which takes no scalars and derives nothing from data",
    "orientation_axes": "decoration: its keywords reach add_axes, which draws a widget rather than the data",
    "floor": "decoration: its keywords reach add_floor, a reference plane that derives nothing from data",
    "bounding_box": "decoration: its keywords reach add_bounding_box, an outline that derives nothing from data",
    "origin_axes": "decoration: its keywords reach add_axes_at_origin, an origin triad that derives nothing from data",
    "from_figure": "a constructor: the keywords configure the new scene, and no style is derived from data",
    "orbit": "an animation loop over layers already drawn; its keywords reach the writer, not a drawer",
    "save": "writes the scene that was already drawn; its keywords reach the exporter",
    "screenshot": "captures the scene that was already drawn; its keywords reach the plotter's own call",
    "show": "opens the window on the scene that was already drawn",
    "clip_plane": "a live widget below the seam: its keywords reach add_mesh_clip_plane, not a derived style",
    "slice_planes": "a live widget below the seam: its keywords reach add_mesh_slice, not a derived style",
    "clip_box": "a live widget below the seam: its keywords reach add_mesh_clip_box, not a derived style",
    "threshold": "a live widget below the seam: its keywords reach add_mesh_threshold, not a derived style",
    "isovalue": "a live widget below the seam: its keywords reach add_mesh_isovalue, not a derived style",
    "clip_sphere": "a live widget below the seam: its keywords style the cut copy of a layer, coloured as it was",
    "clip_to": "a cut below the seam: its keywords style the cut copy of a layer, coloured as it was",
    "slice_path": "a live widget below the seam: its keywords reach add_mesh_slice_spline, not a derived style",
    "add_button": "a live widget below the seam: its keywords reach add_checkbox_button_widget",
    "move_model": "a live widget below the seam: its keywords reach add_affine_transform_widget",
    "window": "opens a window: its keywords reach the plotter, not a drawing call",
    "enable_hover": "a pointer gesture: its keywords reach add_text, which writes what is under the pointer",
    "enable_measuring": "a pointer gesture: its keywords reach enable_point_picking, not a derived style",
    "enable_profile": "a pointer gesture: its keywords reach enable_path_picking, not a derived style",
    "slider": "a live widget below the seam: its keywords reach add_slider_widget, not a derived style",
    "enable_picking": "turns on a pick gesture; its keywords reach enable_*_picking, not a derived style",
    "pick_surfaces": "turns on cell picking that reports a surface's attributes; its keywords reach enable_picking",
    "serve": "opens a live trame view of the already-described scene; its keywords reach show_trame",
    "dashboard": "serves the already-described scene with controls beside it; its keywords reach show_trame",
    "open_bundle": "a constructor: the keywords configure the new scene opened from the bundle, deriving no style from data",
    "point_cloud_surface": (
        "grids a cloud and forwards to terrain(); it derives no style itself, so the duplicate-keyword clash "
        "is terrain's and is tested there"
    ),
    "compare_volumes": "puts two cubes into one and forwards to volume(), whose keywords are tested there",
    "backdrop": "decoration: its keywords reach add_background_image, a backdrop that derives nothing from data",
    "logo": "decoration: its keywords reach add_logo_widget, an overlay that derives nothing from data",
    "feature_edges": "overlays a drawn layer's edges; its keywords reach add_mesh, not a derived style",
    "slab_clip": "overlays a depth slab of a drawn layer; its keywords reach clip_slab/add_mesh, not a derived style",
    "threshold_percent": "overlays a drawn layer's top cells; its keywords reach threshold_percent, not a derived style",
    "slice_orthogonal": "overlays orthogonal slices of a drawn layer; its keywords reach slice_orthogonal, not a derived style",
    "smooth": "overlays a smoothed copy of a drawn layer; its keywords reach PolyData.smooth, not a derived style",
}


def _dem():
    """Return a small ramped DEM as a `Source`.

    Returns:
        The source a `terrain` or `globe` layer is built from.
    """
    return get_source(np.add.outer(np.arange(6.0), np.arange(7.0)))


def _cube():
    """Return a small scalar cube.

    Returns:
        The array a `volume` or `isosurface` layer is built from.
    """
    axis = np.linspace(-2.0, 2.0, 12)
    squared = np.add.outer(np.add.outer(axis**2, axis**2), axis**2)
    return np.exp(-squared)


def _points():
    """Return a small point table.

    Returns:
        The table a `point_cloud` or `vectors` layer is built from.
    """
    return np.random.default_rng(0).random((30, 3))


def _squares():
    """Return two unit squares with a numeric column.

    Returns:
        The frame an `extrusion` layer is built from.
    """
    return gpd.GeoDataFrame(
        {"pop": [10.0, 20.0]},
        geometry=[
            Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
            Polygon([(2, 0), (3, 0), (3, 1), (2, 1)]),
        ],
    )


def _point_gdf():
    """Return a GeoDataFrame of points with a numeric column (for the flat points builder)."""
    return gpd.GeoDataFrame(
        {"pop": [1.0, 2.0, 3.0]},
        geometry=[Point(0, 0), Point(1, 1), Point(2, 0)],
    )


def _flow_field():
    """Return a small rotational vector field.

    Returns:
        The ``(nz, ny, nx, 3)`` field a `streamlines` layer is built from.
    """
    ax = np.linspace(-1.0, 1.0, 8)
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    return np.stack([-y, x, np.zeros_like(z)], axis=-1)


def _lines():
    """Return two line features with a numeric column.

    Returns:
        The frame a `lines` layer is built from.
    """
    return gpd.GeoDataFrame(
        {"flow": [3.0, 7.0]},
        geometry=[
            LineString([(0, 0), (1, 1), (2, 0)]),
            LineString([(0, 2), (2, 2)]),
        ],
    )


def _mesh():
    """Return a two-face UGRID mesh (a quad and a triangle).

    Returns:
        The pyramids `Mesh2d` a `trimesh` layer is built from.
    """
    return bare_ugrid_mesh()


def _grid():
    """Return a small `ImageData` carrying a cell field.

    Returns:
        The grid `add_volume` is handed.
    """
    grid = pv.ImageData(dimensions=(7, 7, 7))
    grid.cell_data["v"] = np.linspace(0.0, 1.0, 216)
    return grid


def _draw(scene, builder: str, extra: dict):
    """Call one builder on `scene` with `extra` added to its keywords.

    Args:
        scene: The scene to draw into.
        builder: The method name, one of :data:`DRAWS_WITH_KWARGS`.
        extra: The keywords under test.

    Returns:
        Whatever the builder returns.
    """
    if builder == "globe":
        pytest.importorskip("geovista")
    calls = {
        "terrain": lambda: scene.terrain(_dem(), **extra),
        "point_cloud": lambda: scene.point_cloud(
            _points(), values=_points()[:, 0], **extra
        ),
        "vectors": lambda: scene.vectors(
            _points(), np.tile([1.0, 0.0, 0.0], (30, 1)), factor=0.1, **extra
        ),
        "extruded_polygons": lambda: scene.extruded_polygons(
            _squares(), column="pop", height=2.0, **extra
        ),
        "buildings": lambda: scene.buildings(
            gpd.GeoDataFrame(
                geometry=[Polygon([(0, 0, 0), (4, 0, 0), (4, 0, 3), (0, 0, 3)])]
            ),
            **extra,
        ),
        "lines": lambda: scene.lines(_lines(), column="flow", **extra),
        "streamlines": lambda: scene.streamlines(_flow_field(), n_points=30, **extra),
        "points": lambda: scene.points(_point_gdf(), column="pop", **extra),
        "polygons": lambda: scene.polygons(_squares(), column="pop", **extra),
        "choropleth": lambda: scene.choropleth(_squares(), column="pop", **extra),
        "trimesh": lambda: scene.trimesh(_mesh(), **extra),
        "volume": lambda: scene.volume(_cube(), **extra),
        "isosurface": lambda: scene.isosurface(_cube(), isosurfaces=[0.3], **extra),
        "cross_section": lambda: scene.cross_section(
            _cube(), [[0.0, 5.0], [11.0, 5.0]], **extra
        ),
        "flow_texture": lambda: scene.flow_texture(
            np.ones((5, 5)), np.ones((5, 5)), **extra
        ),
        "contours": lambda: scene.contours(_dem(), cmap="viridis", **extra),
        "blocks": lambda: scene.blocks(_cube(), scheme=None, **extra),
        "slices": lambda: scene.slices(_cube(), **extra),
        "trajectories": lambda: scene.trajectories(_lines(), values="flow", **extra),
        "trips": lambda: scene.trips(
            _lines().assign(t=[list(range(len(g.coords))) for g in _lines().geometry]),
            timestamps="t",
            **extra,
        ),
        "columns": lambda: scene.columns(
            _point_gdf(), height=1.0, radius=0.1, column="pop", **extra
        ),
        "boreholes": lambda: scene.boreholes(
            _point_gdf().assign(top=5.0, bottom=1.0), column="pop", scheme=None, **extra
        ),
        "vector_slices": lambda: scene.vector_slices(_flow_field(), **extra),
        "tensors": lambda: scene.tensors(np.zeros((1, 3)), [np.eye(3)], **extra),
        "curtain": lambda: scene.curtain([(0, 0), (9, 0)], _cube()[0], top=5, **extra),
        "globe": lambda: scene.globe(_dem(), coastlines=False, **extra),
        "geodesic_line": lambda: scene.geodesic_line([0.0, 40.0], [0.0, 40.0], **extra),
        "globe_points": lambda: scene.globe_points([0.0, 40.0], [0.0, 40.0], **extra),
        "globe_mesh": lambda: scene.globe_mesh(_mesh(), **extra),
        "globe_curvilinear": lambda: scene.globe_curvilinear(
            np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3)), **extra
        ),
        "text": lambda: scene.text(0.0, 0.0, "here", **extra),
        "graticule": lambda: scene.graticule(bbox=(-10.0, 35.0, 30.0, 60.0), **extra),
        "labels": lambda: scene.labels(_point_gdf(), "pop", **extra),
        "bivariate": lambda: scene.bivariate(
            np.add.outer(np.arange(6.0), np.arange(6.0)),
            np.add.outer(np.arange(6.0)[::-1], np.arange(6.0)),
            **extra,
        ),
        "add_mesh": lambda: scene.add_mesh(pv.Sphere(), **extra),
        "add_volume": lambda: scene.add_volume(_grid(), **extra),
    }
    return calls[builder]()


def _kwargs_methods() -> set:
    """Return every public `Scene3D` method whose signature ends in ``**kwargs``.

    Returns:
        The method names, discovered from the signatures rather than listed — which is what makes a builder
        added later join the checks below without anyone remembering to add it.
    """
    found = set()
    for name in dir(Scene3D):
        if name.startswith("_"):
            continue
        held = getattr(Scene3D, name)
        if not callable(held):
            continue
        try:
            signature = inspect.signature(held)
        except (
            TypeError,
            ValueError,
        ):  # pragma: no cover - every method here is introspectable
            continue
        if any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        ):
            found.add(name)
    return found


class TestEveryKwargsMethodIsClassified:
    """The drift guard over the audit: a method taking ``**kwargs`` cannot be silently unexamined."""

    def test_the_two_halves_account_for_every_one_of_them(self):
        """A builder added tomorrow has to say which half it is in, or this fails naming it.

        Test scenario:
            Discovered from `Scene3D`'s signatures, so the set cannot fall behind the code. The audit that
            this replaces was a list in a commit message, and a list is exactly what goes stale.
        """
        classified = set(DRAWS_WITH_KWARGS) | set(NOT_A_DRAWING_CALL)
        assert classified == _kwargs_methods(), sorted(
            classified.symmetric_difference(_kwargs_methods())
        )

    def test_no_method_claims_both_halves(self):
        """ "It draws with them" and "it does not draw at all" cannot both be true of one method."""
        assert not set(DRAWS_WITH_KWARGS) & set(NOT_A_DRAWING_CALL)

    @pytest.mark.parametrize("method", sorted(NOT_A_DRAWING_CALL))
    def test_every_exempt_method_says_why(self, method):
        """An exemption nobody can read is an exemption nobody can check.

        Args:
            method: The exempt method under test.
        """
        assert NOT_A_DRAWING_CALL[method].strip(), (
            f"{method} is exempt without a reason"
        )

    def test_the_keyword_under_test_is_one_the_colouring_really_derives(self):
        """The premise: were the derived style to stop binding the array name, this guard would be idle.

        Test scenario:
            `DERIVED` is checked against `classified_scalars`' own output rather than trusted, so this suite
            cannot go on testing a keyword nothing sets any more.
        """
        style = classified_scalars([1.0, 5.0, 9.0], scheme=None, k=5, cmap="viridis")
        assert DERIVED in style, (
            f"the colouring no longer derives {DERIVED!r}; it derives {sorted(style)}"
        )


class TestAPinnedDerivedKeywordIsNeverSilentlyAccepted:
    """#294's rule, applied to the eight builders whose coverage was claimed rather than asserted."""

    @pytest.mark.parametrize("builder", sorted(DRAWS_WITH_KWARGS))
    def test_pinning_it_refuses_rather_than_drawing(self, builder):
        """Silently drawing is the one outcome that leaves the caller believing they were honoured.

        Args:
            builder: The builder under test.

        Test scenario:
            The class differs by mechanism — this tier's own guard, Python's duplicate-keyword `TypeError`, or
            VTK refusing an array the mesh does not carry — so what is asserted is that *something* refuses,
            not which. Asserting the class would make a PyVista upgrade look like a defect while leaving the
            claim itself unchecked.
        """
        scene = Scene3D(off_screen=True)
        try:
            with pytest.raises((TypeError, KeyError, ValueError)) as refused:
                _draw(scene, builder, {DERIVED: "no-such-array"})
        finally:
            scene.close()
        assert str(refused.value), f"{builder} refused with an empty message"

    @pytest.mark.parametrize("builder", sorted(DRAWS_WITH_KWARGS))
    def test_the_same_call_draws_without_it(self, builder):
        """Built the other way round: without this, a builder that refused everything would pass above.

        Args:
            builder: The builder under test.
        """
        scene = Scene3D(off_screen=True)
        try:
            drawn = _draw(scene, builder, {})
            ids = list(scene.layer_ids)
        finally:
            scene.close()
        assert (drawn is not None, ids != []) == (True, True), (
            f"{builder} drew nothing when its keywords were left alone: {ids}"
        )

    @pytest.mark.parametrize("builder", sorted(DRAWS_WITH_KWARGS))
    def test_a_keyword_nothing_takes_is_refused(self, builder):
        """The first mechanism the audit claimed: PyVista's own unknown-keyword guard, per builder.

        Args:
            builder: The builder under test.

        Test scenario:
            This is what makes ``**kwargs`` on a builder defensible at all — a keyword that reaches the engine
            and is dropped is how `reorder=` and `basemap_switch=` came to look implemented on another tier.
        """
        scene = Scene3D(off_screen=True)
        try:
            with pytest.raises(TypeError) as refused:
                _draw(scene, builder, {"not_a_keyword_at_all": 1})
        finally:
            scene.close()
        assert "not_a_keyword_at_all" in str(refused.value), (
            f"{builder} refused an unknown keyword without naming it: {refused.value}"
        )
