"""The 3-D renderer seam: a scene described as a figure, and drawn from it (DE-23a + U-1, #295).

The tier drew straight into a PyVista plotter and kept `(mesh, actor)` pairs in a list, so a scene could be
drawn and then only looked at: no layer had an id, a kind, a source or a style once the call returned. These
cover what replaces that — a `FigureSpec` every builder writes into, a renderer that draws from it, layers
addressed by id, a camera as a value, and the tier's capability declaration.
"""

import json
from contextlib import nullcontext

import numpy as np
import pytest

pv = pytest.importorskip("pyvista")

from digitalearth.base.capabilities import Capabilities  # noqa: E402
from digitalearth.base.sources import get_source  # noqa: E402
from digitalearth.base.spec import Camera, FigureSpec, LayerSpec  # noqa: E402
from digitalearth.three_d import Scene3D  # noqa: E402
from digitalearth.three_d.capabilities import CAPABILITIES  # noqa: E402
from digitalearth.three_d.core.layer import resolved, stored_props  # noqa: E402
from digitalearth.three_d.render.renderer import drawer_for  # noqa: E402

DEM_PATH = "examples/data/acc4000.tif"


def _dem() -> np.ndarray:
    """Return a small ramped elevation grid.

    Returns:
        The elevation array.
    """
    return np.add.outer(np.linspace(0.0, 1.0, 6), np.linspace(0.0, 2.0, 8))


@pytest.fixture
def scene():
    """Yield an off-screen scene, closed on the way out.

    Yields:
        The scene.
    """
    built = Scene3D(off_screen=True)
    yield built
    built.close()


class TestTheDescription:
    """Every builder writes a layer into the scene's figure."""

    def test_a_builder_describes_what_it_drew(self, scene):
        """The layer carries its kind, its source and the keywords it was given.

        Args:
            scene: The scene under test.

        Test scenario:
            Before the seam, `scene.terrain(dem, cmap="terrain")` left a mesh and an actor and nothing else —
            the kind, the source and the colormap were gone the moment PyVista had the geometry.
        """
        scene.terrain(get_source(_dem()), cmap="magma")
        layer = scene.figure_spec.layers.get("terrain-1")
        assert (layer.kind, layer.symbology.props["cmap"]) == ("terrain", "magma"), (
            layer.to_dict()
        )

    def test_the_source_is_named_by_the_layer(self, scene):
        """A layer's source is in the figure's sources, under the layer's own id."""
        scene.terrain(get_source(_dem()))
        figure = scene.figure_spec
        assert figure.layers.get("terrain-1").source_id in figure.sources, (
            figure.sources
        )

    def test_a_named_layer_keeps_its_name(self, scene):
        """`name=` is the id the layer is addressed by, as it is on the web tier."""
        scene.terrain(get_source(_dem()), name="relief")
        assert scene.layer_ids == ["relief"], scene.layer_ids

    def test_layers_are_numbered_by_kind(self, scene):
        """Unnamed layers get readable ids rather than positions."""
        scene.terrain(get_source(_dem()))
        scene.point_cloud(np.array([[0.0, 0.0, 1.0], [1.0, 1.0, 2.0]]))
        assert scene.layer_ids == ["terrain-1", "point_cloud-1"], scene.layer_ids

    def test_a_skipped_layer_is_not_described(self, scene):
        """A raster with nothing to draw leaves no layer behind, so the description lists what is there."""
        assert scene.terrain(get_source(np.full((4, 4), np.nan))) is None, "skipped"
        assert scene.layer_ids == [], scene.layer_ids

    def test_every_builder_writes_its_kind(self, scene):
        """The kinds the tier declares are the kinds its builders record.

        Test scenario:
            One layer per builder that needs no optional dependency, checked against the declaration so a
            builder and its capability row cannot drift apart.
        """
        scene.terrain(get_source(_dem()))
        scene.point_cloud(np.array([[0.0, 0.0, 1.0]]))
        scene.volume(np.random.default_rng(3).random((6, 6, 6)))
        scene.isosurface(np.random.default_rng(3).random((6, 6, 6)), isosurfaces=[0.5])
        scene.vectors(np.zeros((2, 3)), np.ones((2, 3)))
        kinds = {scene.figure_spec.layers.get(name).kind for name in scene.layer_ids}
        assert kinds <= CAPABILITIES.kinds, f"undeclared kinds drawn: {kinds}"

    def test_every_kind_the_tier_has_a_drawer_for_is_declared(self):
        """The builders above need no optional dependency; the tier draws more kinds than they cover.

        Test scenario:
            The check above exercises five builders, and `globe` and `extruded_polygons` are not among them
            — which is exactly where the hole was: `globe(data)` records a `coastlines` layer by default,
            of a kind the declaration did not list and its `absent` said could not exist (review M6).
            Reading the drawer table covers every kind without needing geovista installed to do it.
        """
        from digitalearth.three_d.render.renderer import DRAWN_KINDS, drawer_for

        undeclared = sorted(set(DRAWN_KINDS) - CAPABILITIES.kinds)
        assert undeclared == [], f"the tier draws {undeclared} without declaring them"
        unresolved = []
        for kind in DRAWN_KINDS:
            try:
                drawer_for(kind)
            except KeyError:
                unresolved.append(kind)
        assert unresolved == [], f"{unresolved} are declared drawable with no drawer"


class TestDrawingFromTheDescription:
    """A figure is what the renderer draws, so it can be stored and drawn again."""

    def test_a_figure_drawn_by_another_scene_has_the_same_layers(self, scene):
        """The description is enough to rebuild the scene, without the objects being copied."""
        scene.terrain(get_source(_dem()), cmap="terrain")
        again = Scene3D.from_figure(scene.figure_spec, off_screen=True)
        try:
            assert again.layer_ids == ["terrain-1"], again.layer_ids
            assert (
                again.mesh_of("terrain-1").n_points
                == scene.mesh_of("terrain-1").n_points
            ), "the redrawn mesh must be the same surface"
        finally:
            again.close()

    def test_a_figure_survives_json_when_the_data_has_a_path(self):
        """`FigureSpec.from_dict(scene.figure_spec.to_dict())` renders the same picture.

        Test scenario:
            The round trip the seam exists for. The data is given as a path, since a reference into this
            process's memory is deliberately not storable (#285).
        """
        first = Scene3D(off_screen=True, window_size=(200, 150))
        try:
            first.terrain(DEM_PATH, cmap="terrain")
            stored = first.figure_spec.to_dict()
            before = first.screenshot()
        finally:
            first.close()
        second = Scene3D.from_figure(
            FigureSpec.from_dict(stored), off_screen=True, window_size=(200, 150)
        )
        try:
            after = second.screenshot()
        finally:
            second.close()
        assert pv.compare_images(before, after) < 100.0, "the redrawn figure differs"

    def test_a_kind_the_tier_cannot_draw_is_refused_by_name(self, scene):
        """A figure written for another backend names what it wanted drawn."""
        with pytest.raises(KeyError, match="does not draw 'hexbin'"):
            drawer_for("hexbin")

    def test_the_renderer_holds_what_it_drew(self, scene):
        """A layer id reaches the mesh and the actor behind it."""
        scene.terrain(get_source(_dem()))
        assert scene.actor_of("terrain-1") is scene.renderer.drawn["terrain-1"][1], (
            "actor_of must hand back what the renderer drew"
        )

    def test_an_unknown_layer_id_is_refused(self, scene):
        """The message names the ids that are there."""
        with pytest.raises(KeyError, match="no layer 'nope' in this scene"):
            scene.mesh_of("nope")


class TestAddressingLayers:
    """Remove, hide and reorder, by id, reflected in the description."""

    def test_a_layer_is_removed_by_id(self, scene):
        """The layer leaves the figure and the plotter together."""
        scene.terrain(get_source(_dem()))
        scene.remove_layer("terrain-1")
        assert (scene.layer_ids, len(scene.layers)) == ([], 0), scene.layer_ids

    def test_removing_a_layer_forgets_its_source(self, scene):
        """A removed layer's data is not kept in the figure it is no longer part of."""
        scene.terrain(get_source(_dem()))
        scene.remove_layer("terrain-1")
        assert dict(scene.figure_spec.sources) == {}, scene.figure_spec.sources

    def test_an_unknown_layer_cannot_be_removed(self, scene):
        """The refusal names the layers that are there."""
        with pytest.raises(KeyError, match="no layer 'nope' in this scene"):
            scene.remove_layer("nope")

    def test_move_layer_refuses_an_unknown_id_the_way_get_layer_does(self, scene):
        """Every layer-management call on this tier names the scene, not whichever structure noticed.

        Args:
            scene: The scene under test.

        Test scenario:
            `move_layer` left the question to `LayerTree.move`, whose refusal names *the tree* — "no layer
            'nope' in this tree; layers are [...]" — while `get_layer`, `set_visible`, `remove_layer` and
            `replace_layer` all name *the scene*. Two spellings of one refusal, decided by which structure
            happened to notice first; the static and interactive tiers settled the same third of this
            (review R2-N6). The two messages come from different calls on different code paths, so comparing
            them is a real assertion rather than a tautology — and it would still hold if the wording changed.
        """
        scene.terrain(get_source(_dem()))
        with pytest.raises(KeyError) as from_get:
            scene.get_layer("nope")
        with pytest.raises(KeyError) as from_move:
            scene.move_layer("nope", 0)
        assert str(from_move.value) == str(from_get.value), (
            f"move_layer said {from_move.value} where get_layer said {from_get.value}"
        )

    def test_the_unknown_id_refusal_names_the_scene_rather_than_the_tree(self, scene):
        """Built the other way round: the shared wording has to be the facade's, not `LayerTree`'s.

        Args:
            scene: The scene under test.

        Test scenario:
            Comparing the two messages alone would also pass if both came from the tree. This pins which of
            the two voices they agree in.
        """
        scene.terrain(get_source(_dem()))
        with pytest.raises(KeyError) as refused:
            scene.move_layer("nope", 0)
        assert "in this scene" in str(refused.value), (
            f"move_layer refused in the tree's words: {refused.value}"
        )

    def test_a_layer_is_hidden_and_shown_by_id(self, scene):
        """Visibility is recorded on the layer and applied to its actor."""
        scene.terrain(get_source(_dem()))
        scene.set_visible("terrain-1", False)
        hidden = bool(scene.actor_of("terrain-1").visibility)
        scene.set_visible("terrain-1", True)
        assert (hidden, bool(scene.actor_of("terrain-1").visibility)) == (
            False,
            True,
        ), "the actor must follow the description"

    def test_a_hidden_layer_stays_in_the_description(self, scene):
        """A hidden layer is still there, which is what lets a viewer switch it back on."""
        scene.terrain(get_source(_dem()))
        scene.set_visible("terrain-1", False)
        assert scene.figure_spec.layers.is_visible("terrain-1") is False, "recorded"

    def test_hiding_then_showing_writes_the_description_it_started_from(self, scene):
        """`False` is written as `"visible": false`, and `True` takes the entry away again.

        Args:
            scene: The scene under test.

        Test scenario:
            The description a `True`/`False` toggle writes is what a stored figure holds, so it is pinned
            here as the written form: hidden adds one key, shown leaves the layer as the builder wrote it.
        """
        scene.terrain(DEM_PATH)
        built = scene.figure_spec.to_dict()["layers"]
        hidden = scene.set_visible("terrain-1", False).figure_spec.to_dict()["layers"]
        shown = scene.set_visible("terrain-1", True).figure_spec.to_dict()["layers"]
        assert (hidden["layers"][0]["visible"], shown) == (False, built), (
            f"hidden wrote {hidden}, shown wrote {shown}"
        )

    @pytest.mark.parametrize(
        ("flag", "drawn"),
        [(0, False), (1, True), ("", False), ("yes", True), (None, False)],
    )
    def test_a_flag_that_is_not_a_bool_is_read_for_its_truth(self, scene, flag, drawn):
        """`set_visible(id, 0)` hides the layer, as `False` does, rather than raising.

        Args:
            scene: The scene under test.
            flag: What the caller passed as `visible`.
            drawn: Whether the layer is drawn afterwards.

        Test scenario:
            The flag went to the description as it was given, and the description holds a boolean only, so
            `0` and `1` were refused with `LayerSpec visible must be True or False; got 0`. The layer is
            put in the opposite state first, so a call that did nothing would fail too.
        """
        scene.terrain(get_source(_dem()))
        scene.set_visible("terrain-1", not drawn)
        scene.set_visible("terrain-1", flag)
        assert (
            scene.figure_spec.layers.is_visible("terrain-1"),
            bool(scene.actor_of("terrain-1").visibility),
        ) == (drawn, drawn), f"visible={flag!r} left the layer drawn={not drawn}"

    def test_a_truthy_flag_is_described_as_a_boolean(self, scene):
        """What the figure stores for `visible=0` is `false`, the value a `False` writes.

        Args:
            scene: The scene under test.
        """
        scene.terrain(DEM_PATH)
        scene.set_visible("terrain-1", 0)
        stored = scene.figure_spec.to_dict()["layers"]["layers"][0]["visible"]
        assert stored is False, f"the figure stored {stored!r}"

    def test_layers_are_reordered_by_id(self, scene):
        """Draw order is part of the description, even where VTK composites by depth."""
        scene.terrain(get_source(_dem()), name="a")
        scene.terrain(get_source(_dem()), name="b")
        assert scene.move_layer("b", 0).layer_ids == ["b", "a"], scene.layer_ids

    def test_the_compatibility_view_follows_the_order(self, scene):
        """`scene.layers` still hands out `(mesh, actor)` pairs, in the figure's order."""
        scene.terrain(get_source(_dem()), name="a")
        scene.point_cloud(np.array([[0.0, 0.0, 1.0]]), name="b")
        scene.move_layer("b", 0)
        assert scene.layers[0][0] is scene.mesh_of("b"), "the pairs follow the tree"


class TestTheCamera:
    """The view is a `Camera`: set before a render, read back after one."""

    def test_a_camera_set_before_drawing_survives_the_render(self, scene):
        """PyVista resets its camera to fit the first mesh; a camera the caller set is applied again."""
        scene.camera = Camera((5.0, -5.0, 5.0), focal_point=(0.0, 0.0, 0.0))
        scene.terrain(get_source(_dem()))
        scene.screenshot()
        assert [round(value) for value in scene.camera.position] == [5, -5, 5], (
            scene.camera
        )

    def test_the_camera_is_read_back_from_the_scene(self, scene):
        """After a render the camera is the live view, so it can be written down and set again."""
        scene.terrain(get_source(_dem()))
        scene.screenshot()
        assert scene.camera.focal_point is not None, scene.camera

    def test_the_camera_carries_the_exaggeration_and_the_crs(self, scene):
        """Both belong to the view, so both travel with it."""
        scene.terrain(get_source(_dem()), z_exaggeration=3.0)
        camera = scene.camera
        assert camera.vertical_exaggeration == 3.0, camera

    def test_the_exaggeration_is_readable_before_anything_is_drawn(self):
        """Reading the view scale must not open a render window (#290)."""
        built = Scene3D(off_screen=True)
        try:
            built.vertical_exaggeration = 2.0
            assert built._plotter is None, "reading the view must not build a plotter"
            assert built.vertical_exaggeration == 2.0, built.vertical_exaggeration
        finally:
            built.close()

    def test_the_camera_round_trips_through_the_figure(self, scene):
        """The camera is the panel's view, so it is stored and read back with the figure."""
        scene.camera = Camera.look_at(
            (0.0, 0.0, 0.0), azimuth=225.0, elevation=30.0, distance=8.0
        )
        scene.terrain(DEM_PATH)
        stored = scene.figure_spec.to_dict()
        assert FigureSpec.from_dict(stored).panels[0].view == scene.camera, stored[
            "panels"
        ]

    def test_something_that_is_not_a_camera_is_refused(self, scene):
        """PyVista's three-tuple `camera_position` says nothing about projection or exaggeration."""
        with pytest.raises(ValueError, match="camera must be a Camera"):
            scene.camera = [(1, 1, 1), (0, 0, 0), (0, 0, 1)]


class TestACallersOwnMesh:
    """`add_mesh` and `add_volume` are a caller's own objects, recorded as custom layers (#293)."""

    def test_a_mesh_a_caller_built_is_addressable(self, scene):
        """The object is drawn and described, so it can be removed like any other layer."""
        scene.add_mesh(pv.Sphere(radius=0.5), name="ball")
        assert scene.layer_ids == ["ball"], scene.layer_ids
        assert scene.figure_spec.layers.get("ball").kind == "custom:pyvista", "kind"

    def test_the_object_is_held_by_the_scene_not_the_figure(self, scene):
        """A figure describes a custom layer; the mesh stays with the scene that was handed it."""
        mesh = pv.Sphere(radius=0.5)
        scene.add_mesh(mesh, name="ball")
        assert scene.held_objects["ball"] is mesh, scene.held_objects
        stored = json.dumps(scene.figure_spec.layers.get("ball").to_dict())
        assert "PolyData" not in stored, (
            f"the layer must describe the object, not carry its type: {stored}"
        )
        assert "points" not in stored, (
            f"the layer must describe the object, not carry its vertices: {stored}"
        )

    def test_removing_it_forgets_the_object(self, scene):
        """The scene does not keep an object for a layer it no longer has."""
        scene.add_mesh(pv.Sphere(radius=0.5), name="ball")
        scene.remove_layer("ball")
        assert scene.held_objects == {}, scene.held_objects

    def test_a_volume_a_caller_built_is_ray_cast(self, scene):
        """`add_volume` records the same kind, and draws through PyVista's volume path."""
        grid = pv.ImageData(dimensions=(6, 6, 6))
        grid.cell_data["v"] = np.linspace(0.0, 1.0, 125)
        scene.add_volume(grid, name="cube")
        assert scene.figure_spec.layers.get("cube").symbology.props["volume"] is True, (
            "the description says how it is drawn"
        )

    def test_a_figure_whose_object_is_gone_skips_the_layer(self, scene):
        """A custom layer drawn where the object is not held follows C7: skipped with a warning."""
        scene.add_mesh(pv.Sphere(radius=0.5), name="ball")
        elsewhere = Scene3D(off_screen=True)
        try:
            elsewhere.draw_figure(scene.figure_spec)
            assert elsewhere.layer_ids == ["ball"], elsewhere.layer_ids
            assert elsewhere.renderer.drawn == {}, "nothing was drawn for it"
        finally:
            elsewhere.close()

    def test_a_strict_scene_refuses_a_missing_object(self, scene):
        """Under `strict`, the same case raises rather than warning.

        Args:
            scene: The scene under test, which holds the object the other scene will not.

        Test scenario:
            `figure_spec` is a property, so reading it inside the `with` ran package code that can raise
            there — and this is the one site of five where it could raise the **same** type the block
            refuses, so the block was satisfiable by the read rather than by `draw_figure` refusing. The
            description is taken first, leaving exactly one thing inside that can raise (review R2, the
            property-read half of the one-throwing-call rule).
        """
        from digitalearth.base.crs import OffLimbError

        scene.add_mesh(pv.Sphere(radius=0.5), name="ball")
        described = scene.figure_spec
        elsewhere = Scene3D(off_screen=True, strict=True)
        try:
            with pytest.raises(OffLimbError, match="does not carry"):
                elsewhere.draw_figure(described)
        finally:
            elsewhere.close()


class TestTheDeclaration:
    """`capabilities.py` says what the tier can draw, and is kept honest by what it draws (#294)."""

    def test_the_declaration_is_this_backend(self):
        """The row is named as `quickmap(backend=...)` spells it."""
        assert CAPABILITIES.backend == "3d", CAPABILITIES.backend

    def test_every_declared_kind_has_a_drawer(self):
        """A declared kind a renderer could not draw would be a capability lie."""
        undrawable = [
            kind for kind in sorted(CAPABILITIES.kinds) if not drawer_for(kind)
        ]
        assert undrawable == [], f"declared but undrawable: {undrawable}"

    def test_the_declaration_loads_without_pyvista(self):
        """A dispatcher reads it before it decides which backend to build.

        Test scenario:
            Run in a subprocess, since this session has PyVista loaded already.
        """
        import subprocess
        import sys

        code = (
            "import sys; from digitalearth.three_d.capabilities import CAPABILITIES;"
            "print('pyvista' in sys.modules, CAPABILITIES.backend)"
        )
        result = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, check=True
        )
        assert result.stdout.strip() == "False 3d", result.stdout or result.stderr

    def test_what_is_absent_says_why(self):
        """The half that keeps the declaration honest: a decision, not a gap.

        `domain`, `basemap`, `scale_bar`, `north_arrow` and `attribution` are no longer absent (the #294
        follow-up built them), so the standing example of a declared-against capability is `raster_renderer`:
        a 3-D raster is a surface, a volume or a globe, chosen by the builder called, not a render selector.
        """
        assert CAPABILITIES.reason("raster_renderer").startswith("a raster becomes"), (
            CAPABILITIES.absent
        )

    def test_the_dispatcher_reads_the_declaration(self):
        """`api.BACKEND_CAPABILITIES["3d"]` is derived, not written out beside the tier."""
        from digitalearth.api import BACKEND_CAPABILITIES

        assert sorted(BACKEND_CAPABILITIES["3d"]) == [
            "basemap",
            "colorbar",
            "crs",
            "domain",
        ], BACKEND_CAPABILITIES["3d"]

    def test_a_refusal_carries_the_declared_reason(self):
        """A caller is told what the tier does instead of what they asked for."""
        from digitalearth import quickmap

        zeros = np.zeros((4, 4))
        with pytest.raises(ValueError, match="a surface, a volume or a globe"):
            quickmap(zeros, backend="3d", kind="imshow")

    def test_the_coastline_keyword_is_refused_by_name(self):
        """`quickmap(coastlines=True)` is not drawn on this tier, and says so rather than dropping it."""
        from digitalearth import quickmap

        zeros = np.zeros((4, 4))
        with pytest.raises(
            ValueError, match="coastlines= is not supported by backend='3d'"
        ):
            quickmap(zeros, backend="3d", coastlines=True)

    def test_the_coastline_refusal_says_what_to_call_instead(self):
        """The refusal carries the tier's reason: the scene draws coastlines, through its own method.

        Test scenario:
            The overlay was in neither half of the declaration, so the refusal had nothing to quote and
            read `coastlines= is not supported by backend='3d'; It is honoured by ...`, which tells a
            caller to change backend for something this one draws.
        """
        from digitalearth import quickmap

        zeros = np.zeros((4, 4))
        with pytest.raises(ValueError) as refused:
            quickmap(zeros, backend="3d", coastlines=True)
        reason = CAPABILITIES.reason("coastline_overlay")
        assert reason is not None, "the tier declares no reason"
        assert "coastlines()" in reason, f"the reason names no method: {reason!r}"
        assert f"backend='3d'; {reason}. It is honoured by" in str(refused.value), (
            f"the refusal does not quote the declared reason: {refused.value}"
        )

    def test_the_declaration_is_a_capabilities_value(self):
        """It is the shared type, so the support matrix can be built from every tier's row the same way."""
        assert isinstance(CAPABILITIES, Capabilities), type(CAPABILITIES)
        assert sorted(CAPABILITIES.to_dict()) == [
            "absent",
            "backend",
            "channels",
            "data_driven",
            "features",
            "kinds",
            "schemes",
        ], CAPABILITIES.to_dict()


class TestTheLayerSpecTheSceneWrites:
    """The description a builder writes is a plain `LayerSpec`, with nothing engine-shaped in it."""

    def test_the_layer_is_a_layer_spec(self, scene):
        """Nothing tier-specific stands in for it."""
        scene.terrain(get_source(_dem()))
        assert isinstance(scene.figure_spec.layers.get("terrain-1"), LayerSpec), "spec"

    def test_an_array_is_referenced_rather_than_copied(self, scene):
        """A point cloud's values are stored as a reference, so the description stays small."""
        values = np.linspace(0.0, 1.0, 3)
        scene.point_cloud(np.zeros((3, 3)), values=values)
        stored = scene.figure_spec.layers.get("point_cloud-1").symbology.props["values"]
        assert sorted(stored) == ["$ref"], stored


class TestStoredProps:
    """`stored_props` writes a builder's keywords down, holding each array under its owner's name."""

    def test_a_keyword_called_owner_is_stored_like_any_other(self):
        """The owner is positional only, so a builder's own `owner=` keyword is not taken for it.

        Test scenario:
            `stored_props("scene:layer", owner="me")` names the owner once by position and once as a
            keyword. Both are kept apart: the keyword is stored, and nothing is refused for being given
            twice.
        """
        stored = stored_props("seam3d-owner:layer", owner="me", cmap="terrain")
        assert stored == {"owner": "me", "cmap": "terrain"}, (
            f"the owner keyword was not stored as a keyword: {stored}"
        )

    def test_each_array_is_held_under_its_owner_and_its_own_keyword(self):
        """Two arrays of one layer get a key each inside the owner's name; other values are stored as given.

        Test scenario:
            The key reads `<owner>:<keyword>:<unique part>`, so forgetting the owner's namespace releases
            both arrays. A list is a value, not an array, and is stored as the object it is.
        """
        from digitalearth.base.registry import forget_namespace

        values, arrows, levels = np.array([1.0, 2.0]), np.ones((2, 3)), [0.5]
        stored = stored_props(
            "seam3d-owner:layer", values=values, arrows=arrows, levels=levels
        )
        try:
            keys = {name: stored[name]["$ref"] for name in ("values", "arrows")}
            held = (
                resolved(stored["values"]) is values,
                resolved(stored["arrows"]) is arrows,
            )
        finally:
            forget_namespace("seam3d-owner")
        assert all(
            key.startswith(f"object:seam3d-owner:layer:{name}:")
            for name, key in keys.items()
        ), f"the arrays are not held under their owner and keyword: {keys}"
        assert (held, stored["levels"] is levels) == ((True, True), True), (
            f"the stored keywords do not reach what was passed: {stored}"
        )

    def test_without_an_owner_an_array_is_held_outside_every_namespace(self):
        """Left out, the owner leaves the key to the registry: one generated name, with no namespace in it.

        Test scenario:
            The form the function had before it took an owner still works. The key holds no colon, so no
            `forget_namespace` reaches the array and it is released by its own reference.
        """
        from digitalearth.base.registry import forget_object

        values = np.array([1.0, 2.0])
        stored = stored_props(values=values)
        reference = stored["values"]["$ref"]
        try:
            found = resolved(stored["values"])
        finally:
            forget_object(reference)
        assert (found is values, reference.count(":")) == (True, 1), (
            f"the array is held as {reference}"
        )


class TestTheRemainingArms:
    """The paths the seam's other tests reach around: a live plotter, a skipped layer, a restyle."""

    def test_the_exaggeration_reaches_a_plotter_that_already_exists(self, scene):
        """Set after the first render, the view scale is applied to the window that is open.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()))
        scene.screenshot()
        scene.vertical_exaggeration = 4.0
        assert float(scene.plotter.renderer.scale[2]) == 4.0, (
            scene.plotter.renderer.scale
        )

    def test_a_drawn_scene_is_in_front_of_its_camera(self, scene, dataset):
        """The lazy plotter must not frame the empty renderer it is about to be drawn on.

        Args:
            scene: The scene under test.
            dataset: A raster whose coordinates are hundreds of kilometres from the origin, which is what
                makes an empty-scene camera visible: a grid drawn around zero is in shot either way.

        Test scenario:
            PyVista's `camera` property resets the camera when nothing has set one, so probing it with
            `hasattr` from inside the lazy `plotter` getter framed a renderer with no actors — and every
            mesh added afterwards sat outside the view. Only the notebooks noticed, as a blank image, so
            the frame is read here: the drawn scene has to differ from its own background.
        """
        scene.terrain(dataset)
        frame = scene.screenshot()
        background = frame[0, 0].astype(int)
        # The colour bar is furniture and is drawn in the bottom strip whether or not the terrain is in
        # shot, so it is cropped away; what is left is the scene itself.
        scene_area = frame[: int(frame.shape[0] * 0.8)]
        lit = (np.abs(scene_area.astype(int) - background).sum(-1) > 30).mean()
        assert lit > 0.01, f"the terrain is off-camera: {lit:.1%} of the frame is drawn"

    def test_a_replacement_that_names_no_source_is_refused(self, scene):
        """A layer that draws from data cannot be re-described without saying where the data is.

        Args:
            scene: The scene under test.

        Test scenario:
            The drawers hand a missing source straight to `get_source`, which answered with an undocumented
            `TypeError` — and, going through `_change`, used to leave the scene holding a figure it could
            not draw (review L9).
        """
        from dataclasses import replace as with_fields

        scene.terrain(get_source(_dem()))
        held = scene.figure_spec.layers.get("terrain-1")
        sourceless = with_fields(held, source_id=None)
        with pytest.raises(ValueError, match="needs a source_id"):
            scene.replace_layer(sourceless)
        assert scene.layer_ids == ["terrain-1"], scene.layer_ids

    def test_a_layer_added_by_the_change_is_drawn_rather_than_compared(self, scene):
        """A layer the previous figure did not hold has nothing to compare against.

        Args:
            scene: The scene under test.

        Test scenario:
            `_reaches_pyvista` judges a restyle by what changed; for an id the old figure never had, the
            answer has to be "draw it" rather than a `KeyError` from the lookup.
        """
        from dataclasses import replace as with_fields

        from digitalearth.three_d.render.renderer import Renderer3D

        scene.terrain(get_source(_dem()))
        before = scene.figure_spec
        after = with_fields(
            before, layers=before.layers.add(LayerSpec("later", "point_cloud"))
        )
        assert Renderer3D._reaches_pyvista(before, after, "later") is True, (
            "a layer the previous figure did not hold is drawn, not compared"
        )

    @pytest.mark.parametrize(
        ("change", "reaches"),
        [
            ({"label": "Relief"}, False),
            ({"guide": "Height"}, False),
            ({"label": "Relief", "guide": "Height"}, False),
            ({"cmap": "magma"}, True),
            ({"guide": "Height", "cmap": "magma"}, True),
        ],
    )
    def test_a_restyle_reaches_the_engine_when_the_mesh_changes(
        self, scene, change, reaches
    ):
        """A label and a colour key are no part of the mesh, and a colormap is.

        Args:
            scene: The scene under test.
            change: What the layer's new description changes.
            reaches: Whether PyVista has to draw the layer again.
        """
        from dataclasses import replace as with_fields

        from digitalearth.base.spec import Guide
        from digitalearth.three_d.render.renderer import Renderer3D

        scene.terrain(get_source(_dem()), cmap="viridis")
        before = scene.figure_spec
        layer = before.layers.get("terrain-1")
        look = layer.symbology
        if "cmap" in change:
            look = look.with_props(cmap=change["cmap"])
        if "guide" in change:
            look = look.with_guide(Guide(title=change["guide"]))
        restyled = with_fields(
            layer, symbology=look, label=change.get("label", layer.label)
        )
        after = with_fields(before, layers=before.layers.replace(restyled))
        answer = Renderer3D._reaches_pyvista(before, after, "terrain-1")
        assert answer is reaches, f"{change} gave {answer}"

    def test_an_object_pyvista_refuses_is_not_kept(self, scene):
        """The scene holds a custom object for its layer; a failed draw records no layer.

        Args:
            scene: The scene under test.

        Test scenario:
            The object is held *before* the draw, because the drawer reads it from there — so a rejected
            keyword propagated with the object still held under an id no layer owned, for the life of the
            scene (review L8).
        """
        sphere = pv.Sphere(radius=0.5)
        with pytest.raises(TypeError):
            scene.add_mesh(sphere, nonsense_kwarg=1)
        assert scene.held_objects == {}, scene.held_objects
        assert scene.layer_ids == [], scene.layer_ids

    def test_renaming_a_layer_does_not_rebuild_its_mesh(self, scene):
        """`label` is what a layer switcher calls the layer, and it never reaches PyVista.

        Args:
            scene: The scene under test.

        Test scenario:
            `diff` groups a label change with a colormap change — both are "the description changed" — and
            `apply` answered both with remove-and-draw. Renaming a layer therefore re-opened its source,
            re-ran the reprojection and rebuilt the whole `StructuredGrid` (review M8).
        """
        from dataclasses import replace as with_fields

        scene.terrain(get_source(_dem()))
        layer_id = scene.layer_ids[0]
        built = scene.mesh_of(layer_id)
        held = scene.figure_spec.layers.get(layer_id)
        scene.replace_layer(with_fields(held, label="renamed"))
        assert scene.figure_spec.layers.get(layer_id).label == "renamed", "renamed"
        assert scene.mesh_of(layer_id) is built, (
            "the mesh must be the one already drawn"
        )

    def test_a_layer_pointing_at_new_data_is_drawn_again(self, scene):
        """A rebuilt layer is one whose data changed, and every such change means a new mesh.

        Args:
            scene: The scene under test.

        Test scenario:
            The label-only guard was applied to `rebuilt` as well as `restyled`, and it compares only
            symbology, filter and group — so a layer whose source, kind, slice or `DataRef` changed hit
            `continue` and kept its old mesh while `figure_spec` advertised the new one (review H1).
        """
        from dataclasses import replace as with_fields

        from digitalearth.base.spec import DataRef

        low = get_source(_dem())
        high = get_source(_dem() * 10.0)
        scene.terrain(low)
        layer_id = scene.layer_ids[0]
        built = scene.mesh_of(layer_id)
        figure = scene.figure_spec
        scene._change(
            with_fields(
                figure,
                sources={
                    **figure.sources,
                    layer_id: DataRef.of(high, name=f"h1-{layer_id}"),
                },
            )
        )
        drawn = scene.mesh_of(layer_id)
        assert drawn is not built, "new data must be drawn again"
        assert float(np.nanmax(drawn.points[:, 2])) == float(
            np.nanmax(high.z.values)
        ), float(np.nanmax(drawn.points[:, 2]))

    def test_a_restyle_that_reaches_the_engine_still_rebuilds(self, scene):
        """The other arm: a colormap is baked into the mesh's scalars, so it is drawn again.

        Args:
            scene: The scene under test.
        """
        from dataclasses import replace as with_fields

        scene.terrain(get_source(_dem()))
        layer_id = scene.layer_ids[0]
        built = scene.mesh_of(layer_id)
        held = scene.figure_spec.layers.get(layer_id)
        scene.replace_layer(
            with_fields(held, symbology=held.symbology.with_props(cmap="magma"))
        )
        assert scene.mesh_of(layer_id) is not built, "a restyle must redraw"

    def test_a_plotter_handed_to_the_scene_gets_the_scene_s_view(self, scene):
        """Swapping the window is not a reset of the scene.

        Args:
            scene: The scene under test.

        Test scenario:
            The measured defect: the view scale and camera were applied only where the scene *built* a
            plotter, so assigning one — the documented way to swap one in — left the replacement at true
            scale and PyVista's default viewpoint, with nothing to re-apply them later (review M7).
        """
        scene.vertical_exaggeration = 3.0
        scene.camera = Camera((9.0, 9.0, 9.0))
        replacement = pv.Plotter(off_screen=True)
        try:
            scene.plotter = replacement
            assert tuple(replacement.scale) == (1.0, 1.0, 3.0), replacement.scale
            assert [round(value) for value in replacement.camera.position] == [
                9,
                9,
                9,
            ], replacement.camera.position
        finally:
            replacement.close()

    def test_two_layers_of_one_kind_describe_their_own_data(self, scene):
        """A source is keyed by the layer that draws it, not by the kind of layer it is.

        Args:
            scene: The scene under test.

        Test scenario:
            The measured defect: both terrains registered under `object:terrain`, so the second replaced
            the first and the figure described one dataset twice (review H1).
        """
        low = get_source(_dem())
        high = get_source(_dem() * 10.0)
        scene.terrain(low)
        scene.terrain(high)
        sources = scene.figure_spec.sources
        drawn = [
            float(np.nanmax(sources[layer_id].open().z.values))
            for layer_id in scene.layer_ids
        ]
        assert drawn == [
            float(np.nanmax(low.z.values)),
            float(np.nanmax(high.z.values)),
        ], drawn

    def test_a_removed_layer_keeps_its_object_registered(self, scene):
        """A figure captured before the removal still names the object, so the removal may not forget it.

        Args:
            scene: The scene under test.

        Test scenario:
            The other three tiers settled this in round 1 and say so at their own `remove_layer`: the
            reference leaves *this* scene's figure and the object stays in the registry, because a
            `FigureSpec` captured earlier still names it and forgetting made every such figure dangle. This
            tier forgot, citing the web tier as its precedent while the web tier's comment says the opposite
            (review R2-M12). Redrawing the captured figure is what tells the two policies apart.
        """
        scene.terrain(get_source(_dem()))
        captured = scene.figure_spec
        scene.remove_layer(scene.layer_ids[0])
        again = Scene3D.from_figure(captured, off_screen=True)
        drawn = again.layer_ids
        again.close()
        assert drawn == ["terrain-1"], (
            f"a figure captured before the removal redrew {drawn}, so the object was forgotten with the layer"
        )

    def test_closing_the_scene_is_what_lets_the_object_go(self, scene):
        """The leak the forgetting was added for is answered by `close`, which is the caller saying they are done.

        Args:
            scene: The scene under test.

        Test scenario:
            Keeping the object on removal is only defensible because something else lets it go: `close()`
            calls `forget_namespace` on the scene's own namespace, so a session that builds scenes does not
            hold every dataset they drew for the life of the process. Read off the registry, not off the
            scene, since a process-global table is what the leak was about.
        """
        from digitalearth.base.registry import _OBJECTS

        before = len(_OBJECTS)
        scene.terrain(get_source(_dem()))
        scene.remove_layer(scene.layer_ids[0])
        held = len(_OBJECTS) - before
        scene.close()
        assert (held, len(_OBJECTS) - before) == (1, 0), (
            f"the removal held {held} entries and closing left {len(_OBJECTS) - before}"
        )

    def test_a_removed_layer_keeps_its_array_keyword_registered(self, scene):
        """A figure captured before the removal still reaches the array a keyword passed.

        Args:
            scene: The scene under test.

        Test scenario:
            The policy `remove_layer` states for a layer's source holds for the arrays among its keywords
            too: the reference leaves this scene's figure, and the array stays until the scene is closed.
        """
        values = np.array([1.0, 2.0, 3.0])
        scene.point_cloud(np.zeros((3, 3)), values=values, name="cloud")
        captured = scene.figure_spec.layers.get("cloud").symbology.props["values"]
        scene.remove_layer("cloud")
        assert resolved(captured) is values, "the removal forgot the layer's array"

    def test_a_name_used_twice_keeps_each_layer_s_own_array(self, scene):
        """An array is held under a key of its own, not under the layer's id.

        Args:
            scene: The scene under test.

        Test scenario:
            A layer removed and drawn again under the same name writes a second reference. Were the key
            the layer's id alone, the second array would replace the first and a figure captured before the
            removal would draw the new values.
        """
        first, second = np.array([1.0, 2.0, 3.0]), np.array([7.0, 8.0, 9.0])
        scene.point_cloud(np.zeros((3, 3)), values=first, name="cloud")
        captured = scene.figure_spec.layers.get("cloud").symbology.props["values"]
        scene.remove_layer("cloud")
        scene.point_cloud(np.zeros((3, 3)), values=second, name="cloud")
        current = scene.figure_spec.layers.get("cloud").symbology.props["values"]
        assert (resolved(captured) is first, resolved(current) is second) == (
            True,
            True,
        ), f"{captured} and {current} do not each reach their own array"

    def test_closing_the_scene_lets_an_array_keyword_go(self, scene):
        """`close()` releases the arrays a builder was given as keywords, with the layer's source.

        Args:
            scene: The scene under test.

        Test scenario:
            One `point_cloud(xyz, values=array)` registers two objects: the points and the values. The
            values were held under a key outside the scene's namespace, which `close()` never reached, so
            every array-valued keyword of every layer stayed registered for the life of the process.
        """
        from digitalearth.base.registry import _OBJECTS

        before = set(_OBJECTS)
        scene.point_cloud(np.zeros((3, 3)), values=np.linspace(0.0, 1.0, 3))
        registered = set(_OBJECTS) - before
        scene.close()
        left = set(_OBJECTS) & registered
        assert (len(registered), left) == (2, set()), (
            f"the builder registered {sorted(registered)} and closing left {sorted(left)}"
        )

    @pytest.mark.parametrize(
        "draw",
        [
            lambda scene: scene.terrain(get_source(_dem()), name="held"),
            lambda scene: scene.curtain(
                [(0, 0), (2000, 0)], np.zeros((4, 8)), top=0, bottom=-100, name="held"
            ),
        ],
        ids=["object", "array-keywords"],
    )
    def test_a_figure_over_memory_is_drawn_only_while_its_scene_is_open(
        self, scene, draw
    ):
        """A figure is drawn again while the scene that holds its data is open, and refused once it is closed.

        Args:
            scene: The scene under test.
            draw: Adds a layer named `held`, over an object in memory or with arrays as keywords.

        Test scenario:
            The figure names the data and does not hold it. A scene built from it before the close keeps its
            layer and can hide it afterwards; building another is refused with the name that is gone.
        """
        draw(scene)
        described = scene.figure_spec
        again = Scene3D.from_figure(described, off_screen=True)
        scene.close()
        try:
            assert again.set_visible("held", False).layer_ids == ["held"]
            assert again.actor_of("held") is not None, "the drawn layer went too"
            with pytest.raises(KeyError, match="no object is registered as '.*:held"):
                Scene3D.from_figure(described, off_screen=True)
        finally:
            again.close()

    def test_an_array_keyword_is_held_in_the_scene_s_own_namespace(self, scene):
        """The reference a layer stores for an array names the scene that holds it.

        Args:
            scene: The scene under test.
        """
        scene.point_cloud(np.zeros((3, 3)), values=np.linspace(0.0, 1.0, 3))
        stored = scene.figure_spec.layers.get("point_cloud-1").symbology.props["values"]
        assert stored["$ref"].startswith(f"object:{scene._objects_ns}:"), stored

    def test_a_skipped_layer_leaves_the_layers_before_it_as_they_were(self, scene):
        """A layer with nothing to draw is not added, and what the scene already held is untouched.

        Args:
            scene: The scene under test.

        Test scenario:
            The layer drawn first keeps its id, its place in the figure and its registered source when the
            next one is skipped.
        """
        kept = get_source(_dem())
        scene.terrain(kept, name="kept")
        held = scene.figure_spec
        skipped = scene.terrain(get_source(np.full((4, 4), np.nan)), name="gone")
        assert (
            skipped,
            scene.figure_spec == held,
            scene.figure_spec.sources["kept"].open() is kept,
        ) == (None, True, True), (
            f"the skipped layer changed the scene: {scene.layer_ids}"
        )

    def test_a_skipped_layer_leaves_nothing_registered(self, scene):
        """The data of a layer that was not added is let go at once, not at `close()`.

        Args:
            scene: The scene under test.

        Test scenario:
            The source was registered before the drawer ran, and a drawer that had nothing to draw made
            the builder return with the object still registered under an id no layer owned.
        """
        from digitalearth.base.registry import _OBJECTS

        before = set(_OBJECTS)
        scene.terrain(get_source(np.full((4, 4), np.nan)), name="gone")
        left = set(_OBJECTS) - before
        assert left == set(), f"the skipped layer left {sorted(left)} registered"

    @pytest.mark.parametrize("outcome", ["declines", "raises"])
    def test_a_layer_the_drawer_turns_down_leaves_nothing_registered(
        self, scene, monkeypatch, outcome
    ):
        """Neither the source nor an array keyword stays registered when the draw declines or raises.

        Args:
            scene: The scene under test.
            monkeypatch: Replaces the renderer's `draw_layer` for the one call.
            outcome: Whether the drawer returns `None` or raises.

        Test scenario:
            A point cloud with `values=` registers two objects. The drawer is replaced so the outcome does
            not depend on what PyVista makes of the data.
        """
        from digitalearth.base.registry import _OBJECTS

        def turned_down(*_args, **_kwargs):
            if outcome == "raises":
                raise RuntimeError("the drawer refused")

        points, values = np.zeros((3, 3)), np.linspace(0.0, 1.0, 3)
        before = set(_OBJECTS)
        monkeypatch.setattr(scene._renderer, "draw_layer", turned_down)
        expected = pytest.raises(RuntimeError) if outcome == "raises" else nullcontext()
        with expected:
            scene.point_cloud(points, values=values)
        left = set(_OBJECTS) - before
        assert (scene.layer_ids, left) == ([], set()), (
            f"a draw that {outcome} left {sorted(left)} registered"
        )

    def test_a_description_that_is_refused_leaves_nothing_registered(self, scene):
        """A layer refused before the drawer runs gives its data back too.

        Args:
            scene: The scene under test.

        Test scenario:
            The data is registered first and the description is built from it, so a description that is
            refused, here for a band no layer can be drawn in, stops with the data already registered.
        """
        from digitalearth.base.registry import _OBJECTS

        relief, values = get_source(_dem()), np.linspace(0.0, 1.0, 3)
        before = set(_OBJECTS)
        with pytest.raises(ValueError, match="band"):
            scene._add_described_layer(
                kind="terrain", data=relief, band="no-such-band", values=values
            )
        left = set(_OBJECTS) - before
        assert left == set(), f"the refused layer left {sorted(left)} registered"

    def test_a_skipped_layer_keeps_the_callers_own_reference(self, scene):
        """A `DataRef` the caller registered is the caller's, and a skipped layer does not forget it.

        Args:
            scene: The scene under test.
        """
        from digitalearth.base.registry import forget_object
        from digitalearth.base.spec import DataRef

        empty = get_source(np.full((4, 4), np.nan))
        mine = DataRef.to_object(empty, name="seam3d-callers-own")
        try:
            skipped = scene.terrain(mine)
            assert (skipped, mine.open() is empty) == (None, True), (
                "the skipped layer forgot an object the caller registered"
            )
        finally:
            forget_object(mine.uri)

    def test_a_skipped_layer_keeps_the_array_a_removed_layer_left_behind(
        self, scene, monkeypatch
    ):
        """Only what the skipped call registered is forgotten, not a removed layer's array under that id.

        Args:
            scene: The scene under test.
            monkeypatch: Replaces the renderer's `draw_layer` so the second layer is skipped.

        Test scenario:
            `remove_layer` keeps a layer's data registered for the figures captured before it. A later
            layer of the same name that is skipped must forget its own arrays and leave those.
        """
        values = np.array([1.0, 2.0, 3.0])
        scene.point_cloud(np.zeros((3, 3)), values=values, name="cloud")
        captured = scene.figure_spec.layers.get("cloud").symbology.props["values"]
        scene.remove_layer("cloud")
        monkeypatch.setattr(scene._renderer, "draw_layer", lambda *_a, **_k: None)
        scene.point_cloud(np.zeros((3, 3)), values=np.zeros(3), name="cloud")
        assert resolved(captured) is values, "the skipped layer forgot another's array"

    def test_a_layer_added_hidden_keeps_what_it_registered(self, scene):
        """A layer added with `visible=False` is kept, so its source and its array keyword stay registered.

        Args:
            scene: The scene under test.

        Test scenario:
            Only a layer that is not added gives its data back. A hidden one has an actor and a place in
            the figure, so both objects the builder registered still resolve, and showing the layer later
            needs nothing but the flag.
        """
        points, values = np.zeros((3, 3)), np.linspace(0.0, 1.0, 3)
        actor = scene.point_cloud(points, values=values, name="cloud", visible=False)
        layer = scene.figure_spec.layers.get("cloud")
        held = (
            scene.figure_spec.sources["cloud"].open() is points,
            resolved(layer.symbology.props["values"]) is values,
        )
        assert (actor is None, layer.visible, held) == (False, False, (True, True)), (
            f"the hidden layer was described as visible={layer.visible} and held {held}"
        )
        scene.set_visible("cloud", True)
        assert bool(scene.actor_of("cloud").visibility), (
            "the hidden layer was not shown"
        )

    def test_a_second_scene_leaves_the_first_scene_s_sources_alone(self, scene):
        """Two scenes number their layers the same way; their data must not share an entry.

        Args:
            scene: The scene under test.

        Test scenario:
            The object registry is process-global. Before the namespace, building a second scene
            retroactively re-pointed a figure the first scene had already handed out (review H1).
        """
        low = get_source(_dem())
        scene.terrain(low)
        kept = scene.figure_spec.sources[scene.layer_ids[0]]
        other = Scene3D(off_screen=True)
        try:
            other.terrain(get_source(_dem() * 10.0))
            assert float(np.nanmax(kept.open().z.values)) == float(
                np.nanmax(low.z.values)
            ), "the first scene's source must still be its own"
        finally:
            other.close()

    def test_a_figure_the_renderer_refuses_does_not_become_the_scene(self, scene):
        """A change the plotter would not accept leaves the scene as it was.

        Args:
            scene: The scene under test.

        Test scenario:
            The measured defect: the figure was installed first and `apply` raised afterwards, so a scene
            that had refused a layer still listed it — `layer_ids`, `figure_spec` and `to_dict` all
            advertising something that was never drawn and could not be (review H7).
        """
        from dataclasses import replace as with_fields

        scene.terrain(get_source(_dem()), name="a")
        figure = scene.figure_spec
        refused = with_fields(
            figure, layers=figure.layers.add(LayerSpec("chor", "hexbin"))
        )
        with pytest.raises(KeyError, match="does not draw"):
            scene._change(refused)
        assert scene.layer_ids == ["a"], scene.layer_ids

    def test_a_partly_applied_change_leaves_no_actor_behind(self, scene):
        """`apply` draws layer by layer, so a refusal can come after something was already drawn.

        Args:
            scene: The scene under test.

        Test scenario:
            Rolling back only the description left that actor on the plotter under an id no layer owned —
            and `remove_layer` refuses an id the scene does not have, so there was no way to reach it
            again (review H2). The description and the window roll back together now.
        """
        from dataclasses import replace as with_fields

        from digitalearth.base.spec import DataRef, LayerSpec

        figure = scene.figure_spec
        tree = figure.layers.add(LayerSpec("a", "terrain", source_id="a")).add(
            LayerSpec("chor", "hexbin", source_id="a")
        )
        sources = {"a": DataRef.of(get_source(_dem()), name="h2-probe")}
        refused = with_fields(figure, layers=tree, sources=sources)
        with pytest.raises(KeyError, match="does not draw"):
            scene._change(refused)
        assert scene.layer_ids == [], scene.layer_ids
        assert scene._renderer.drawn == {}, sorted(scene._renderer.drawn)

    def test_the_scene_still_works_after_a_refused_change(self, scene):
        """Nothing is stuck: the layers that were there can still be removed.

        Args:
            scene: The scene under test.
        """
        from dataclasses import replace as with_fields

        scene.terrain(get_source(_dem()), name="a")
        figure = scene.figure_spec
        refused = with_fields(
            figure, layers=figure.layers.add(LayerSpec("chor", "hexbin"))
        )
        with pytest.raises(KeyError):
            scene._change(refused)
        scene.remove_layer("a")
        assert scene.layer_ids == [], scene.layer_ids

    def test_a_viewpoint_does_not_flatten_the_relief(self, scene):
        """A camera that names no exaggeration says where to stand, not how tall the relief is.

        Args:
            scene: The scene under test.

        Test scenario:
            The measured defect: `terrain(z_exaggeration=3.0)` followed by any `Camera.look_at(...)` came
            back at true scale, with the plotter rescaled and nothing said (review H6). `Camera`'s default
            was `1.0`, and the setter read that as an instruction.
        """
        scene.terrain(get_source(_dem()), z_exaggeration=3.0)
        scene.camera = Camera.look_at(
            (0.0, 0.0, 0.0), azimuth=45, elevation=30, distance=10.0
        )
        assert scene.vertical_exaggeration == 3.0, scene.vertical_exaggeration

    def test_a_camera_that_names_one_still_sets_it(self, scene):
        """The other arm: an exaggeration written on the view is the view's to apply.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()), z_exaggeration=3.0)
        scene.camera = Camera((7.0, -7.0, 7.0), vertical_exaggeration=2.0)
        assert scene.vertical_exaggeration == 2.0, scene.vertical_exaggeration

    def test_a_camera_set_after_a_render_is_applied_at_once(self, scene):
        """There is a plotter to put it on, so it does not wait for the next render.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()))
        scene.screenshot()
        scene.camera = Camera((7.0, -7.0, 7.0))
        assert [round(value) for value in scene.plotter.camera.position] == [
            7,
            -7,
            7,
        ], scene.plotter.camera.position

    def test_a_parallel_camera_carries_its_scale(self, scene):
        """A parallel projection is zoomed by `parallel_scale`, so that is what is applied.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()))
        scene.camera = Camera((1.0, -1.0, 1.0), parallel=True, parallel_scale=5.0)
        scene.screenshot()
        assert scene.plotter.camera.parallel_scale == 5.0, scene.plotter.camera

    def test_the_camera_is_readable_before_anything_is_drawn(self):
        """A scene that has not rendered still says where it will look from."""
        built = Scene3D(off_screen=True)
        try:
            built.camera = Camera((2.0, -2.0, 2.0))
            assert built._plotter is None, "reading the camera must not build a plotter"
            assert built.camera.position == (2.0, -2.0, 2.0), built.camera
        finally:
            built.close()

    def test_a_described_but_undrawn_layer_has_no_mesh(self, scene):
        """A custom layer whose object is not here is in the figure and not on the plotter.

        Args:
            scene: The scene under test.
        """
        scene.add_mesh(pv.Sphere(radius=0.5), name="ball")
        elsewhere = Scene3D(off_screen=True)
        try:
            elsewhere.draw_figure(scene.figure_spec)
            assert elsewhere.mesh_of("ball") is None, "nothing was drawn for it"
            assert elsewhere.remove_layer("ball").layer_ids == [], "it still removes"
        finally:
            elsewhere.close()

    def test_an_unknown_layer_cannot_be_hidden(self, scene):
        """Visibility is addressed by id, and an id nobody used is refused by name.

        Args:
            scene: The scene under test.
        """
        with pytest.raises(KeyError, match="no layer 'nope' in this scene"):
            scene.set_visible("nope", False)

    def test_the_renderer_reads_an_actors_visibility_back(self, scene):
        """Review M4 — `is_visible` is the read-back of `set_visible`, in this tier's own terms.

        Args:
            scene: The scene under test.

        Test scenario:
            The shared conformance suite asks every tier "is this layer drawn hidden?" through the
            renderer, and answers it off the engine rather than off the description. Both directions are
            checked, so a reader wired to a constant could not pass.
        """
        scene.terrain(get_source(_dem()))
        while_shown = scene._renderer.is_visible("terrain-1")
        scene.set_visible("terrain-1", False)
        assert while_shown is True, "a layer nothing hid must read back drawn"
        assert scene._renderer.is_visible("terrain-1") is False, (
            "set_visible must be readable back through is_visible"
        )

    def test_the_renderer_refuses_an_id_nothing_drew(self, scene):
        """A layer the plotter does not hold has no visibility, and guessing one would hide a defect.

        Args:
            scene: The scene under test.

        Test scenario:
            Answering `True` for an id nothing drew would let the conformance check pass against a layer
            that was never drawn at all — which is the failure mode the refusal exists to prevent. The
            message names the ids the plotter does hold, so the id is diagnosable.
        """
        scene.terrain(get_source(_dem()))
        renderer = scene._renderer
        with pytest.raises(
            KeyError, match="nothing is drawn for layer 'nope'"
        ) as refused:
            renderer.is_visible("nope")
        assert "terrain-1" in str(refused.value), (
            f"the refusal must list the drawn ids; got {refused.value}"
        )

    def test_a_hidden_layer_is_drawn_hidden(self, scene):
        """A figure that says a layer is off is drawn with it off, not drawn and then hidden.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()))
        scene.set_visible("terrain-1", False)
        elsewhere = Scene3D(off_screen=True)
        try:
            elsewhere.draw_figure(scene.figure_spec)
            assert not bool(elsewhere.actor_of("terrain-1").visibility), "drawn hidden"
        finally:
            elsewhere.close()

    def test_a_restyled_layer_is_drawn_again(self, scene):
        """VTK has no cheap restyle, so the layer is rebuilt from its new description.

        Args:
            scene: The scene under test.

        Test scenario:
            The diff's `restyled` arm: same id, same source, another colormap.
        """
        from dataclasses import replace

        from digitalearth.base.spec import Symbology

        scene.terrain(get_source(_dem()), cmap="terrain")
        before = scene.mesh_of("terrain-1")
        figure = scene.figure_spec
        layer = figure.layers.get("terrain-1")
        restyled = replace(
            figure,
            layers=figure.layers.replace(
                replace(
                    layer,
                    symbology=Symbology(
                        props={**dict(layer.symbology.props), "cmap": "magma"}
                    ),
                )
            ),
        )
        scene.draw_figure(restyled)
        assert scene.mesh_of("terrain-1") is not before, "the layer must be drawn again"

    def test_removing_a_layer_that_was_never_drawn_is_harmless(self, scene):
        """A described layer with nothing on the plotter still comes off the figure.

        Args:
            scene: The scene under test.
        """
        scene.add_mesh(pv.Sphere(radius=0.5), name="ball")
        elsewhere = Scene3D(off_screen=True)
        try:
            elsewhere.draw_figure(scene.figure_spec)
            elsewhere.remove_layer("ball")
            assert elsewhere.renderer.drawn == {}, elsewhere.renderer.drawn
        finally:
            elsewhere.close()

    def test_hiding_a_layer_that_was_never_drawn_is_harmless(self, scene):
        """A described layer with nothing on the plotter can still be switched off.

        Args:
            scene: The scene under test.
        """
        scene.add_mesh(pv.Sphere(radius=0.5), name="ball")
        elsewhere = Scene3D(off_screen=True)
        try:
            elsewhere.draw_figure(scene.figure_spec)
            elsewhere.set_visible("ball", False)
            assert elsewhere.figure_spec.layers.is_visible("ball") is False, "recorded"
        finally:
            elsewhere.close()

    def test_a_third_name_collision_gets_a_third_number(self, scene):
        """Ids stay unique however many times a name is reused.

        Args:
            scene: The scene under test.
        """
        for _ in range(3):
            scene.terrain(get_source(_dem()), name="relief")
        assert scene.layer_ids == ["relief", "relief-2", "relief-3"], scene.layer_ids

    def test_hiding_a_layer_through_a_figure_toggles_its_actor(self, scene):
        """The diff's `hidden` arm reaches the actor, not only the description.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()))
        hidden = scene.figure_spec.layers.set_visible("terrain-1", False)
        from dataclasses import replace

        scene.draw_figure(replace(scene.figure_spec, layers=hidden))
        assert not bool(scene.actor_of("terrain-1").visibility), "the actor must follow"

    def test_a_figure_drawn_through_a_flat_view_leaves_the_camera_alone(self, scene):
        """A figure whose panel is a flat map says nothing about where a scene looks from.

        Args:
            scene: The scene under test.

        Test scenario:
            `FigureSpec` panels hold a `Viewport` or a `Camera`; only the second is a 3-D view, and the other
            is drawn without touching the scene's own camera.
        """
        from digitalearth.base.spec import PanelSpec, Viewport

        before = scene.camera
        scene.draw_figure(FigureSpec(panels=(PanelSpec("scene", Viewport(4326)),)))
        assert scene.camera == before, scene.camera

    def test_a_repeated_name_is_suffixed(self, scene):
        """Two layers cannot share an id, so the second name is numbered.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()), name="relief")
        scene.terrain(get_source(_dem()), name="relief")
        assert scene.layer_ids == ["relief", "relief-2"], scene.layer_ids


class TestTheContractNames:
    """The Core names the 3-D tier answers to (#299)."""

    def test_a_layer_is_read_back_by_id(self, scene):
        """`get_layer` hands out the description a builder recorded.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()))
        assert scene.get_layer("terrain-1").kind == "terrain", scene.get_layer(
            "terrain-1"
        )

    def test_reading_an_unknown_layer_is_refused(self, scene):
        """The message names the layers that are there.

        Args:
            scene: The scene under test.
        """
        with pytest.raises(KeyError, match="no layer 'nope' in this scene"):
            scene.get_layer("nope")

    def test_a_layer_is_replaced_in_place(self, scene):
        """`replace_layer` keeps the id and the place, and the renderer draws it again.

        Args:
            scene: The scene under test.
        """
        from dataclasses import replace

        from digitalearth.base.spec import Symbology

        scene.terrain(get_source(_dem()), cmap="terrain")
        held = scene.get_layer("terrain-1")
        scene.replace_layer(
            replace(
                held,
                symbology=Symbology(
                    props={**dict(held.symbology.props), "cmap": "magma"}
                ),
            )
        )
        assert scene.get_layer("terrain-1").symbology.props["cmap"] == "magma", (
            "restyled"
        )
        assert scene.layer_ids == ["terrain-1"], scene.layer_ids

    def test_replacing_an_unknown_layer_is_refused(self, scene):
        """A description whose id nobody drew names what is there instead.

        Args:
            scene: The scene under test.
        """
        absent = LayerSpec("nope", "terrain")
        with pytest.raises(KeyError, match="no layer 'nope' in this scene"):
            scene.replace_layer(absent)

    @pytest.mark.parametrize(
        ("given", "described"),
        [("terrain-1", "str"), (None, "NoneType"), (object(), "object")],
        ids=["the-id-by-mistake", "none", "a-plain-object"],
    )
    def test_a_replacement_that_is_not_a_layer_spec_is_refused_by_type(
        self, scene, given, described
    ):
        """Four tiers gave four exception classes for one bad argument; this is the fourth.

        Args:
            scene: The scene under test.
            given: The argument standing in for a description.
            described: The type name the refusal has to quote back.

        Test scenario:
            `layer.id` was read straight off the argument, so anything that is not a description died as
            `AttributeError: 'str' object has no attribute 'id'` — Python's words about this tier's
            internals, naming neither the method nor what was expected. The static and web tiers settled the
            shape; this matches it (review R2-M9).
        """
        scene.terrain(get_source(_dem()))
        with pytest.raises(ValueError) as refused:
            scene.replace_layer(given)
        message = str(refused.value)
        assert described in message, (
            f"the refusal must name the type it was handed, got: {message}"
        )

    def test_the_replacement_refusal_names_the_method_and_what_it_wanted(self, scene):
        """A caller who passed the id where the description belongs has to be told which is which.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()))
        with pytest.raises(ValueError) as refused:
            scene.replace_layer("terrain-1")
        message = str(refused.value)
        missing = [
            wanted
            for wanted in ("Scene3D.replace_layer", "LayerSpec")
            if wanted not in message
        ]
        assert missing == [], f"the refusal left out {missing}: {message}"

    def test_an_object_that_merely_looks_like_a_layer_is_refused_too(self, scene):
        """The shape a duck-typed check lets through: `.id` and `.kind` and nothing else.

        Args:
            scene: The scene under test.

        Test scenario:
            An object carrying only those two got past the id lookup *and* the capability gate and died at
            `layer.source_id` — `AttributeError: 'DuckLayer' object has no attribute 'source_id'`, three
            checks deep, having already been accepted twice. Checking the type refuses it at the door. The
            web tier found this fifth shape, which the review's four did not cover.
        """

        class DuckLayer:
            """Carries the two attributes the old checks read, and nothing else."""

            id = "terrain-1"
            kind = "terrain"

        scene.terrain(get_source(_dem()))
        # Built above the block, so `replace_layer` is the only call inside it that can raise (S5778).
        duck = DuckLayer()
        with pytest.raises(ValueError) as refused:
            scene.replace_layer(duck)
        assert "DuckLayer" in str(refused.value), (
            f"the refusal must name the type it was handed, got: {refused.value}"
        )

    def test_a_real_layer_spec_is_still_accepted(self, scene):
        """The type check may not refuse the argument the method exists for.

        Args:
            scene: The scene under test.

        Test scenario:
            Without this the three refusals above would all pass for a method that refused everything.
        """
        from dataclasses import replace

        from digitalearth.base.spec import Symbology

        scene.terrain(get_source(_dem()))
        held = scene.get_layer("terrain-1")
        scene.replace_layer(replace(held, symbology=Symbology(props={"cmap": "magma"})))
        assert scene.get_layer("terrain-1").symbology.props["cmap"] == "magma", (
            "a real LayerSpec must still replace the layer it names"
        )

    def test_render_hands_back_the_plotter(self, scene):
        """Every tier's `render` returns its own engine object; here that is the plotter.

        Args:
            scene: The scene under test.
        """
        scene.terrain(get_source(_dem()))
        assert scene.render() is scene.plotter, "render must hand back the plotter"

    def test_the_callback_loop_is_recorded_under_its_own_name(self, scene, tmp_path):
        """`record` writes the frames, and is the only name the loop answers to (#299).

        Args:
            scene: The scene under test.
            tmp_path: Where the GIF is written.

        Test scenario:
            `animate` means a matplotlib ``FuncAnimation`` on the static tier and a written file on web, so
            this tier's callback loop took a name of its own. What the tier must not do is answer to both.
        """
        scene.terrain(get_source(_dem()))
        out = tmp_path / "grow.gif"
        scene.record([1.0], str(out), lambda s, frame: None)
        assert out.stat().st_size > 0, "record() must write the file"
        assert not hasattr(scene, "animate"), (
            "the loop must answer to record() alone, not to a second spelling"
        )
