"""The static renderer's own API: reconciling two figures, and refusing what it cannot draw (#303).

``tests/static/test_static_seam.py`` checks the seam through the map — that every builder describes what it
draws. These reach the renderer directly, for the paths a builder does not take: reconciling an arbitrary
pair of figures, rolling a refusal back off the axes, and the guards that turn a malformed description into
a message rather than a `KeyError` from somewhere far away.

Two things make this tier's renderer different from the web and interactive ones, and both are covered here.
Its drawer table is keyed by kind **and then by recipe**, because five builders draw a ``choropleth`` and
four draw a raster field — so there are two refusals to hold, not one. And it **mutates a live axes** rather
than rebuilding one, so a rollback has to take artists off the axes and put the old ones back, not just
restore a dict.
"""

from dataclasses import replace as with_fields

import numpy as np
import pytest
from matplotlib.text import Text
from pyramids.feature import FeatureCollection

from digitalearth.base.custom import MissingObject
from digitalearth.base.registry import _OBJECTS, band_of
from digitalearth.base.spec import (
    Encoding,
    FigureSpec,
    Guide,
    LayerSpec,
    LayerTree,
    PanelSpec,
    Symbology,
)
from digitalearth.static import Map, Scene
from digitalearth.static.capabilities import CAPABILITIES
from digitalearth.static.render.kinds import TABLE
from digitalearth.static.render.renderer import (
    DRAWN_KINDS,
    DrawnLayer,
    Renderer,
    _reinsert,
    artists_added,
    drawer_for,
    drawing_opts,
)
from digitalearth.static.view import projections


@pytest.fixture
def drawn_map(dataset):
    """Yield a map with one drawn raster layer, closed on the way out.

    Args:
        dataset: The raster fixture the layer draws.

    Yields:
        The map, whose single layer is ``raster-1``.
    """
    canvas = Map(crs=dataset.epsg)
    canvas.field(dataset)
    yield canvas
    canvas.close()


@pytest.fixture
def layered_map(dataset):
    """Yield a map with a raster drawn under a mesh, closed on the way out.

    Args:
        dataset: The raster fixture both layers draw.

    Yields:
        The map, whose layers are ``raster-1`` then ``mesh-1``.
    """
    canvas = Map(crs=dataset.epsg)
    canvas.field(dataset)
    canvas.pcolormesh(dataset)
    yield canvas
    canvas.close()


def _refused_removal(figure, layer_id):
    """Return a figure that removes one drawn layer and then names a kind this tier does not draw.

    The removal runs before the refusal, so the rollback has to put back a layer it already took off the
    axes — which it can only do by drawing it again, and the question is where.

    Args:
        figure: The figure the map shows now.
        layer_id: The drawn layer the refused figure drops.

    Returns:
        The refused `FigureSpec`.
    """
    kept = tuple(held for held in figure.panels[0].layers if held != layer_id)
    panel = with_fields(figure.panels[0], layers=kept)
    return with_fields(
        figure,
        panels=(panel,),
        layers=figure.layers.remove(layer_id).add(LayerSpec("refused", "terrain")),
    )


def _text_layer(layer_id, crs):
    """Return a drawable text layer, the cheapest thing this tier really puts on an axes.

    A *label* rather than a second raster on purpose: it is the cheapest drawable thing this tier has — one
    ``Text``, no reprojection and no glyph — so a rollback test spends its time on the rollback. It used to
    be forced as well: until #313 a second raster took the first one's image off and the rollback had
    nothing recognisable to restore. Layers compose now, and the label is kept for the first reason.

    Args:
        layer_id: The id to give it.
        crs: The map's display CRS, recorded as the label's own so the point needs no reprojection — the
            fixture raster is in a UTM zone, and a lon/lat origin warps to infinity there and would be
            skipped as off-limb.

    Returns:
        The `LayerSpec`.
    """
    return LayerSpec(
        layer_id,
        "text",
        symbology=Symbology(
            props={"via": "text", "lon": 0.0, "lat": 0.0, "s": "here", "crs": crs}
        ),
    )


def _refused_figure(canvas):
    """Return a figure whose second new layer names a kind this tier does not draw.

    The drawable layer comes first so ``apply`` has to draw something before it refuses — otherwise there is
    nothing for a rollback to undo, and a renderer with no rollback at all passes the check.

    Args:
        canvas: The map whose figure is extended.

    Returns:
        A `FigureSpec` holding the map's layers, a drawable text layer, and an undrawable one.

    Note:
        The undrawable layer is put in the label's own band on purpose. `LayerTree.add` files a layer by
        band, and `FigureDiff.added` follows the tree's order — so a ``terrain`` layer, which belongs among
        the data, would otherwise come *before* the label and be refused with nothing yet drawn. The
        rollback checks below would then pass with nothing to roll back.
    """
    figure = canvas.figure_spec
    tree = figure.layers.add(_text_layer("also-drawn", canvas.crs)).add(
        LayerSpec("refused", "terrain", band="overlay")
    )
    return with_fields(figure, layers=tree)


def _without_raster(figure):
    """Return a figure with the fixture's one raster layer taken out of both the tree and the panel.

    The panel lists the layers it shows, so dropping a layer drops it from both — a figure that names a
    layer it no longer holds is refused by the spec.

    Args:
        figure: A figure holding ``raster-1``.

    Returns:
        The same figure without it.
    """
    panel = with_fields(figure.panels[0], layers=())
    return with_fields(figure, layers=figure.layers.remove("raster-1"), panels=(panel,))


def _artist_ids(canvas):
    """Return the identity of every artist the renderer holds, by layer id.

    A redraw removes a layer and adds it again under the same id, so a set of ids reads identically before
    and after; the artists it built do not.

    Args:
        canvas: The map to read.

    Returns:
        Layer id -> the ids of the artists drawn for it.
    """
    return {
        layer_id: tuple(id(artist) for artist in drawn.artists)
        for layer_id, drawn in canvas._renderer.drawn.items()
    }


def _collect_then_fail(axes, captured):
    """Draw one artist inside an `artists_added` block and then fail, keeping hold of its list.

    A helper rather than the body of the ``pytest.raises`` block: that block may hold one call that can
    raise (``tests/base/test_refusal_blocks.py``), and this needs three. The yielded list is handed out
    through `captured` because the block is left by an exception, which is the whole point of the check —
    the ``with`` statement's own target is gone by the time the caller reads it.

    Args:
        axes: The axes drawn on.
        captured: The list the collector's own list is appended to.

    Raises:
        RuntimeError: always, after drawing.
    """
    with artists_added(axes) as added:
        captured.append(added)
        axes.plot([1, 2], [1, 2])
        raise RuntimeError("failed after drawing")


class TestAKindThisTierDoesNotDraw:
    """A figure written for another backend should say so, not fail obscurely."""

    def test_it_is_refused_by_name(self):
        """``terrain`` is the 3-D tier's; the message names it rather than raising on a dict key."""
        with pytest.raises(KeyError, match="does not draw 'terrain'"):
            drawer_for("terrain")

    def test_the_refusal_lists_the_kinds_it_does_draw(self):
        """The caller needs to see the vocabulary to spot which name they meant."""
        with pytest.raises(KeyError) as caught:
            drawer_for("point_cloud")
        message = str(caught.value)
        assert "points" in message, message
        assert "raster" in message, message

    @pytest.mark.parametrize(
        ("kind", "recipe"),
        [(kind, recipe) for kind, rows in TABLE.recipes.items() for recipe in rows],
    )
    def test_every_recipe_runs_the_function_its_row_names(
        self, monkeypatch, kind, recipe
    ):
        """A misspelled row passes every check of the table, which never imports what it names.

        Args:
            monkeypatch: Used to stand a recorder in for the function, which must exist to be replaced.
            kind: The layer's kind.
            recipe: What the layer records under `via`.

        Test scenario:
            The recorder answers although other tests have drawn with the real function, so the tier does not keep
            what a row loaded the last time.
        """
        target = TABLE.recipes[kind][recipe].replace(":", ".")
        monkeypatch.setattr(target, lambda scene, data, layer: (scene, data, layer.id))
        layer = LayerSpec("x", kind, symbology=Symbology(props={"via": recipe}))
        assert drawer_for(kind)("scene", "data", layer) == ("scene", "data", "x")


class TestARecipeThisKindDoesNotHave:
    """The second key: a kind says *what* a layer is, ``via`` says how this tier built it."""

    def test_an_unknown_recipe_is_refused_naming_the_layers_kind(self, drawn_map):
        """A builder routed to a kind without recording how it draws it fails here, by name.

        Args:
            drawn_map: A map whose renderer is under test.
        """
        draw = drawer_for("choropleth")
        layer = LayerSpec(
            "x", "choropleth", symbology=Symbology(props={"via": "nonesuch"})
        )
        with pytest.raises(KeyError, match="records 'nonesuch' as how it was drawn"):
            draw(drawn_map, None, layer)

    def test_the_refusal_lists_the_recipes_that_kind_has(self, drawn_map):
        """Five builders draw a choropleth; the message has to show which names are available.

        Args:
            drawn_map: A map whose renderer is under test.
        """
        draw = drawer_for("choropleth")
        layer = LayerSpec(
            "x", "choropleth", symbology=Symbology(props={"via": "nonesuch"})
        )
        with pytest.raises(KeyError) as caught:
            draw(drawn_map, None, layer)
        message = str(caught.value)
        assert "voronoi" in message, message
        assert "quadtree" in message, message

    def test_a_recipe_belonging_to_another_kind_is_refused(self, drawn_map):
        """``imshow`` draws a raster; a choropleth has five recipes and none of them is that.

        Args:
            drawn_map: A map whose renderer is under test.

        Test scenario:
            One flat table keyed by kind alone would have drawn this — the kind resolves, and the recipe
            would never have been consulted. The two-level table is what makes it a refusal.
        """
        draw = drawer_for("choropleth")
        layer = LayerSpec(
            "x", "choropleth", symbology=Symbology(props={"via": "imshow"})
        )
        with pytest.raises(KeyError, match="'choropleth'"):
            draw(drawn_map, None, layer)

    def test_a_layer_with_no_symbology_at_all_is_refused_the_same_way(self, drawn_map):
        """A `LayerSpec` can reach a drawer without what its builder would have recorded.

        Args:
            drawn_map: A map whose renderer is under test.
        """
        draw = drawer_for("raster")
        layer = LayerSpec("x", "raster")
        with pytest.raises(KeyError, match="records None as how it was drawn"):
            draw(drawn_map, None, layer)


class TestTheOptionsADrawerReads:
    """A drawer hands matplotlib the caller's own keywords, held beside the layer rather than in it."""

    def test_a_held_keyword_comes_back_as_the_object_passed(self, dataset):
        """Not a copy and not a thawed look-alike: the object matplotlib reads is the caller's.

        Args:
            dataset: The raster drawn.
        """
        from matplotlib.colors import Normalize

        norm = Normalize(0.0, 10.0)
        canvas = Map(crs=dataset.epsg)
        canvas.field(dataset, norm=norm)
        layer = canvas.figure_spec.layers.get("raster-1")
        held = drawing_opts(canvas, layer)["norm"]
        canvas.close()
        assert held is norm, held

    def test_a_layer_the_scene_holds_nothing_for_reads_as_empty(self, drawn_map):
        """A decoration layer, or one described elsewhere, has no keywords here, and draws with defaults.

        Args:
            drawn_map: A map whose scene holds nothing for the layer asked about.
        """
        assert drawing_opts(drawn_map, LayerSpec("x", "graticule")) == {}

    def test_what_comes_back_is_a_copy(self, dataset):
        """A drawer pops and sets keys the way a builder used to on the caller's own keywords.

        Args:
            dataset: The raster drawn.
        """
        canvas = Map(crs=dataset.epsg)
        canvas.field(dataset, vmin=0.0)
        layer = canvas.figure_spec.layers.get("raster-1")
        drawing_opts(canvas, layer)["vmin"] = 99.0
        again = drawing_opts(canvas, layer)["vmin"]
        canvas.close()
        assert again == 0.0, "the held keywords were mutated"


class TestReconcilingTwoFigures:
    """``apply`` is how a map moves from one description to another."""

    def test_the_steps_run_in_the_order_of_the_new_figure(self):
        """Whatever brought a layer here, it is drawn in its place, and the id it takes is cleared first.

        Test scenario:
            The new figure puts an added layer under two that were there: one with other data and one whose colour
            key changed. Drawn sort by sort, the added one would come last, and a coastline over a new raster
            would meet a view the raster has not framed. A third layer only gets another label and takes no step.
        """
        steps = []

        class Recorder(Renderer):
            """A renderer that notes what it is asked to do."""

            def remove(self, layer_id):
                """Note a removal."""
                steps.append(("remove", layer_id))

            def draw_layer(self, figure, layer_id):
                """Note a draw."""
                steps.append(("draw", layer_id))

            def set_visible(self, layer_id, visible):
                """Note a switch."""
                steps.append(("show" if visible else "hide", layer_id))

        ramp = Encoding.by_field("color", "v")
        keyed = Symbology(
            encodings={"color": with_fields(ramp, guide=Guide(title="V"))}
        )
        moved = LayerSpec("moved", "text")
        key = LayerSpec("key", "text", symbology=Symbology(encodings={"color": ramp}))
        named = LayerSpec("named", "text")
        off = LayerSpec("off", "text", visible=False)
        on = LayerSpec("on", "text")
        before = (LayerSpec("gone", "text"), moved, key, named, off, on)
        after = (
            LayerSpec("new", "text"),
            with_fields(moved, kind="graticule"),
            with_fields(key, symbology=keyed),
            with_fields(named, label="Other"),
            with_fields(off, visible=True),
            with_fields(on, visible=False),
        )
        Recorder(object())._reconcile(
            *(
                FigureSpec(
                    panels=(
                        PanelSpec("main", layers=tuple(each.id for each in layers)),
                    ),
                    layers=LayerTree(layers),
                )
                for layers in (before, after)
            )
        )
        assert steps == [
            ("remove", "gone"),
            ("remove", "new"),
            ("draw", "new"),
            ("remove", "moved"),
            ("draw", "moved"),
            ("remove", "key"),
            ("draw", "key"),
            ("show", "off"),
            ("hide", "on"),
        ]

    def test_a_removed_layer_is_no_longer_drawn(self, drawn_map):
        """What the figure drops, the renderer drops — off the axes as well as out of its record.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        # The panel lists the layers it shows, so dropping a layer drops it from both — a figure that
        # named a layer it no longer holds is refused by the spec.
        panel = with_fields(figure.panels[0], layers=())
        emptied = with_fields(
            figure, layers=figure.layers.remove("raster-1"), panels=(panel,)
        )
        drawn_map._renderer.apply(figure, emptied)
        assert drawn_map._renderer.drawn == {}, drawn_map._renderer.drawn
        assert len(drawn_map.ax.images) == 0, "the artist is still on the axes"

    def test_a_removed_layer_leaves_the_colorbar_registry(self, drawn_map):
        """`Scene.layers` is what a colorbar is keyed to, so a stale entry would key it to nothing.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        panel = with_fields(figure.panels[0], layers=())
        emptied = with_fields(
            figure, layers=figure.layers.remove("raster-1"), panels=(panel,)
        )
        drawn_map._renderer.apply(figure, emptied)
        assert drawn_map.layers == [], drawn_map.layers

    def test_a_layer_whose_data_changed_is_drawn_again(self, drawn_map):
        """New data means new artists: a cleopatra glyph bakes its values into what it built.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        was = drawn_map._renderer.drawn["raster-1"].artist
        moved = with_fields(
            figure.layers.get("raster-1"),
            kind="mesh",
            symbology=Symbology(
                props={
                    **dict(figure.layers.get("raster-1").symbology.props),
                    "via": "pcolormesh",
                }
            ),
        )
        rebuilt = with_fields(figure, layers=figure.layers.replace(moved))
        drawn_map._renderer.apply(figure, rebuilt)
        assert drawn_map._renderer.drawn["raster-1"].artist is not was, (
            "the layer was not rebuilt"
        )

    def test_a_label_change_alone_does_not_reach_matplotlib(self, drawn_map):
        """``diff`` groups a label with a colormap; only one of them is drawn.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            The redraw guard shipped over the wrong collection on another tier, so a layer pointing at new
            data kept its old drawing while the figure advertised the new one. This is the cheap half of
            the same guard: a rename must cost nothing.
        """
        figure = drawn_map.figure_spec
        was = drawn_map._renderer.drawn["raster-1"].artist
        renamed = with_fields(figure.layers.get("raster-1"), label="something else")
        relabelled = with_fields(figure, layers=figure.layers.replace(renamed))
        drawn_map._renderer.apply(figure, relabelled)
        assert drawn_map._renderer.drawn["raster-1"].artist is was, (
            "a rename redrew the layer"
        )

    def test_a_style_change_does_reach_matplotlib(self, drawn_map):
        """The other half of the same guard: what the drawer reads must trigger a redraw.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        was = drawn_map._renderer.drawn["raster-1"].artist
        layer = figure.layers.get("raster-1")
        restyled = with_fields(
            figure,
            layers=figure.layers.replace(
                with_fields(
                    layer,
                    symbology=Symbology(
                        props={**dict(layer.symbology.props), "cmap": "plasma"}
                    ),
                )
            ),
        )
        drawn_map._renderer.apply(figure, restyled)
        drawn = drawn_map._renderer.drawn["raster-1"]
        assert drawn.artist is not was, "a restyle must redraw"
        assert drawn.artist.get_cmap().name == "plasma", drawn.artist.get_cmap().name

    def test_an_added_layer_is_drawn(self, drawn_map):
        """The fourth arm of the reconciliation, so the other three are not the whole story.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        added = with_fields(
            figure, layers=figure.layers.add(_text_layer("label", drawn_map.crs))
        )
        drawn_map._renderer.apply(figure, added)
        assert "label" in drawn_map._renderer.drawn, sorted(drawn_map._renderer.drawn)

    def test_a_hidden_layer_is_hidden_on_the_axes(self, drawn_map):
        """Visibility is the one change that does not rebuild anything.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        hidden = with_fields(
            figure, layers=figure.layers.set_visible("raster-1", False)
        )
        drawn_map._renderer.apply(figure, hidden)
        assert drawn_map.ax.images[-1].get_visible() is False

    def test_a_shown_layer_comes_back(self, drawn_map):
        """And the way back, so the toggle is not one-directional.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        hidden = with_fields(
            figure, layers=figure.layers.set_visible("raster-1", False)
        )
        drawn_map._renderer.apply(figure, hidden)
        drawn_map._renderer.apply(hidden, figure)
        assert drawn_map.ax.images[-1].get_visible() is True

    def test_a_layer_only_one_figure_holds_is_treated_as_a_redraw(self, drawn_map):
        """``restyled`` names only ids both figures hold, so this is about a direct call.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        added = with_fields(
            figure, layers=figure.layers.add(LayerSpec("later", "points"))
        )
        assert Renderer._reaches_matplotlib(figure, added, "later") is True


class TestARefusalLeavesTheAxesAsItFoundThem:
    """``apply`` draws layer by layer, so a refusal can come after something was already drawn."""

    def test_a_refused_apply_rolls_the_record_back(self, drawn_map):
        """Rolling back only the caller's description would leave a record no figure owns.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            The figure below holds a drawable layer *and then* an undrawable one, so the renderer really
            draws before it refuses. The companion test below shows the partial draw is genuinely there
            without the rollback, so this is not passing because nothing happened.
        """
        held = _artist_ids(drawn_map)
        figure = drawn_map.figure_spec
        refused = _refused_figure(drawn_map)
        with pytest.raises(KeyError):
            drawn_map._renderer.apply(figure, refused)
        after = _artist_ids(drawn_map)
        assert after == held, (
            f"a refused change left {sorted(after)} behind, was {sorted(held)}"
        )

    def test_a_refused_apply_takes_its_artists_off_the_axes(self, drawn_map):
        """This tier mutates a live axes, so a rollback the web tier can do with a dict is not enough.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            The refused figure's drawable half is a text label, so the count below is the count of what
            the refused change put on the axes and nothing else.
        """
        held = len(drawn_map.ax.texts)
        figure = drawn_map.figure_spec
        refused = _refused_figure(drawn_map)
        with pytest.raises(KeyError):
            drawn_map._renderer.apply(figure, refused)
        assert len(drawn_map.ax.texts) == held, (
            f"{len(drawn_map.ax.texts)} labels on the axes, {held} before the refusal"
        )

    def test_the_rollback_is_what_removes_the_partial_draw(self, drawn_map):
        """Without the ``try``/``except``, the record and the axes keep a layer the figure does not.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            ``apply`` is ``_reconcile`` wrapped in a rollback. Calling the inner method is the same run
            with the rollback removed, which is how the check above is shown to have teeth: this asserts
            the half-drawn state exists, so restoring the wrapper is what makes it go away.
        """
        figure = drawn_map.figure_spec
        refused = _refused_figure(drawn_map)
        with pytest.raises(KeyError):
            drawn_map._renderer._reconcile(figure, refused)
        assert "also-drawn" in drawn_map._renderer.drawn, sorted(
            drawn_map._renderer.drawn
        )

    def test_a_refused_apply_calls_back_once_before_it_draws_the_old_layers(
        self, drawn_map
    ):
        """`on_refusal` runs between the refusal and the rollback, and only once.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            The callback writes down what the renderer holds at the moment it is called. The refused
            figure's drawable label is still there, so the rollback has not run yet, and it is gone
            afterwards, so the rollback ran after the callback. A caller that has to put the scene's
            own state back for the old layers to draw as they did depends on exactly that order.
        """
        seen = []

        def note():
            """Write down which layers the renderer holds at the moment it is called."""
            seen.append(sorted(drawn_map._renderer.drawn))

        held = _artist_ids(drawn_map)
        figure = drawn_map.figure_spec
        refused = _refused_figure(drawn_map)
        with pytest.raises(KeyError):
            drawn_map._renderer.apply(figure, refused, on_refusal=note)
        assert seen == [["also-drawn", "raster-1"]], seen
        assert _artist_ids(drawn_map) == held, sorted(_artist_ids(drawn_map))

    def test_a_change_that_draws_does_not_call_back(self, drawn_map):
        """`on_refusal` is for a refusal: a figure the renderer draws leaves it uncalled.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            The figure adds one drawable label. It is drawn, and the callback, which would undo what
            its caller changed for this very figure, is never run.
        """
        seen = []

        def note():
            """Write down that it was called."""
            seen.append("called")

        figure = drawn_map.figure_spec
        added = with_fields(
            figure,
            layers=figure.layers.add(_text_layer("also-drawn", drawn_map.crs)),
        )
        drawn_map._renderer.apply(figure, added, on_refusal=note)
        assert seen == [], seen
        assert "also-drawn" in drawn_map._renderer.drawn, sorted(
            drawn_map._renderer.drawn
        )

    def test_a_restored_layer_is_drawn_again_rather_than_re_attached(self, drawn_map):
        """Matplotlib unlinks a removed artist, so a rollback of a *removal* has to redraw it.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            The refused figure below removes the drawn layer and then names one this tier cannot draw, so
            the rollback has to put back something it has already taken off the axes.
        """
        figure = drawn_map.figure_spec
        panel = with_fields(figure.panels[0], layers=())
        refused = with_fields(
            figure,
            panels=(panel,),
            layers=figure.layers.remove("raster-1").add(
                LayerSpec("refused", "terrain")
            ),
        )
        held = drawn_map._renderer.drawn["raster-1"].artist
        with pytest.raises(KeyError):
            drawn_map._renderer.apply(figure, refused)
        assert "raster-1" in drawn_map._renderer.drawn, sorted(
            drawn_map._renderer.drawn
        )
        assert len(drawn_map.ax.images) == 1, len(drawn_map.ax.images)
        # The artist matplotlib unlinked is gone for good, so a restored layer is a *new* one. Without
        # this the check passed for a rollback that re-attached the old artist, which matplotlib does not
        # support and which leaves the layer's transform stack behind.
        assert drawn_map._renderer.drawn["raster-1"].artist is not held

    def test_a_restored_layer_keeps_its_place_in_the_record(self, layered_map):
        """The renderer's record is in draw order, so a restored layer goes back where it was, not last.

        Args:
            layered_map: A map with a raster under a mesh.
        """
        figure = layered_map.figure_spec
        refused = _refused_removal(figure, "raster-1")
        with pytest.raises(KeyError):
            layered_map._renderer.apply(figure, refused)
        assert list(layered_map._renderer.drawn) == ["raster-1", "mesh-1"]

    def test_a_restored_layer_keeps_its_place_in_the_colorbar_registry(
        self, layered_map
    ):
        """``colorbar()`` keys ``layers[-1]``, so a restored layer appended last re-keys the default.

        Args:
            layered_map: A map with a raster under a mesh.
        """
        figure = layered_map.figure_spec
        refused = _refused_removal(figure, "raster-1")
        with pytest.raises(KeyError):
            layered_map._renderer.apply(figure, refused)
        drawn = layered_map._renderer.drawn
        assert [mappable for _, mappable in layered_map.layers] == [
            drawn["raster-1"].artist,
            drawn["mesh-1"].artist,
        ], layered_map.layers
        layered_map.colorbar()
        assert layered_map._renderer.drawn["mesh-1"].guides[0].mappable is (
            layered_map._renderer.drawn["mesh-1"].artist
        ), "the default colour key was drawn for the wrong layer"

    def test_a_restored_layer_is_drawn_where_it_was(self, dataset):
        """Between artists of one z-order, matplotlib draws in insertion order, so that is restored too.

        Args:
            dataset: The raster drawn twice, once under the other.

        Test scenario:
            Two field images share a z-order, so the bottom one is drawn first only because it was added
            first. A rollback that re-adds it last paints it over the image that was on top of it.
        """
        canvas = Map(crs=dataset.epsg)
        canvas.field(dataset)
        canvas.field(dataset)
        figure = canvas.figure_spec
        refused = _refused_removal(figure, "raster-1")
        with pytest.raises(KeyError):
            canvas._renderer.apply(figure, refused)
        owner = {
            id(artist): layer_id
            for layer_id, drawn in canvas._renderer.drawn.items()
            for artist in drawn.artists
        }
        painted = sorted(
            canvas.ax.get_children(), key=lambda artist: artist.get_zorder()
        )
        order = [owner[id(artist)] for artist in painted if id(artist) in owner]
        canvas.close()
        assert order == ["raster-1", "raster-2"], order

    def test_a_refused_builder_call_describes_nothing(self, dataset, monkeypatch):
        """The same guarantee one level up: a drawer that raises must not leave a named layer behind.

        Args:
            dataset: The raster the builder draws.
            monkeypatch: Used to make the drawer fail the way a broken description would.
        """
        from digitalearth.static.builders import raster

        def refuse(_scene, _data, _layer):
            """Refuse to draw, whatever it is handed.

            Args:
                _scene: The map being drawn on, unread.
                _data: The raster, unread.
                _layer: The layer's description, unread.

            Raises:
                ValueError: always.
            """
            raise ValueError("this description cannot be drawn")

        monkeypatch.setattr(raster, "draw_field", refuse)
        canvas = Map(crs=dataset.epsg)
        with pytest.raises(ValueError, match="cannot be drawn"):
            canvas.field(dataset)
        assert canvas.layer_ids == [], canvas.layer_ids
        canvas.close()


class TestADrawerThatFailsPartWay:
    """A drawer can put artists on the axes and then raise; nothing it left may outlive the refusal.

    The description is already dropped again on a failure (`Scene._draw`), so anything the drawer left on
    the axes or in the colorbar registry is an artist no layer owns — the first defect the shared renderer
    contract names.
    """

    def test_a_glyph_that_raises_after_drawing_leaves_no_image(
        self, drawn_map, dataset, monkeypatch
    ):
        """The review's own reproduction: ``ArrayGlyph.plot`` draws its image and then fails.

        Args:
            drawn_map: A map with one drawn raster.
            dataset: The raster drawn a second time.
            monkeypatch: Used to make the glyph fail after it has drawn.
        """
        from cleopatra.glyphs.gridded.array_glyph import ArrayGlyph

        plot = ArrayGlyph.plot

        def draws_then_fails(self, *args, **kwargs):
            """Draw the image, then fail the way a glyph erroring on its colorbar would.

            Args:
                self: The glyph.
                *args: Forwarded to the real ``plot``.
                **kwargs: Forwarded to the real ``plot``.

            Raises:
                RuntimeError: always, after drawing.
            """
            plot(self, *args, **kwargs)
            raise RuntimeError("failed after drawing")

        monkeypatch.setattr(ArrayGlyph, "plot", draws_then_fails)
        with pytest.raises(RuntimeError, match="after drawing"):
            drawn_map.field(dataset)
        painted = list(drawn_map.ax.images)
        assert painted == [drawn_map._renderer.drawn["raster-1"].artist], painted

    def test_a_drawer_that_raises_after_registering_leaves_no_colorbar_entry(
        self, dataset, monkeypatch
    ):
        """A drawer that fails after `_render_glyph` registered its mappable must take the entry back.

        Args:
            dataset: The raster drawn twice.
            monkeypatch: Used to make the field drawer fail once it has drawn.
        """
        from digitalearth.static.builders import raster

        draw_field = raster.draw_field

        def draws_then_fails(scene, data, layer):
            """Draw the field completely, then fail.

            Args:
                scene: The map being drawn on.
                data: The raster.
                layer: The layer's description.

            Raises:
                RuntimeError: always, after drawing.
            """
            draw_field(scene, data, layer)
            raise RuntimeError("failed after drawing")

        canvas = Map(crs=dataset.epsg)
        canvas.field(dataset)
        monkeypatch.setattr(raster, "draw_field", draws_then_fails)
        with pytest.raises(RuntimeError, match="after drawing"):
            canvas.field(dataset)
        kept = canvas._renderer.drawn["raster-1"].artist
        registered = [mappable for _, mappable in canvas.layers]
        painted = list(canvas.ax.images)
        canvas.close()
        assert registered == [kept], registered
        assert painted == [kept], painted

    def test_the_collector_names_what_a_failing_block_drew(self):
        """`artists_added` fills its list on the early exit too (SonarCloud S9152).

        Test scenario:
            The block draws one line and then raises. The collector's list is the only record of what
            reached the axes, so it has to be filled on the way out of a failing block as well — a
            ``yield`` outside ``try``/``finally`` left it empty, and a caller with an empty list has a
            half-drawn layer it cannot take off again.
        """
        canvas = Map()
        captured: list = []
        with pytest.raises(RuntimeError, match="after drawing"):
            _collect_then_fail(canvas.ax, captured)
        drew = list(canvas.ax.lines)
        canvas.close()
        assert captured[0] == drew, (
            f"the collector recorded {captured[0]} for a block that drew {drew}"
        )


class TestAGraticuleOwnsTheLinesTheFramePutOnTheAxes:
    """A graticule is the one decoration layer that did not own what it drew.

    Its lines are computed when the layer is described and put on the axes later, by the projection frame —
    so the record the drawer returned carried no artists, and hiding or removing the layer reached nothing
    (round 2, N5). The frame hands them over once it has drawn them; the boundary patch is the *frame's*,
    not the graticule's, and stays out of the layer.
    """

    @staticmethod
    def _framed_globe():
        """Return an orthographic globe with a graticule, framed.

        Returns:
            The map, with the projection frame already applied.
        """
        canvas = Map(crs=projections.orthographic(-9, 39), globe=True)
        canvas.graticule(lon_step=30.0, lat_step=30.0)
        canvas.render()
        return canvas

    def test_the_layer_owns_one_artist_per_line(self):
        """What the frame drew for this layer is what the layer holds."""
        canvas = self._framed_globe()
        owned = len(canvas._renderer.drawn["graticule-1"].artists)
        expected = len(canvas._graticule_lines)
        canvas.close()
        assert owned == expected, (owned, expected)

    def test_hiding_a_graticule_hides_its_lines(self):
        """``set_visible`` toggles the artists the layer owns, which used to be none of them."""
        canvas = self._framed_globe()
        canvas._renderer.set_visible("graticule-1", False)
        shown = {line.get_visible() for line in canvas.ax.lines}
        canvas.close()
        assert shown == {False}, shown

    def test_hiding_a_graticule_leaves_the_projection_boundary_drawn(self):
        """The boundary patch belongs to the frame, not to the graticule layer."""
        canvas = self._framed_globe()
        canvas._renderer.set_visible("graticule-1", False)
        framed = [patch.get_visible() for patch in canvas.ax.patches]
        canvas.close()
        assert framed == [True], framed

    def test_removing_a_graticule_takes_its_lines_off_the_axes(self):
        """``remove`` reaches the same artists, so the grid really goes."""
        canvas = self._framed_globe()
        canvas._renderer.remove("graticule-1")
        left = len(canvas.ax.lines)
        attached = len(canvas.ax.patches)
        canvas.close()
        assert left == 0, left
        assert attached == 1, attached

    def test_a_frame_after_a_reset_hands_the_lines_to_nobody(self):
        """An animation frame drops the renderer's record while the remembered graticule id survives.

        Test scenario:
            ``_reset_layers`` replaces the renderer between frames — the artists went with the cleared
            axes, so what it held is stale rather than removable — but ``_graticule_lines`` and
            ``_graticule_id`` are scene state and outlive it. The next frame's projection frame therefore
            draws the grid and then tries to hand it to a layer the new renderer never drew, which is a
            ``KeyError`` on every frame of every animated globe if the handover assumes a record is there.
        """
        canvas = self._framed_globe()
        canvas._reset_layers()
        canvas._framed = False
        patch = canvas._apply_frame()
        drawn = sorted(canvas._renderer.drawn)
        lines = len(canvas.ax.lines)
        canvas.close()
        assert patch is not None, "the frame itself must still be applied"
        assert drawn == [], (
            f"the reset renderer must be left holding nothing; got {drawn}"
        )
        assert lines > 0, "the grid must still be drawn, it is only unowned"


class TestAFailingGraticuleLeavesNothingBehind:
    """``graticule()`` is the one builder outside ``Scene._draw``'s undo funnel, and needs the same undo.

    The bypass is deliberate: a second call *replaces* the layer the map already has rather than adding
    one, and the funnel only knows how to add. The rollback went with it, so a refused call left the figure
    naming a layer nothing drew — the invariant ``Scene._draw``'s own docstring states — and a refused
    *replacement* rewrote the description of a graticule that was still on the axes (round 2, M1).

    The step these tests refuse with is now rejected one stage **earlier** — ``graticule()`` refuses a step
    that is not a finite number of degrees greater than zero by the keyword that carried it, before the
    layer is described (review R2-L4), where it used to reach the projection and divide by zero. So the
    refusal is a ``ValueError`` rather than a ``ZeroDivisionError``, and each claim below holds because
    there was never a description to put back rather than because the rollback put one back. The rollback
    itself stays: it still guards every other way a drawer can fail after the layer is described.
    """

    def test_a_refused_graticule_is_not_in_the_figure(self):
        """A spacing of zero is refused by name before the layer is described; nothing is left over."""
        canvas = Map(crs=4326)
        with pytest.raises(ValueError):
            canvas.graticule(lon_step=0)
        described = canvas.layer_ids
        canvas.close()
        assert described == [], described

    def test_a_refused_graticule_leaves_the_renderer_owning_nothing(self):
        """The other spacing is refused the same way, and the renderer must record neither."""
        canvas = Map(crs=4326)
        with pytest.raises(ValueError):
            canvas.graticule(lat_step=0)
        recorded = sorted(canvas._renderer.drawn)
        canvas.close()
        assert recorded == [], recorded

    def test_a_refused_graticule_leaves_the_map_pointing_at_no_graticule(self):
        """The map remembers its graticule so a later call replaces it; a refused one must not be it."""
        canvas = Map(crs=4326)
        with pytest.raises(ValueError):
            canvas.graticule(lon_step=0)
        pointer = canvas._graticule_id
        canvas.close()
        assert pointer is None, pointer

    def test_a_graticule_after_a_refused_one_is_the_only_one_described(self):
        """A caller who watches one fail and asks again gets one graticule, not a ghost beside it."""
        canvas = Map(crs=4326)
        with pytest.raises(ValueError):
            canvas.graticule(lon_step=0)
        canvas.graticule(lon_step=30.0)
        described = canvas.layer_ids
        canvas.close()
        assert len(described) == 1, described

    def test_a_refused_replacement_keeps_the_first_graticules_description(self):
        """The replace branch: what the map draws is still the 30-degree grid, so the figure must say so."""
        canvas = Map(crs=4326)
        canvas.graticule(lon_step=30.0)
        described = canvas.layer_ids[0]
        with pytest.raises(ValueError):
            canvas.graticule(lon_step=0)
        spacing = canvas.figure_spec.layers.get(described).symbology.props["lon_step"]
        canvas.close()
        assert spacing == 30.0, spacing

    def test_a_refused_replacement_keeps_the_lines_the_map_is_drawing(self):
        """The description and the grid on the axes have to name the same graticule after a refusal."""
        canvas = Map(crs=4326)
        canvas.graticule(lon_step=30.0)
        drawing = canvas._graticule_lines
        with pytest.raises(ValueError):
            canvas.graticule(lat_step=0)
        kept = canvas._graticule_lines is drawing
        canvas.close()
        assert kept, "the refused replacement changed what the map draws"


class TestApplyDrawsAndDoesNotDescribe:
    """``apply`` reconciles this renderer's record and the axes; the description is ``_change``'s to install.

    The split is deliberate rather than a limitation. :meth:`Scene._change` calls ``apply`` and installs the
    scene's layer tree and sources only once it has returned, which is what makes "a figure the tier refuses
    is never one it reports" true of the six public layer-management methods. Pinning the halves separately is
    what keeps the checks around them honest — a test that asserted the map "still reports the figure it can
    draw" after a *refused* ``apply`` passed whatever ``apply`` did, because ``apply`` does not touch what the
    map reports either way.
    """

    def test_a_successful_apply_does_not_change_what_the_map_reports(self, drawn_map):
        """The layer is drawn and recorded; the map's own description stays as it was.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            A caller may hand ``apply`` a figure of their own — the conformance adapter did until order 23 —
            and that must not leave the map describing something nobody asked it to draw. The description
            moves through :meth:`Scene._change` and nowhere else.
        """
        figure = drawn_map.figure_spec
        added = with_fields(
            figure, layers=figure.layers.add(_text_layer("label", drawn_map.crs))
        )
        drawn_map._renderer.apply(figure, added)
        assert "label" in drawn_map._renderer.drawn, sorted(drawn_map._renderer.drawn)
        assert drawn_map.figure_spec == figure, "the map's description followed `apply`"


class TestRemovingALayer:
    """Removal is the one operation that has to reach three places at once."""

    def test_removing_an_id_nothing_drew_is_quiet(self, drawn_map):
        """A caller may remove a layer the tier declined to draw.

        Args:
            drawn_map: A map with one drawn layer.
        """
        drawn_map._renderer.remove("never-drawn")
        assert sorted(drawn_map._renderer.drawn) == ["raster-1"]

    def test_removing_the_same_layer_twice_is_quiet(self, drawn_map):
        """Removal is idempotent, so a reconcile that overlaps a manual removal is safe.

        Args:
            drawn_map: A map with one drawn layer.
        """
        drawn_map._renderer.remove("raster-1")
        drawn_map._renderer.remove("raster-1")
        assert drawn_map._renderer.drawn == {}

    def test_removing_a_layer_keeps_the_data_a_captured_figure_names(self, drawn_map):
        """A figure captured before the removal still names the source, so the source has to stay open.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            The object table is process-global and holds strong references, but it is ``close()`` that
            lets it go — the caller saying they are finished with every figure the map produced. Forgetting
            on removal made each such figure dangle, which the web tier already fixed on purpose.
        """
        captured = drawn_map.figure_spec
        drawn_map._renderer.remove("raster-1")
        assert captured.sources["raster-1"].open() is not None

    def test_a_captured_figure_still_opens_after_apply_removes_its_layer(
        self, drawn_map
    ):
        """``apply`` removing a layer must not forget what the figure it came from still names.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        drawn_map._renderer.apply(figure, _without_raster(figure))
        assert figure.sources["raster-1"].open() is not None

    def test_re_applying_a_captured_figure_after_a_removal_draws_it_again(
        self, drawn_map
    ):
        """Undo is the same ``apply`` the other way round, and it needs the source the removal dropped.

        Args:
            drawn_map: A map with one drawn layer.
        """
        figure = drawn_map.figure_spec
        emptied = _without_raster(figure)
        drawn_map._renderer.apply(figure, emptied)
        drawn_map._renderer.apply(emptied, figure)
        assert list(drawn_map._renderer.drawn) == ["raster-1"]
        assert len(drawn_map.ax.images) == 1, len(drawn_map.ax.images)

    def test_a_reconcile_keeps_the_data_until_the_change_is_through(self, drawn_map):
        """A rollback redraws from the old figure, so its sources cannot be dropped as it goes.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            The refused figure removes the drawn layer, so the removal really runs before the refusal —
            and the rollback that follows has to be able to open the source again.
        """
        uri = drawn_map.figure_spec.sources["raster-1"].uri
        figure = drawn_map.figure_spec
        panel = with_fields(figure.panels[0], layers=())
        refused = with_fields(
            figure,
            panels=(panel,),
            layers=figure.layers.remove("raster-1").add(
                LayerSpec("refused", "terrain")
            ),
        )
        with pytest.raises(KeyError):
            drawn_map._renderer.apply(figure, refused)
        assert uri.split(":", 1)[1] in _OBJECTS, "the rollback could not have redrawn"


class TestTheSceneLetsGoOfWhatItRegistered:
    """A tier that registers a caller's data must forget it, or it leaks for the life of the process."""

    def test_closing_forgets_every_source_the_scene_held(self, dataset):
        """`close` is the caller saying they are finished with the figure's data.

        Args:
            dataset: The raster drawn and then forgotten.
        """
        canvas = Map(crs=dataset.epsg)
        canvas.field(dataset)
        key = canvas.figure_spec.sources["raster-1"].uri.split(":", 1)[1]
        canvas.close()
        assert key not in _OBJECTS, f"{key} outlived the scene that registered it"

    def test_closing_twice_is_quiet(self, dataset):
        """Closing is a lifecycle call, and one that refused a second call would be a trap.

        Args:
            dataset: The raster drawn before the two closes.
        """
        canvas = Map(crs=dataset.epsg)
        canvas.field(dataset)
        canvas.close()
        canvas.close()
        assert canvas.figure_spec.layers.ids == ("raster-1",)

    def test_a_with_block_closes_the_scene(self, dataset):
        """``__exit__`` closes rather than only shutting the figure, so the two cannot drift.

        Args:
            dataset: The raster drawn inside the block.
        """
        with Map(crs=dataset.epsg) as canvas:
            canvas.field(dataset)
            key = canvas.figure_spec.sources["raster-1"].uri.split(":", 1)[1]
        assert key not in _OBJECTS, f"{key} outlived the with block"

    def test_a_with_block_still_closes_the_figure(self, dataset):
        """The behaviour ``__exit__`` had before it grew a second job.

        Args:
            dataset: The raster drawn inside the block.
        """
        import matplotlib.pyplot as plt

        with Map(crs=dataset.epsg) as canvas:
            canvas.field(dataset)
            number = canvas.fig.number
        assert plt.fignum_exists(number) is False

    def test_a_scene_that_drew_nothing_closes_quietly(self):
        """A figure with no layers has nothing to forget, and must not make that an error."""
        canvas = Map()
        canvas.close()
        assert canvas.layer_ids == []


class TestWhatADrawerNeedsThatAFigureCannotCarry:
    """A clip boundary is a geometry and a credential is a secret; neither belongs in a symbology."""

    def test_a_clip_boundary_travels_with_the_scene(self):
        """It is held under the layer's id rather than written into the description."""
        features = FeatureCollection.read_file("tests/data/points.geojson")
        canvas = Map(crs=features.epsg)
        canvas.voronoi(features, column="fid", clip=features.geometry.buffer(5000.0))
        held = canvas._layer_keys[canvas.layer_ids[-1]]
        assert held is not None, canvas._layer_keys
        assert (
            "clip"
            not in canvas.figure_spec.layers.get(canvas.layer_ids[-1]).symbology.props
        )
        canvas.close()

    def test_removing_the_layer_keeps_its_key(self):
        """A captured figure re-applied after the removal redraws the layer, and its drawer reads the key."""
        features = FeatureCollection.read_file("tests/data/points.geojson")
        canvas = Map(crs=features.epsg)
        canvas.quadtree(features, nmax=1)
        layer_id = canvas.layer_ids[-1]
        canvas._renderer.remove(layer_id)
        assert layer_id in canvas._layer_keys, canvas._layer_keys
        canvas.close()

    def test_closing_forgets_the_key(self):
        """``close()`` is where a map lets go of what it held for its layers, the key included."""
        features = FeatureCollection.read_file("tests/data/points.geojson")
        canvas = Map(crs=features.epsg)
        canvas.quadtree(features, nmax=1)
        canvas.close()
        assert canvas._layer_keys == {}, canvas._layer_keys


class TestWhereTheRendererPutsALayer:
    """``band_for`` is how a layer that names no band still finds its place in the stack."""

    def test_band_for_prefers_the_layer_s_own_band(self, drawn_map):
        """A backdrop is the ``raster`` kind drawn somewhere other than where that kind goes.

        Args:
            drawn_map: A map whose renderer answers the question.
        """
        layer = LayerSpec("x", "raster", band="underlay")
        assert drawn_map._renderer.band_for(layer) == "underlay"

    def test_band_for_falls_back_to_the_kind_s_band(self, drawn_map):
        """Most layers declare none, and the registry is what decides for them.

        Args:
            drawn_map: A map whose renderer answers the question.
        """
        layer = LayerSpec("x", "raster")
        assert drawn_map._renderer.band_for(layer) == band_of("raster")

    def test_the_two_answers_are_not_the_same_answer(self, drawn_map):
        """Otherwise the preference above would be untestable.

        Args:
            drawn_map: A map whose renderer answers the question.
        """
        own = drawn_map._renderer.band_for(LayerSpec("x", "raster", band="underlay"))
        assert own != band_of("raster")


class TestEveryDeclaredKindIsDrawnFromItsDescription:
    """The static tier finished its seam in one step, and that is worth pinning rather than assuming."""

    def test_nothing_is_declared_that_is_not_drawn(self):
        """A kind the tier advertises and cannot draw is a refusal a caller cannot predict."""
        undrawn = sorted(set(CAPABILITIES.kinds) - set(DRAWN_KINDS))
        assert undrawn == [], f"{undrawn} are declared but drawn the old way"

    def test_nothing_is_drawn_that_is_not_declared(self):
        """And the other direction: the refusal message would name a false vocabulary."""
        undeclared = sorted(set(DRAWN_KINDS) - set(CAPABILITIES.kinds))
        assert undeclared == [], f"{undeclared} are drawn without being declared"

    def test_every_kind_resolves_to_a_drawer(self):
        """A kind on the list with no drawer raises a bare `KeyError` far from the cause."""
        unresolved = [kind for kind in DRAWN_KINDS if drawer_for(kind) is None]
        assert unresolved == [], unresolved


class TestWhatADrawerHandsBack:
    """`DrawnLayer` is the one shape every drawer answers in, whatever it put on the axes."""

    def test_a_layer_with_no_artists_is_still_a_drawn_layer(self):
        """A graticule's lines are drawn by the projection frame, long after the layer is."""
        assert DrawnLayer().artists == ()

    def test_hiding_a_layer_with_no_artists_is_quiet(self, drawn_map):
        """So a figure that hides a graticule does not have to special-case it.

        Args:
            drawn_map: A map whose renderer is under test.
        """
        drawn_map._renderer._drawn["empty"] = DrawnLayer()
        drawn_map._renderer.set_visible("empty", False)
        assert "empty" in drawn_map._renderer.drawn

    def test_an_artist_already_off_the_axes_is_removed_quietly(self, drawn_map):
        """Matplotlib answers a **second** removal with `ValueError`; a reconcile must survive it.

        Args:
            drawn_map: A map whose renderer is under test.

        Test scenario:
            A real artist, taken off the axes behind the renderer's back — which is what a caller calling
            ``artist.remove()`` themselves, or a cleopatra render that cleared the axes, leaves behind.
            An object that was never an artist raises `AttributeError` instead, so a test using one cannot
            reach the `ValueError` branch at all.
        """
        held = drawn_map._renderer.drawn["raster-1"].artist
        held.remove()
        drawn_map._renderer.remove("raster-1")
        assert "raster-1" not in drawn_map._renderer.drawn

    def test_an_object_that_was_never_an_artist_is_removed_quietly_too(self, drawn_map):
        """The other branch: a mappable a glyph built but never added has no ``remove`` at all.

        Args:
            drawn_map: A map whose renderer is under test.
        """
        stray = np.array([1.0, 2.0])  # not an artist at all
        drawn_map._renderer._drawn["stray"] = DrawnLayer(artist=stray, artists=(stray,))
        drawn_map._renderer.remove("stray")
        assert "stray" not in drawn_map._renderer.drawn


class TestALayerDescribedAsHidden:
    """Visibility is part of a description, so a layer drawn *from* one has to arrive hidden."""

    def test_a_layer_added_hidden_is_hidden_as_it_is_drawn(self, drawn_map):
        """A new layer is `added`, never `hidden`, so only `draw_layer` can apply its visibility.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            `diff` reports a layer that is new *and* hidden under `added` alone — there is no earlier
            figure for it to have been visible in. Reconciling the two figures therefore draws it and
            never reaches the `hidden` arm, so a renderer that reads visibility only from the diff paints
            a layer the figure says is switched off.
        """
        figure = drawn_map.figure_spec
        tree = figure.layers.add(_text_layer("label", drawn_map.crs)).set_visible(
            "label", False
        )
        drawn_map._renderer.apply(figure, with_fields(figure, layers=tree))
        assert drawn_map.ax.texts[-1].get_visible() is False, (
            "a layer whose description says it is hidden must not be painted when it is drawn"
        )

    def test_toggling_a_layer_nothing_was_drawn_for_is_quiet(self, drawn_map):
        """`set_visible` is called with whatever a figure names, including ids that never drew.

        Args:
            drawn_map: A map with one drawn layer.

        Test scenario:
            A figure can name a layer this renderer skipped — an off-limb raster, a far-side label — and
            `apply` still routes its `shown`/`hidden` ids here. Reading `self._drawn[layer_id].artists`
            without the guard turns that into an `AttributeError` on `None`, and takes the rest of the
            reconciliation with it.
        """
        drawn_map._renderer.set_visible("never-drawn", False)
        assert drawn_map.ax.images[-1].get_visible() is True, (
            "an id nothing was drawn for must be ignored, not applied to another layer"
        )


class TestACustomLayerWhoseObjectIsNotHere:
    """`draw_custom` answers a missing object with the scene's own skip-or-raise policy."""

    def test_a_strict_scene_re_raises_rather_than_skipping_it(self):
        """``strict=True`` is the caller asking to hear about a layer that drew nothing.

        Test scenario:
            The non-strict arm logs and returns `None`, which a strict scene must not do: a custom layer
            is the one kind a description cannot rebuild, so silently dropping it under `strict` hides
            exactly the case the flag exists to surface.
        """
        scene = Scene(strict=True)
        try:
            scene._add_layer(None, "an artist the caller drew")
            scene._held_objects.clear()
            figure = scene.figure_spec
            with pytest.raises(MissingObject, match="custom-1"):
                scene._renderer.draw_layer(figure, "custom-1")
        finally:
            scene.close()


class TestTheGuardsARollbackLeansOn:
    """The rollback's own edge cases: nothing to move, no artist list, nothing restored."""

    @pytest.mark.parametrize(
        "moved_block, old_artists",
        [
            pytest.param(False, True, id="the-re-draw-added-nothing"),
            pytest.param(True, False, id="the-layer-owned-no-artists"),
        ],
    )
    def test_a_layer_with_nothing_to_move_leaves_the_paint_order_alone(
        self, moved_block, old_artists
    ):
        """`_reinsert` is handed both of these by a real rollback, and neither names a position.

        Args:
            moved_block: Whether the re-draw put anything on the axes.
            old_artists: Whether the layer owned artists before it was taken off.

        Test scenario:
            A graticule owns no artists, and a drawer whose re-draw declined added none — so
            ``positions`` is empty and ``order[positions[-1] + 1:]`` is an `IndexError` on an otherwise
            successful rollback. Both arms must leave the axes' live list exactly as they found it.
        """
        first, old, last, moved = object(), object(), object(), object()
        painted = [first, last, moved]
        block = [moved] if moved_block else []
        was = (old,) if old_artists else ()
        _reinsert(painted, block, was, (first, old, last))
        assert painted == [first, last, moved], (
            "a layer with no position to go back to must not be moved at all"
        )

    def test_a_restored_layer_is_left_alone_when_the_axes_keeps_no_artist_list(
        self, drawn_map, monkeypatch
    ):
        """The order a layer goes back in is read off a private matplotlib list that may not be there.

        Args:
            drawn_map: A map with one drawn layer.
            monkeypatch: Used to make the axes answer with no list, as a future matplotlib could.

        Test scenario:
            `_painted` answers `None` when the axes keeps no children list, and the rollback then has no
            order to restore into. Carrying on regardless iterates `None` and turns a rollback that
            otherwise succeeded into a `TypeError` that masks the refusal it was rolling back.
        """
        monkeypatch.setattr(
            "digitalearth.static.render.renderer._painted", lambda axes: None
        )
        figure = drawn_map.figure_spec
        refused = _refused_removal(figure, "raster-1")
        with pytest.raises(KeyError):
            drawn_map._renderer.apply(figure, refused)
        assert "raster-1" in drawn_map._renderer.drawn, sorted(
            drawn_map._renderer.drawn
        )

    def test_a_layer_whose_re_draw_declines_is_dropped_from_the_colorbar_registry(
        self, drawn_map, monkeypatch
    ):
        """`Scene.layers` is where each layer's default key title is filed, so a hole in it mislabels one.

        Args:
            drawn_map: A map with one drawn layer.
            monkeypatch: Used to make the restoring re-draw decline the layer.

        Test scenario:
            The rollback restores a removed layer by drawing it again, and a drawer may decline the
            second time — the data is off-limb in the view the axes now holds. Rebuilding the registry
            from what it held without dropping such a layer files a `None` where a ``(glyph, mappable)``
            pair belongs, which the next `colorbar()` unpacks.
        """
        redraw = Renderer.draw_layer

        def declines_the_restore(self, spec, layer_id):
            """Draw every layer but the fixture's raster, which is declined instead.

            Args:
                self: The renderer being driven.
                spec: The figure the layer is drawn from.
                layer_id: The layer to draw.

            Returns:
                What the real drawer produced, or ``None`` for the declined layer.
            """
            if layer_id == "raster-1":
                return None
            return redraw(self, spec, layer_id)

        monkeypatch.setattr(Renderer, "draw_layer", declines_the_restore)
        figure = drawn_map.figure_spec
        refused = _refused_removal(figure, "raster-1")
        with pytest.raises(KeyError):
            drawn_map._renderer.apply(figure, refused)
        assert drawn_map.layers == [], (
            f"a layer that could not be restored must leave no entry behind; got {drawn_map.layers}"
        )


class TestAskingWhetherALayerIsDrawn:
    """Review M4 — `is_visible` is the read-back `set_visible` writes, and every tier answers it."""

    def test_a_drawn_layer_reads_back_as_drawn(self, drawn_map):
        """A reader that always said `False` would pass every hiding check on its own.

        Args:
            drawn_map: A map with one drawn raster layer.
        """
        assert drawn_map._renderer.is_visible("raster-1") is True, (
            "a layer nothing hid must read back drawn"
        )

    def test_a_hidden_layer_reads_back_hidden(self, drawn_map):
        """Every artist the layer owns carries the flag, and the answer comes from the artists.

        Args:
            drawn_map: A map with one drawn raster layer.
        """
        drawn_map._renderer.set_visible("raster-1", False)
        assert drawn_map._renderer.is_visible("raster-1") is False, (
            "set_visible must be readable back through is_visible"
        )

    def test_an_id_nothing_drew_is_refused_by_name(self, drawn_map):
        """A layer the axes does not hold has no visibility, and guessing one would hide a defect.

        Args:
            drawn_map: A map with one drawn raster layer.

        Test scenario:
            The conformance suite asks this of every tier through `drawn_is_hidden`. Answering `True`
            for an id nothing drew would let a check pass against a layer that was never drawn at all.
        """
        renderer = drawn_map._renderer
        with pytest.raises(KeyError, match="nothing is drawn for layer 'nope'"):
            renderer.is_visible("nope")

    def test_the_refusal_says_what_the_tier_does_hold(self, drawn_map):
        """Naming the ids that are there is what turns the refusal into a diagnosis.

        Args:
            drawn_map: A map with one drawn raster layer.
        """
        renderer = drawn_map._renderer
        with pytest.raises(KeyError) as refused:
            renderer.is_visible("nope")
        assert "raster-1" in str(refused.value), (
            f"the refusal must list the drawn ids; got {refused.value}"
        )

    def test_a_layer_with_no_addressable_artist_reads_back_drawn(self):
        """A decoration nobody switched off, with nothing to switch off, is still drawn.

        Test scenario:
            A graticule is described before the projection frame draws its lines, so between the two it
            owns no artists at all. Nothing has been asked of it, so the answer is `True` — a reader that
            treated an absence as hidden would report an unframed globe's grid as off.
        """
        canvas = Map(crs=projections.orthographic(-9, 39), globe=True)
        canvas.graticule(lon_step=30.0, lat_step=30.0)
        owned = canvas._renderer.drawn["graticule-1"].artists
        answer = canvas._renderer.is_visible("graticule-1")
        canvas.close()
        assert owned == (), (
            f"the frame has not run, so the layer owns nothing; got {owned}"
        )
        assert answer is True, "a layer with no artists must not read back hidden"

    def test_a_layer_with_no_artist_reads_back_hidden_once_it_is_hidden(self):
        """The half `all(())` got wrong: an empty aggregate answered `True` whatever was asked.

        Test scenario:
            A graticule on an **unframed globe** owns no artists at all — its lines only reach the axes
            when the projection frame goes on — so `all(())` made `set_visible(id, False)` followed by
            `is_visible(id)` answer `True` for the layer it had just hidden. No pixel was wrong either way,
            and that is the point: what was wrong was the renderer's *answer*, which is what
            `Scene.set_visible`, the behavioural conformance suite and any layer switcher read. Measured at
            the reviewed HEAD: `True`.

            It was a *flat* graticule that owned nothing when this was written. #221 gave the flat frame a
            drawer of its own, so the artist-less layer is the one the frame has not drawn yet — the same
            scaffold `test_a_layer_with_no_addressable_artist_reads_back_drawn` above uses, and the claim
            under test is unchanged.
        """
        flat = Map(crs=projections.orthographic(-9, 39), globe=True)
        flat.graticule(lon_step=30.0, lat_step=30.0)
        owned = flat._renderer.drawn["graticule-1"].artists
        flat.set_visible("graticule-1", False)
        answer = flat._renderer.is_visible("graticule-1")
        flat.close()
        assert owned == (), (
            f"an unframed globe's graticule owns no artists; got {owned}"
        )
        assert answer is False, "a layer asked to hide must not read back drawn"

    def test_a_layer_with_no_artist_comes_back_on(self):
        """The other direction, so the check above cannot be passed by answering `False` always.

        Test scenario:
            The remembered answer is a record of the last request, not a latch.
        """
        flat = Map(crs=4326)
        flat.graticule(lon_step=30.0, lat_step=30.0)
        flat.set_visible("graticule-1", False)
        answer = flat.set_visible("graticule-1")._renderer.is_visible("graticule-1")
        flat.close()
        assert answer is True, "a layer switched back on must read back drawn"

    def test_a_layer_drawn_again_does_not_inherit_what_was_asked_of_the_last_one(self):
        """An id is reserved only while the layer is on the figure, so an answer must not outlive it.

        Test scenario:
            The record of what was asked is keyed by layer id, and an id is handed back when its layer is
            removed (`free_layer_id`). A remembered `False` left behind would answer for whatever took the
            id next — a layer nobody hid, reported hidden.
        """
        flat = Map(crs=4326)
        flat.graticule(lon_step=30.0, lat_step=30.0, name="grid")
        flat.set_visible("grid", False)
        flat.remove_layer("grid")
        flat.graticule(lon_step=30.0, lat_step=30.0, name="grid")
        answer = flat._renderer.is_visible("grid")
        flat.close()
        assert answer is True, "a new layer inherited the answer the old one left"

    def test_hiding_a_layer_hides_every_artist_it_owns(self, drawn_map):
        """Read the artists, not the aggregate: a half-applied hide reads clean from `is_visible`.

        Args:
            drawn_map: A map whose renderer is under test.

        Test scenario:
            A layer can own several artists — a limb-split coastline is one polyline per piece — and
            `is_visible` is `all(...)` over them, so hiding only the first already answers `False`. A check
            that read the aggregate would pass a hide that left half the layer on the figure, which is why
            this reads each artist. The pair stands in for such a layer: nothing a builder here draws owns
            two artists a test can reach as cheaply, and what is under test is the loop, not the drawer.
        """
        first, second = Text(0.0, 0.0, "one"), Text(1.0, 1.0, "two")
        renderer = drawn_map._renderer
        renderer._drawn["pair"] = DrawnLayer(
            artist=first, glyph=None, artists=(first, second)
        )
        renderer.set_visible("pair", False)
        assert [first.get_visible(), second.get_visible()] == [False, False], (
            "every artist a layer owns is hidden with it"
        )
