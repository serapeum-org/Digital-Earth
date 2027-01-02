"""Restyling a layer by replacing its description.

A builder's engine keywords live in two places. The plain ones are written into the layer's description, and
all of them are held on the map as the very objects the caller passed; a drawer is handed the description's
overlaid with the held ones, so on the map that built a layer the held copy wins. That is what keeps a
caller's own objects intact, and it is also what made `Map.replace_layer` unable to restyle: the new
description said `color: red`, the map still held `color: blue`, and blue won.

The first class pins what the held copy is for. The second is the replacement whose keywords differ. The
third is a keyword a builder describes as a property of the layer, the fourth is the key of a tile service,
which is held beside a basemap and not described at all, and the fifth is the comparison that decides which
keywords differ.
"""

from dataclasses import replace

import matplotlib
import pytest

matplotlib.use("Agg")

import geopandas as gpd
import numpy as np
from matplotlib.colors import ListedColormap, Normalize
from pyramids.feature import FeatureCollection
from shapely.geometry import Point, Polygon

from digitalearth.base.spec import LayerSpec, Symbology
from digitalearth.static import Map, Scene
from digitalearth.static.builders import decoration
from digitalearth.static.core.scene import drawing_style

#: Passed in place of a value to take a keyword out of a description.
REMOVED = object()


def _restyled(layer: LayerSpec, **changes) -> LayerSpec:
    """Return a layer's description with some of its described engine keywords changed.

    Args:
        layer: The description to start from.
        **changes: The keywords to set, by name. :data:`REMOVED` takes the keyword out.

    Returns:
        A new `LayerSpec` with the same id, whose `opts` property carries the changes.
    """
    props = dict(layer.symbology.props)
    opts = {**dict(props.get("opts") or {}), **changes}
    props["opts"] = {key: value for key, value in opts.items() if value is not REMOVED}
    return replace(layer, symbology=replace(layer.symbology, props=props))


def _described(opts: dict | None) -> LayerSpec:
    """Return a label's description carrying the given engine keywords.

    Args:
        opts: The keywords the description records, or `None` for a description that records no
            `opts` property at all.

    Returns:
        A `LayerSpec` with the id `ams`.
    """
    props = {"via": "text"} if opts is None else {"via": "text", "opts": opts}
    return LayerSpec("ams", "text", symbology=Symbology(props=props))


def _squares() -> FeatureCollection:
    """Return two square polygons with a numeric column.

    Returns:
        A pyramids `FeatureCollection` in EPSG:4326.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"q": [1.0, 5.0]},
            geometry=[
                Polygon([(0, 0), (1, 0), (1, 1), (0, 1)]),
                Polygon([(2, 2), (3, 2), (3, 3), (2, 3)]),
            ],
            crs=4326,
        )
    )


def _with_property(layer: LayerSpec, name: str, value: object) -> LayerSpec:
    """Return a layer's description with one of its own properties changed.

    Args:
        layer: The description to start from.
        name: The property to set, which is recorded beside `opts` and not inside it.
        value: What to set it to.

    Returns:
        A new `LayerSpec` with the same id.
    """
    props = {**layer.symbology.props, name: value}
    return replace(layer, symbology=replace(layer.symbology, props=props))


def _readings() -> FeatureCollection:
    """Return four points with a numeric column.

    Returns:
        A pyramids `FeatureCollection` in EPSG:4326 whose `q` column holds 1, 2, 3 and 10.
    """
    return FeatureCollection(
        gpd.GeoDataFrame(
            {"q": [1.0, 2.0, 3.0, 10.0]},
            geometry=[Point(0, 0), Point(1, 0), Point(0, 1), Point(1, 1)],
            crs=4326,
        )
    )


@pytest.fixture
def labelled():
    """Yield a map holding one blue label, `ams`, at font size 14.

    Yields:
        The `Map`, closed on the way out.
    """
    m = Map(crs=4326).text(
        4.9, 52.4, "Amsterdam", name="ams", color="blue", fontsize=14
    )
    yield m
    m.close()


class TestTheHeldCopyStillWins:
    """On the map that built a layer, a keyword the description did not change is the caller's object."""

    def test_a_builder_call_is_drawn_with_the_objects_passed(self, dataset):
        """The keywords a drawer is handed for an untouched layer, plain and not.

        Args:
            dataset: The raster drawn.

        Test scenario:
            A `Normalize` cannot be described, a number can; the drawer is handed both, and the object is
            the caller's own. This is what the restyle fix must not disturb.
        """
        norm = Normalize(0.0, 10.0)
        with Map(crs=dataset.epsg) as m:
            m.field(dataset, name="f", alpha=0.5, norm=norm)
            style = drawing_style(m, m.get_layer("f"))
            assert style["norm"] is norm
            assert style["alpha"] == pytest.approx(0.5)

    def test_a_replacement_that_changes_no_keyword_leaves_them_held(self, labelled):
        """Relabelling a layer does not move a single keyword out of the map's hands.

        Args:
            labelled: A map holding one blue label.

        Test scenario:
            The held table is compared by identity across the replacement: the same dict, holding the
            same values.
        """
        held = labelled._layer_opts["ams"]
        labelled.replace_layer(replace(labelled.get_layer("ams"), label="Capital"))
        assert labelled._layer_opts["ams"] is held
        assert held == {"color": "blue", "fontsize": 14}

    def test_an_object_the_description_cannot_carry_survives_a_restyle(self, dataset):
        """Restyling one keyword leaves the others, described or not, as they were held.

        Args:
            dataset: The raster drawn.

        Test scenario:
            The replacement changes `alpha` only. The `Normalize` was never in the description, so no
            description can be said to have changed it, and the drawer must still be handed the caller's.
        """
        norm = Normalize(0.0, 10.0)
        with Map(crs=dataset.epsg) as m:
            m.field(dataset, name="f", alpha=0.5, norm=norm)
            m.replace_layer(_restyled(m.get_layer("f"), alpha=0.9))
            assert drawing_style(m, m.get_layer("f"))["norm"] is norm


class TestAReplacementThatChangesAKeyword:
    """A keyword the new description changes is drawn as the new description says."""

    def test_a_changed_colour_is_drawn(self, labelled):
        """The label turns red on the axes, not only in the description.

        Args:
            labelled: A map holding one blue label.

        Test scenario:
            The description read `color: red` afterwards and the artist was still blue: the layer had
            been drawn again, from the keywords the map held.
        """
        labelled.replace_layer(_restyled(labelled.get_layer("ams"), color="red"))
        assert labelled.artist("ams").get_color() == "red"
        assert drawing_style(labelled, labelled.get_layer("ams"))["color"] == "red"

    def test_the_keywords_it_left_alone_are_still_drawn(self, labelled):
        """Changing the colour does not reset the font size.

        Args:
            labelled: A map holding one blue label.
        """
        labelled.replace_layer(_restyled(labelled.get_layer("ams"), color="red"))
        assert labelled.artist("ams").get_fontsize() == pytest.approx(14.0)

    def test_a_changed_opacity_reaches_a_fill(self):
        """The same on a layer drawn by a glyph: a choropleth's `alpha`.

        Test scenario:
            A second kind, so the fix is seen to be in what every drawer is handed and not in one
            drawer.
        """
        with Map(crs=4326) as m:
            m.choropleth(
                _squares(), column="q", name="c", scheme="quantiles", k=2, alpha=0.7
            )
            m.replace_layer(_restyled(m.get_layer("c"), alpha=0.2))
            assert m.artist("c").get_alpha() == pytest.approx(0.2)

    def test_a_keyword_taken_out_of_the_description_is_no_longer_drawn(self, labelled):
        """Removing `color` from the description gives the label back to the engine's default.

        Args:
            labelled: A map holding one blue label.

        Test scenario:
            A description that stops naming a keyword has changed it as surely as one that names another
            value. The held blue used to be laid back over the gap.
        """
        labelled.replace_layer(_restyled(labelled.get_layer("ams"), color=REMOVED))
        assert "color" not in drawing_style(labelled, labelled.get_layer("ams"))
        assert labelled.artist("ams").get_color() != "blue"

    def test_a_second_restyle_follows_the_first(self, labelled):
        """Each replacement is drawn, not only the first one.

        Args:
            labelled: A map holding one blue label.
        """
        labelled.replace_layer(_restyled(labelled.get_layer("ams"), color="red"))
        labelled.replace_layer(_restyled(labelled.get_layer("ams"), color="green"))
        assert labelled.artist("ams").get_color() == "green"

    def test_the_first_description_can_be_put_back(self, labelled):
        """Replacing with the original description draws the original colour again.

        Args:
            labelled: A map holding one blue label.
        """
        original = labelled.get_layer("ams")
        labelled.replace_layer(_restyled(original, color="red"))
        labelled.replace_layer(original)
        assert labelled.artist("ams").get_color() == "blue"

    def test_a_refused_restyle_leaves_the_layer_as_it_was(self, labelled):
        """A replacement the engine refuses changes neither the picture nor what the map holds.

        Args:
            labelled: A map holding one blue label.

        Test scenario:
            The new colour is one matplotlib does not know. The refusal has to come from the draw, which
            means the new description was used; and afterwards the label is blue, described blue, and
            the map holds the keywords it held.
        """
        held = labelled._layer_opts["ams"]
        described = labelled.get_layer("ams")
        unknown = _restyled(described, color="not-a-colour")
        with pytest.raises(ValueError, match="not-a-colour"):
            labelled.replace_layer(unknown)
        assert labelled.artist("ams").get_color() == "blue"
        assert labelled.get_layer("ams") == described
        assert labelled._layer_opts["ams"] is held
        assert held == {"color": "blue", "fontsize": 14}

    def test_a_refused_restyle_is_drawn_back_with_the_callers_own_object(self, dataset):
        """The layer drawn back after a refusal is drawn with the object the caller passed.

        Args:
            dataset: The raster drawn.

        Test scenario:
            The map holds a `Normalize`, which no description can carry, and the replacement describes
            `norm` as a word the engine refuses. The map lets go of the object so the new description is
            the one drawn; when that draw is refused, the old layer has to come back with the object,
            and not with the engine's default in its place. The artist's norm is compared by identity.
        """
        norm = Normalize(0.0, 1000.0)
        with Map(crs=dataset.epsg) as m:
            m.field(dataset, name="f", norm=norm)
            unknown = _restyled(m.get_layer("f"), norm="not-a-norm")
            with pytest.raises(TypeError, match="norm="):
                m.replace_layer(unknown)
            assert m.artist("f").norm is norm
            assert drawing_style(m, m.get_layer("f"))["norm"] is norm

    def test_a_refusal_that_never_reaches_the_draw_puts_the_keywords_back(
        self, labelled, monkeypatch
    ):
        """The keywords are held again whatever stopped the change, not only a draw that was refused.

        Args:
            labelled: A map holding one blue label.
            monkeypatch: Makes the change fail before the renderer is asked to draw.

        Test scenario:
            The renderer is what calls the map back when a draw is refused. A change stopped before it
            got there calls nobody, so the map has to put the keywords back itself as the error passes
            through. The held table afterwards is the one the builder left, by identity.
        """

        def stopped(*args, **kwargs):
            """Stand in for a change that fails before anything is drawn.

            Args:
                *args: Ignored.
                **kwargs: Ignored.

            Raises:
                RuntimeError: always.
            """
            raise RuntimeError("stopped before the draw")

        held = labelled._layer_opts["ams"]
        restyled = _restyled(labelled.get_layer("ams"), color="red")
        monkeypatch.setattr(Map, "_change", stopped)
        with pytest.raises(RuntimeError, match="stopped before the draw"):
            labelled.replace_layer(restyled)
        assert labelled._layer_opts["ams"] is held, labelled._layer_opts["ams"]
        assert held == {"color": "blue", "fontsize": 14}, held


class TestAnObjectRecordedUnderAnotherProperty:
    """Some builders describe a keyword as a property of the layer and hold the caller's object for it."""

    def test_a_named_colormap_replaces_a_held_one(self, dataset):
        """A field built with a `Colormap` object is drawn with the name a replacement gives it.

        Args:
            dataset: The raster drawn.

        Test scenario:
            A field records its colormap as the property `cmap`, `None` for an object no name resolves to,
            and holds the object. The replacement says `magma`; the object used to win.
        """
        ramp = ListedColormap(["#ff0000", "#00ff00", "#0000ff"], name="mine")
        with Map(crs=dataset.epsg) as m:
            m.field(dataset, name="f", cmap=ramp)
            m.replace_layer(_with_property(m.get_layer("f"), "cmap", "magma"))
            assert m.artist("f").get_cmap().name == "magma"

    def test_another_property_leaves_the_held_colormap_alone(self, dataset):
        """Changing `zorder` says nothing about the colours.

        Args:
            dataset: The raster drawn.
        """
        ramp = ListedColormap(["#ff0000", "#00ff00", "#0000ff"], name="mine")
        with Map(crs=dataset.epsg) as m:
            m.field(dataset, name="f", cmap=ramp)
            m.replace_layer(_with_property(m.get_layer("f"), "zorder", 3.0))
            assert m.artist("f").get_cmap().name == "mine"

    @pytest.mark.parametrize(
        ("builder", "options", "keyword"),
        [("quadtree", {"nmax": 10}, "agg"), ("hexbin", {"gridsize": 2}, "reduce")],
    )
    def test_a_named_reducer_replaces_the_callers_own(self, builder, options, keyword):
        """Cells built with a function of the caller's own are aggregated by the name a replacement gives.

        Args:
            builder: The method that aggregates the points.
            options: How coarse the cells are.
            keyword: The keyword that names the reducer, and the property it is recorded as.

        Test scenario:
            The function answers 99 whatever it is given, and is drawn first. The highest reading is 10;
            the held function used to be asked again.
        """
        with Map(crs=4326) as m:
            own = {keyword: lambda values: 99.0}
            getattr(m, builder)(_readings(), "q", name="cells", **options, **own)
            assert np.nanmax(m.artist("cells").get_array()) == pytest.approx(99.0)
            m.replace_layer(_with_property(m.get_layer("cells"), keyword, "max"))
            assert np.nanmax(m.artist("cells").get_array()) == pytest.approx(10.0)


@pytest.fixture
def requested(monkeypatch):
    """Record the address each basemap is asked for at, and ask for none of them.

    Args:
        monkeypatch: Replaces the tile request, and takes the keys of both services out of the environment.

    Returns:
        The list the addresses are added to, in the order the basemaps are drawn.
    """
    addresses: list[str] = []
    monkeypatch.setattr(
        decoration, "add_tiles", lambda ax, source, **_: addresses.append(source.url)
    )
    monkeypatch.delenv("CARTO_API_KEY", raising=False)
    monkeypatch.delenv("PLANET_API_KEY", raising=False)
    return addresses


class TestTheKeyOfATileService:
    """A key is used for the service it was given for, and for no other."""

    def _planet(self, m: Map) -> LayerSpec:
        """Return the basemap of a map, described as a mosaic of another service.

        Args:
            m: The map holding a basemap named `tiles`.

        Returns:
            The description, with the provider and the month changed.
        """
        other = _with_property(m.get_layer("tiles"), "source", "Planet.NICFI")
        return _with_property(other, "preset", {"date": "2024-01"})

    def test_another_service_is_not_sent_it(self, requested, monkeypatch):
        """The new service is asked with its own key, from the environment.

        Args:
            requested: The addresses the basemaps are asked for at.
            monkeypatch: Sets the key of the new service.

        Test scenario:
            The key was read by the id of the layer alone, so the second address carried the first one's.
        """
        monkeypatch.setenv("PLANET_API_KEY", "FAKE-PLANET")
        with Map(crs=3857) as m:
            m.basemap("CartoLight", api_key="FAKE-CARTO", name="tiles")
            m.replace_layer(self._planet(m))
            assert "FAKE-CARTO" in requested[0]
            assert requested[1].endswith("api_key=FAKE-PLANET")
            assert m._layer_keys == {}

    def test_a_refused_service_leaves_the_key_with_the_first(self, requested):
        """The replacement has no key, so it is refused, and the old basemap is drawn with its own again.

        Args:
            requested: The addresses the basemaps are asked for at.
        """
        with Map(crs=3857) as m:
            m.basemap("CartoLight", api_key="FAKE-CARTO", name="tiles")
            described, other = m.get_layer("tiles"), self._planet(m)
            with pytest.raises(ValueError, match="PLANET_API_KEY"):
                m.replace_layer(other)
            assert m.get_layer("tiles") == described
            assert m._layer_keys == {"tiles": "FAKE-CARTO"}
            assert m._layer_opts == {}
            assert requested == [requested[0]] * 2

    def test_the_same_service_keeps_it(self, requested):
        """A basemap made fainter is asked for with the key it was given.

        Args:
            requested: The addresses the basemaps are asked for at.
        """
        with Map(crs=3857) as m:
            m.basemap("CartoLight", api_key="FAKE-CARTO", name="tiles", alpha=0.5)
            m.replace_layer(_restyled(m.get_layer("tiles"), alpha=0.2))
            assert requested == [requested[0]] * 2
            assert m._layer_keys == {"tiles": "FAKE-CARTO"}


class TestTheKeywordsTwoDescriptionsDifferIn:
    """Which described keywords a replacement is taken to have changed."""

    @pytest.mark.parametrize(
        ("was", "now", "expected"),
        [
            ({"color": "blue"}, {"color": "red"}, {"color"}),
            ({"color": "blue"}, {"color": "blue", "alpha": 0.5}, {"alpha"}),
            ({"color": "blue", "alpha": 0.5}, {"color": "blue"}, {"alpha"}),
            ({"alpha": None}, {}, {"alpha"}),
            (None, {"color": "red"}, {"color"}),
            ({"color": "blue"}, None, {"color"}),
            ({"color": "blue", "alpha": 0.5}, {"alpha": 0.5, "color": "blue"}, set()),
            (None, None, set()),
        ],
        ids=[
            "a-changed-value",
            "a-keyword-only-the-new-one-has",
            "a-keyword-only-the-old-one-has",
            "a-keyword-recorded-as-none-and-then-left-out",
            "keywords-where-there-were-none",
            "no-keywords-where-there-were-some",
            "the-same-keywords-in-another-order",
            "no-keywords-on-either-side",
        ],
    )
    def test_it_names_exactly_the_keywords_that_differ(self, was, now, expected):
        """The names returned are the keywords changed, added or taken out, and no others.

        Args:
            was: The keywords the layer is described with now, or `None` for no `opts` property.
            now: The keywords the replacement describes, or `None` for no `opts` property.
            expected: The names the comparison must return.

        Test scenario:
            A keyword recorded as `None` and then left out is a change too: the old description asked
            for the engine's "unset" in so many words, and the new one says nothing, so comparing the
            two values alone would call them equal.
        """
        differing = Scene._restyled_opts(_described(was), _described(now))
        assert differing == expected, f"expected {expected}, got {differing}"

    def test_it_names_a_property_recorded_beside_the_keywords(self):
        """A property that differs is named, and the table of keywords itself never is.

        Test scenario:
            `cmap` is recorded beside `opts`, which differs too. `opts` is where the other names come
            from, not a keyword.
        """
        was = _with_property(_described({"color": "blue"}), "cmap", None)
        now = _with_property(_described({"color": "red"}), "cmap", "magma")
        assert Scene._restyled_opts(was, now) == {"cmap", "color"}
