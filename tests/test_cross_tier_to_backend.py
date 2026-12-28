"""``to_backend`` carries a figure described by one 2-D tier onto any other 2-D tier — the U-6 headline (order 33).

One ``FigureSpec``, drawn on a different backend from the one that described it. The module needs both non-core
2-D engines to build the source maps, so it skips unless both import (it runs in the ``all`` env /
``test-backends`` job, and skips in the lean ``dev`` matrix and the single-backend jobs).

Every layer carries a kind, a source and the portable half of its style; a tier's drawer fills the rest from
its own defaults, and the foreign recipe name (``via``) is retargeted to the drawing tier's own (see
:func:`digitalearth.static.render.renderer.retarget_via`). So a figure one 2-D tier described draws on any other 2-D
tier. The 3-D tier is not part of this matrix — it draws terrain/volumes, not the flat fields and vectors these
carry — and is covered same-tier by ``tests/three_d``.
"""

import pytest

pytest.importorskip("maplibre", reason="web tier engine")
pytest.importorskip("geoviews", reason="interactive tier engine")

from digitalearth import to_backend  # noqa: E402

#: The three 2-D tiers, each of which can both describe a figure and draw one another tier described.
TIERS = ("matplotlib", "interactive", "web")


def _new_scene(tier: str):
    """Return an empty map of ``tier`` in EPSG:4326 (the CRS every tier accepts).

    Args:
        tier: The backend to build.

    Returns:
        An empty tier scene.
    """
    if tier == "matplotlib":
        from digitalearth.static import Map

        return Map(crs=4326)
    if tier == "interactive":
        from digitalearth.interactive import InteractiveMap

        return InteractiveMap(crs=4326)
    from digitalearth.web import WebMap

    return WebMap(crs=4326)


def _areas():
    """Return ten areas beside each other, with a number, a code and a name each."""
    import geopandas as gpd
    from pyramids.feature import FeatureCollection
    from shapely.geometry import box

    table = {"first": [7.0] * 10, "size": range(10), "kind": ["b", "a"] * 5}
    shapes = [box(i, 50, i + 1, 51) for i in range(10)]
    return FeatureCollection(gpd.GeoDataFrame(table, geometry=shapes, crs=4326))


def _build(tier: str, kind: str, dataset, features):
    """Build a one-layer map of ``tier`` holding a layer of ``kind``.

    Args:
        tier: The source backend.
        kind: ``"field"`` (a raster), ``"points"`` (a vector point layer), ``"choropleth"``, ``"labels"`` or
            ``"text"``.
        dataset: The raster fixture, for ``"field"``.
        features: A pyramids ``FeatureCollection`` of points, for ``"points"`` and ``"labels"``.

    Returns:
        The built tier scene, with one layer.
    """
    scene = _new_scene(tier)
    if kind == "field":
        scene.field(dataset)
    elif kind == "labels":
        scene.labels(features, "fid")
    elif kind == "choropleth":
        scene.choropleth(_areas(), column="size")
    elif kind == "text":
        scene.text(5.0, 52.0, "Utrecht")
    else:
        scene.points(features)
    return scene


def _close(scene) -> None:
    """Release a scene, tolerating a tier without ``close`` (the static figure is closed by conftest)."""
    try:
        scene.close()
    except (
        Exception
    ):  # pragma: no cover - a tier may have no close(), or refuse a second
        pass


@pytest.mark.parametrize("kind", ["field", "points", "choropleth", "labels", "text"])
@pytest.mark.parametrize("target", TIERS)
@pytest.mark.parametrize("source", TIERS)
def test_a_layer_described_by_one_2d_tier_draws_on_another(
    source, target, kind, dataset, points
):
    """A ``kind`` layer carried from ``source`` to ``target`` draws there as the same layer.

    Args:
        source: The tier that describes the figure.
        target: The tier ``to_backend`` draws it on.
        kind: The layer kind under test.
        dataset: The raster fixture.
        points: The point-geometry fixture (a GeoDataFrame), wrapped in a ``FeatureCollection``.

    Test scenario:
        The full 2-D matrix, same-tier included. The source is kept alive across the carry so its in-memory
        source stays readable. ``to_backend`` retargets the recipe name and each tier's drawer fills the style
        a portable figure does not carry from its own defaults, so the layer draws rather than being refused;
        the layer's id and kind must survive.
    """
    from pyramids.feature import FeatureCollection

    features = FeatureCollection(points)
    origin = _build(source, kind, dataset, features)
    try:
        replayed = to_backend(origin.figure_spec, backend=target)
        try:
            assert replayed.layer_ids == origin.layer_ids, (
                f"{source}->{target} [{kind}]: {replayed.layer_ids} from {origin.layer_ids}"
            )
            kinds_before = [origin.get_layer(i).kind for i in origin.layer_ids]
            kinds_after = [replayed.get_layer(i).kind for i in replayed.layer_ids]
            assert kinds_after == kinds_before, (
                f"{source}->{target} [{kind}]: kinds {kinds_after} from {kinds_before}"
            )
        finally:
            _close(replayed)
    finally:
        _close(origin)


def _drawn_colours(tier: str, scene) -> list[str]:
    """Return the colours a one-layer choropleth is drawn in, from the lowest class to the highest.

    Args:
        tier: The tier that drew it.
        scene: The map.
    """
    from matplotlib.colors import to_hex

    layer = scene.get_layer(scene.layer_ids[0])
    if tier == "matplotlib":
        artist = scene.artist(layer.id)
        artist.update_scalarmappable()
        return list(dict.fromkeys(to_hex(colour) for colour in artist.get_facecolor()))
    if tier == "interactive":
        cmap = scene._renderer.drawn[layer.id].style["cmap"]
        return list(cmap.values()) if isinstance(cmap, dict) else list(cmap)
    fill = layer.symbology.props["paint"]["fill-color"]
    # The last colour of a `match` is for a value no category has.
    fill = {"case": fill[2], "match": fill[:-1]}.get(fill[0], fill)
    return [part for part in fill if isinstance(part, str) and part.startswith("#")]


def _near(colour: str, other: str) -> bool:
    """Whether two colours differ by a rounding of the colormap at most."""
    parts = [[int(c[i : i + 2], 16) for i in (1, 3, 5)] for c in (colour, other)]
    return all(abs(a - b) <= 3 for a, b in zip(*parts))


#: Every direction between two different tiers.
DIRECTIONS = [(a, b) for a in TIERS for b in TIERS if a != b]


@pytest.mark.parametrize(("source", "target"), DIRECTIONS)
class TestAChoroplethKeepsItsColours:
    """The column, the classes and the colormap travel, and none of them is guessed (#886)."""

    def _carried(self, source, target, **asked):
        """Draw the areas on one tier and return that map and its copy on the other."""
        origin = _new_scene(source).choropleth(_areas(), **asked)
        return origin, to_backend(origin.figure_spec, backend=target)

    def test_classes_and_colours(self, source, target):
        """Three classes of `size`, in the colours of the colormap that was asked for."""
        from digitalearth.base.symbology import sample_cmap

        origin, copy = self._carried(
            source, target, column="size", scheme="quantiles", k=3, cmap="YlGnBu"
        )
        made, drawn = (
            m.get_layer(m.layer_ids[0]).symbology.encoding("color")
            for m in (origin, copy)
        )
        assert drawn.field == "size"
        assert drawn.scale.breaks == pytest.approx(made.scale.breaks)
        colours = _drawn_colours(target, copy)
        assert len(colours) == 3
        assert all(map(_near, colours, sample_cmap("YlGnBu", 3)))

    def test_a_colour_per_value(self, source, target):
        """`"categorical"` gives each name the colour it had."""
        origin, copy = self._carried(
            source, target, column="kind", scheme="categorical", cmap="Set2"
        )
        assert sorted(_drawn_colours(target, copy)) == sorted(
            _drawn_colours(source, origin)
        )

    def test_colours_chosen_for_each_value(self, source, target):
        """Each name keeps the colour it was given, which no colormap has."""
        from matplotlib.colors import ListedColormap

        chosen = {"a": "#111111", "b": "#eeeeee"}
        cmap = chosen if source == "matplotlib" else ListedColormap(chosen.values())
        _, copy = self._carried(
            source, target, column="kind", scheme="categorical", cmap=cmap
        )
        # The first area is a "b", so the static tier meets its colour first.
        names = ["b", "a"] if target == "matplotlib" else ["a", "b"]
        assert dict(zip(names, _drawn_colours(target, copy))) == chosen

    def test_a_ramp(self, source, target):
        """Without a scheme the column still drives the colour."""
        _, copy = self._carried(
            source, target, column="size", scheme=None, cmap="magma"
        )
        layer = copy.get_layer(copy.layer_ids[0])
        assert layer.symbology.encoding("color").field == "size"
        if target == "interactive":
            style = copy._renderer.drawn[layer.id].style
            assert (style["color"], style["cmap"]) == ("size", "magma")
        else:
            colours = _drawn_colours(target, copy)
            assert (colours[0], colours[-1]) == ("#000004", "#fcfdbf")


@pytest.mark.parametrize("target", ["matplotlib", "web"])
@pytest.mark.parametrize("clim", [None, (0, 9)])
def test_a_ramp_of_flat_colours_stays_flat(target, clim):
    """The browser draws a list of three colours as three bands, and so do the others."""
    colours = ["#ff0000", "#00ff00", "#0000ff"]
    source = _new_scene("interactive").choropleth(
        _areas(), "size", cmap=colours, clim=clim
    )
    copy = to_backend(source.figure_spec, backend=target)
    scale = copy.get_layer(copy.layer_ids[0]).symbology.encoding("color").scale
    assert scale.breaks == pytest.approx((0, 3, 6, 9))
    drawn = _drawn_colours(target, copy)
    assert len(drawn) == 3
    assert all(map(_near, drawn, colours))


@pytest.mark.parametrize("target", ["matplotlib", "interactive"])
def test_a_ramp_that_was_blended_stays_blended(target):
    """The web tier runs smoothly through a list of colours."""
    colours = ["#ff0000", "#ffff00", "#00ff00", "#00ffff", "#0000ff"]
    source = _new_scene("web").choropleth(_areas(), "size", scheme=None, cmap=colours)
    drawn = _drawn_colours(target, to_backend(source.figure_spec, backend=target))
    assert (drawn[0], drawn[-1]) == ("#ff0000", "#0000ff")
    assert len(drawn) > len(colours)
