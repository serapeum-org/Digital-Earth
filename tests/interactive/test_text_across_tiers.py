"""Labels and text carried between the interactive tier and the static one (#878)."""

from dataclasses import replace

import pytest

pytest.importorskip("geoviews")

from digitalearth import Map, to_backend  # noqa: E402
from digitalearth.base.spec import LayerSpec, Symbology  # noqa: E402
from digitalearth.interactive import InteractiveMap  # noqa: E402
from digitalearth.interactive.decoration.decoration import (  # noqa: E402
    draw_labels,
    draw_text,
)

PLACES = "tests/data/points.geojson"


def _element(scene):
    """Return the one element an interactive map drew."""
    (drawn,) = scene._renderer.drawn.values()
    return drawn.element


def test_interactive_labels_draw_on_the_static_tier():
    """Every feature keeps its label, in the shared default look."""
    scene = InteractiveMap(crs=4326).labels(PLACES, "fid")
    texts = to_backend(scene.figure_spec, "static").ax.texts
    assert [text.get_text() for text in texts] == [str(n) for n in range(1, 11)]
    assert {text.get_fontsize() for text in texts} == {12.0}


def test_interactive_text_is_recorded_in_the_callers_crs():
    """Drawn on a Web Mercator map, it stands at the same longitude and latitude on another."""
    scene = InteractiveMap(crs=3857).text(5.0, 52.0, "Utrecht")
    (text,) = to_backend(scene.figure_spec, "static", crs=4326).ax.texts
    assert text.get_position() == pytest.approx((5.0, 52.0))
    assert (_element(scene).x, _element(scene).y) == pytest.approx(
        (556597.45, 6800125.45), abs=0.01
    )


def test_static_text_draws_on_the_interactive_tier():
    """The place is read from the names the static tier records."""
    scene = to_backend(
        Map(crs=4326).text(5.0, 52.0, "Utrecht").figure_spec, "interactive"
    )
    assert (_element(scene).x, _element(scene).y) == pytest.approx((5.0, 52.0))


def test_a_figure_saved_before_still_draws():
    """Text used to be recorded as `x` and `y`, in the map's own CRS."""
    figure = InteractiveMap(crs=3857).text(0, 0, "Utrecht", name="town").figure_spec
    old = replace(
        figure.layers.get("town"),
        symbology=Symbology(
            props={"via": "text", "x": 556597.45, "y": 6800125.45, "s": "Utrecht"}
        ),
    )
    figure = replace(figure, layers=figure.layers.replace(old))
    same = _element(InteractiveMap.from_figure(figure))
    assert (same.x, same.y) == pytest.approx((556597.45, 6800125.45), abs=0.01)
    (text,) = to_backend(figure, "static").ax.texts
    assert text.get_position() == pytest.approx((556597.45, 6800125.45), abs=0.01)


@pytest.mark.parametrize(
    ("draw", "kind", "missing"),
    [(draw_labels, "labels", "'column'"), (draw_text, "text", "'s'")],
)
def test_a_layer_that_says_too_little_is_refused_by_name(draw, kind, missing):
    """The message names the layer and what it lacks, not a bare key."""
    scene = InteractiveMap(crs=4326)
    layer = LayerSpec("towns", kind)
    with pytest.raises(ValueError, match=f"layer 'towns'.*{missing}"):
        draw(scene, None, layer)
