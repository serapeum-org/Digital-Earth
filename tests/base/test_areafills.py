"""What a choropleth is coloured by, read from the words of each tier."""

import pandas as pd
import pytest

from digitalearth.base.areafills import AreaFill, filled_polygons, refuse_worked_out
from digitalearth.base.spec import (
    Encoding,
    FigureSpec,
    LayerSpec,
    LayerTree,
    PanelSpec,
    Scale,
    Symbology,
)


def _layer(props=None, scale=None, field="size") -> LayerSpec:
    """Return a choropleth called `states` that records these properties and this scale."""
    encoding = Encoding.by_field("color", field, scale=scale)
    symbology = Symbology(encodings={"color": encoding}, props=props or {})
    return LayerSpec("states", "choropleth", symbology=symbology)


def _figure(layer: LayerSpec) -> FigureSpec:
    """Return a one-panel figure that holds a single layer, enough for `filled_polygons` to read."""
    return FigureSpec(panels=(PanelSpec("map"),), layers=LayerTree((layer,)))


def _polygons(props=None, field="size") -> LayerSpec:
    """Return a polygon layer called `areas`, coloured by `field` unless it is `None`, recording `props`."""
    encoding = None if field is None else Encoding.by_field("color", field)
    encodings = {} if encoding is None else {"color": encoding}
    symbology = Symbology(encodings=encodings, props=props or {})
    return LayerSpec("areas", "polygons", symbology=symbology)


class TestWhatALayerSays:
    """Each part of the fill, wherever its tier keeps it."""

    def test_classes_keep_their_limits(self):
        """The limits are taken as they are, and not the name of the scheme that cut them."""
        scale = Scale(0.0, 9.0, scheme="quantiles", breaks=(0.0, 4.0, 9.0))
        fill = AreaFill.of(_layer(scale=scale))
        assert (fill.column, fill.scheme, fill.limits) == (
            "size",
            (0.0, 4.0, 9.0),
            None,
        )

    def test_a_colour_per_value(self):
        """Categories are drawn from the column again, so only the way is said."""
        fill = AreaFill.of(_layer(scale=Scale.categorical(["a", "b"], ["red", "blue"])))
        assert (fill.scheme, fill.limits) == ("categorical", None)

    def test_a_ramp_keeps_its_ends(self):
        """A ramp without a scale says nothing of them."""
        assert AreaFill.of(_layer(scale=Scale.from_limits(0, 30))).limits == (0.0, 30.0)
        assert AreaFill.of(_layer()).limits is None

    @pytest.mark.parametrize(
        ("props", "cmap"),
        [
            ({"opts": {"cmap": "magma"}}, "magma"),
            ({"palette": "magma"}, "magma"),
            ({"palette": ["red", "blue"]}, ("red", "blue")),
            ({"common": {"cmap": "magma"}}, "magma"),
            ({"common": {"cmap": {"a": "red"}}}, None),
            ({}, None),
        ],
    )
    def test_the_colormap(self, props, cmap):
        """The static tier keeps the caller's keyword, the others what they made of it."""
        assert AreaFill.of(_layer(props)).cmap == cmap

    @pytest.mark.parametrize(
        ("props", "opacity"),
        [
            ({"opts": {"alpha": 0.4}}, 0.4),
            ({"paint": {"fill-opacity": 0.4}, "asked": ["fill-opacity"]}, 0.4),
            ({"paint": {"fill-opacity": 0.85}}, None),
            ({}, None),
        ],
    )
    def test_the_opacity_that_was_asked_for(self, props, opacity):
        """A tier's own default is not handed on."""
        assert AreaFill.of(_layer(props)).opacity == opacity

    def test_a_column_said_by_name_alone(self):
        """A static layer that was never drawn has no colour channel yet."""
        symbology = Symbology(props={"column": "size"})
        assert (
            AreaFill.of(LayerSpec("a", "choropleth", symbology=symbology)).column
            == "size"
        )


class TestWhatIsRefused:
    """A layer nobody can colour is named."""

    def test_no_column(self):
        """The message names the layer and what is missing."""
        layer = LayerSpec("states", "choropleth")
        with pytest.raises(ValueError, match="'states'.*does not say which column"):
            AreaFill.of(layer)

    def test_a_column_the_data_does_not_have(self):
        """A count per cell is worked out while the layer is drawn."""
        layer = _layer(field="count")
        fill, table = AreaFill.of(layer), pd.DataFrame({"size": [1]})
        with pytest.raises(ValueError, match="'states'.*'count'.*no such column"):
            fill.values(layer, table)

    def test_areas_worked_out_while_drawn(self):
        """Cells around points are refused by the method that made them."""
        cells = LayerSpec(
            "cells", "choropleth", symbology=Symbology(props={"via": "voronoi"})
        )
        with pytest.raises(ValueError, match=r"'cells'.*voronoi\(\) works out"):
            refuse_worked_out(cells)

    def test_a_fill_by_a_column_is_not_refused(self):
        """A layer coloured by a column is one any backend can draw, whichever recipe drew it."""
        assert refuse_worked_out(_layer({"via": "choropleth"})) is None
        assert AreaFill.of(_layer({"via": "choropleth"})).column == "size"

    def test_greedy_colours(self):
        """A fill that keeps neighbours apart is refused as that, and says which backend draws it.

        Test scenario:
            The static backend records such a layer with no column, because none colours it. It
            was refused as not saying "which column colours it", which reads as a broken figure
            rather than as a fill only one backend has.
        """
        greedy = LayerSpec(
            "areas", "choropleth", symbology=Symbology(props={"via": "greedy"})
        )
        with pytest.raises(ValueError) as refusal:
            refuse_worked_out(greedy)
        message = str(refusal.value)
        assert message.startswith("layer 'areas' (choropleth) cannot be drawn"), message
        assert "greedy" in message, message
        assert "only the static backend" in message, message

    def test_greedy_colours_are_named_before_the_missing_column(self):
        """Reading the fill of a greedy layer gives the greedy refusal, not the one about a column."""
        greedy = LayerSpec(
            "areas", "choropleth", symbology=Symbology(props={"via": "greedy"})
        )
        with pytest.raises(ValueError, match="only the static backend") as refusal:
            AreaFill.of(greedy)
        assert "which column" not in str(refusal.value), refusal.value


class TestFilledPolygons:
    """A polygon layer a column colours is read as the choropleth it draws, unless the tier described it."""

    def test_a_coloured_polygon_layer_becomes_a_choropleth(self):
        """The recorded kind of a foreign polygon layer with a colour field is rewritten."""
        figure = _figure(_polygons())
        (drawn,) = filled_polygons(figure).layers
        assert drawn.kind == "choropleth"

    def test_a_polygon_layer_without_a_colour_field_is_left_alone(self):
        """A flat polygon layer has no colour field, so it is not re-read and the figure is unchanged."""
        figure = _figure(_polygons(field=None))
        assert filled_polygons(figure) is figure

    def test_a_polygon_layer_in_one_constant_colour_is_left_alone(self):
        """It has a colour channel and no column, so there is nothing a choropleth could be coloured by."""
        flat = Symbology.of(color="#ff0000")
        figure = _figure(LayerSpec("areas", "polygons", symbology=flat))
        assert filled_polygons(figure) is figure, figure.layers

    def test_the_own_sentinel_suppresses_the_rewrite(self):
        """A tier's own coloured polygons carry the sentinel property, so they are drawn by its own recipe."""
        figure = _figure(_polygons(props={"common": {}}))
        assert filled_polygons(figure, own="common") is figure
        # Without the matching sentinel the same layer is re-read, so the sentinel is what suppresses it.
        (drawn,) = filled_polygons(figure, own="paint").layers
        assert drawn.kind == "choropleth"

    def test_a_choropleth_layer_is_untouched(self):
        """Only `polygons` layers are re-read; a layer already recorded as a choropleth passes through."""
        figure = _figure(_layer())
        assert filled_polygons(figure) is figure
