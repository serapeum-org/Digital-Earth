"""States, urban areas and cities reference layers (PAR-C1/C2/C3/C4, mechanism M2).

cleopatra 0.47.0 publishes the ``states``/``urban_areas``/``populated_places`` Natural-Earth datasets; these
tests pin the ``DecorationMixin`` builders that overlay them as new reference kinds — a line layer, a polygon
layer and a point layer — the capital filter, the generic ``natural_earth`` builder, and that each survives a
figure round trip. The data is Natural Earth's own (cached by cleopatra), named by the layer rather than stored,
so these need the datasets available exactly as the ``coastlines``/``borders`` tests do.
"""

import matplotlib

matplotlib.use("Agg")

from digitalearth import Map
from digitalearth.base.spec import FigureSpec


class TestStates:
    """states() overlays the admin-1 state/province line layer."""

    def test_states_registers_a_line_layer(self):
        """states() chains and registers a `states` layer reachable as an artist.

        Test scenario:
            The admin-1 lines draw through the same path as borders and register their own layer id.
        """
        with Map(crs=4326) as m:
            assert m.states() is m
            assert "states-1" in m.layer_ids
            assert m.artist("states-1") is not None


class TestUrbanAreas:
    """urban_areas() overlays the filled urban-area polygon layer."""

    def test_urban_areas_registers_a_polygon_layer(self):
        """urban_areas() (default 50m) chains and registers an `urban_areas` layer.

        Test scenario:
            Urban areas are a polygon layer like land; the default resolution is 50m because Natural Earth
            publishes no 110m urban-areas dataset.
        """
        with Map(crs=4326) as m:
            assert m.urban_areas() is m
            assert "urban_areas-1" in m.layer_ids

    def test_the_default_resolution_is_50m(self):
        """urban_areas() records 50m by default (110m does not exist for this layer).

        Test scenario:
            The recorded resolution is 50m so a figure read back asks cleopatra for a published dataset.
        """
        with Map(crs=4326) as m:
            m.urban_areas()
            layer = next(
                l for l in m.figure_spec.layers.layers if l.kind == "urban_areas"
            )
            assert layer.symbology.props["resolution"] == "50m", layer.symbology.props


class TestCities:
    """cities() marks populated places as points, with an optional capital filter."""

    def test_cities_scatters_populated_places(self):
        """cities() draws one marker per populated place as a `cities` layer.

        Test scenario:
            The point layer is scattered, so its artist is a collection whose offsets count the places drawn.
        """
        with Map(crs=4326) as m:
            m.cities()
            offsets = m.artist("cities-1").get_offsets()
            assert len(offsets) > 0, len(offsets)

    def test_capital_filter_keeps_fewer_points(self):
        """cities(capital=True) draws only national capitals, fewer than every place.

        Test scenario:
            The capital filter selects the `Admin-0 capital` rows, so the capital-only layer has strictly
            fewer markers than the unfiltered one at the same resolution.
        """
        with Map(crs=4326) as m:
            m.cities()
            every = len(m.artist("cities-1").get_offsets())
        with Map(crs=4326) as m:
            m.cities(capital=True)
            capitals = len(m.artist("cities-1").get_offsets())
        assert 0 < capitals < every, (capitals, every)


class TestGenericNaturalEarth:
    """natural_earth() reaches any cleopatra reference dataset by name."""

    def test_generic_builder_registers_the_named_kind(self):
        """natural_earth("states") draws the same layer the named builder does.

        Test scenario:
            The generic form registers the layer under the dataset name, so it is the escape hatch for a
            dataset without a dedicated builder.
        """
        with Map(crs=4326) as m:
            assert m.natural_earth("states") is m
            assert "states-1" in m.layer_ids


class TestRoundTrip:
    """The reference layers survive figure_spec -> to_dict -> from_dict -> draw_figure."""

    def test_the_three_layers_and_the_capital_flag_are_reproduced(self):
        """A stored figure redraws states/urban_areas/cities, keeping the capital flag.

        Test scenario:
            The reference geography is named, not stored, so the description round-trips without a data
            source; the ``capital`` flag travels on the cities layer so the redraw filters the same way.
        """
        src = Map(crs=4326)
        src.states().urban_areas().cities(capital=True)
        stored = src.figure_spec.to_dict()
        src.close()

        redrawn = Map(crs=4326).draw_figure(FigureSpec.from_dict(stored))
        kinds = [layer.kind for layer in redrawn.figure_spec.layers.layers]
        cities = next(
            layer
            for layer in redrawn.figure_spec.layers.layers
            if layer.kind == "cities"
        )
        redrawn.close()
        assert kinds == ["states", "urban_areas", "cities"], kinds
        assert cities.symbology.props["capital"] is True, cities.symbology.props
