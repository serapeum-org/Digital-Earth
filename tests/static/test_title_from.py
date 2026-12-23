"""Tests for PAR-I1 — metadata-templated titles (``Map.title_from``)."""

import matplotlib

matplotlib.use("Agg")

import numpy as np

from digitalearth.base.sources import DimensionInfo, Source
from digitalearth.static import Map


def _source() -> Source:
    """A small source carrying a variable name, a level and units for templating."""
    return Source(
        DimensionInfo(np.zeros((2, 2)), "z"),
        DimensionInfo(np.array([0.0, 1.0]), "x"),
        DimensionInfo(np.array([0.0, 1.0]), "y"),
        metadata={"variable": "t2m", "long_name": "2 m temperature", "level": "2m"},
        units="K",
    )


class TestTitleFrom:
    """Tests for the metadata-templated title helper."""

    def test_fills_template_from_metadata(self):
        """A template is filled from the source metadata and drawn as the panel title."""
        m = Map(globe=False)
        m.title_from(_source(), "{name} at {level} [{units}]")
        assert m.ax.get_title() == "2 m temperature at 2m [K]", m.ax.get_title()
        m.close()

    def test_returns_self_for_chaining(self):
        """title_from returns the map so decoration chains."""
        m = Map(globe=False)
        out = m.title_from(_source(), "{variable}")
        assert out is m, "title_from must return self"
        m.close()

    def test_recorded_on_the_figure_spec(self):
        """The resolved (not the template) title round-trips on the panel spec."""
        m = Map(globe=False)
        m.title_from(_source(), "{variable} [{units}]")
        assert m.figure_spec.panels[0].title == "t2m [K]", m.figure_spec.panels[0].title
        m.close()

    def test_missing_key_degrades_to_empty(self):
        """A key the source lacks becomes empty rather than raising."""
        m = Map(globe=False)
        m.title_from(_source(), "{variable} {step}")
        assert m.ax.get_title() == "t2m", m.ax.get_title()
        m.close()

    def test_raw_array_defaults_name(self):
        """A plain array with no metadata resolves {name} to the 'value' fallback."""
        m = Map(globe=False)
        m.title_from(np.zeros((3, 4)), "{name}")
        assert m.ax.get_title() == "value", m.ax.get_title()
        m.close()

    def test_style_units_fallback(self):
        """When the source names no units, style_units supplies {units}."""
        src = Source(
            DimensionInfo(np.zeros((2, 2)), "z"),
            DimensionInfo(np.array([0.0, 1.0]), "x"),
            DimensionInfo(np.array([0.0, 1.0]), "y"),
            metadata={"variable": "rain"},
        )
        m = Map(globe=False)
        m.title_from(src, "{variable} [{units}]", style_units="mm")
        assert m.ax.get_title() == "rain [mm]", m.ax.get_title()
        m.close()
