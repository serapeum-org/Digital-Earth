"""The static tier redraws a labels/text layer another tier recorded (#878, static half).

Builds a layer with the static builder, rewrites its recorded props to the shape another 2-D tier records
(a labels layer with only a column, a text layer with the web tier's style names and no crs), and redraws it
on static. Runs in the lean dev env — no web or interactive engine is imported; the foreign shapes are
constructed directly.
"""

from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import pytest

from digitalearth.static import Map

POINTS = str(Path(__file__).resolve().parents[2] / "tests" / "data" / "points.geojson")


def _with_props(scene, props):
    """Return the scene's figure with its single layer's symbology props replaced by `props`."""
    figure = scene.figure_spec
    layer = list(figure.layers)[0]
    swapped = replace(layer, symbology=replace(layer.symbology, props=props))
    return replace(figure, layers=figure.layers.replace(swapped))


class TestForeignLabels:
    """Static `draw_labels` fills the crs/style a foreign labels layer does not carry."""

    def test_interactive_shape_labels_redraw(self):
        """A labels layer recording only `via`/`column` (the interactive shape) draws on static."""
        source = Map(crs=4326)
        source.labels(POINTS, "fid")
        foreign = _with_props(source, {"via": "labels", "column": "fid"})
        source.close()
        m = Map.from_figure(foreign)
        m.render()
        assert m.artist(m.layer_ids[0]) is not None, (
            "the foreign labels layer drew nothing"
        )
        m.close()

    def test_foreign_labels_keeps_its_recorded_colour_and_size(self):
        """A labels layer recording a non-default colour/size (the web shape) keeps them on static (R2-M1).

        The matrix only checks ids/kinds; this pins that the carried style actually reaches the drawn labels.
        """
        source = Map(crs=4326)
        source.labels(POINTS, "fid")
        web_shape = {
            "via": "labels",
            "column": "fid",
            "text_size": 20.0,
            "color": "#ff0000",
            "halo_color": "#000000",
            "halo_width": 1.0,
        }
        foreign = _with_props(source, web_shape)
        source.close()
        m = Map.from_figure(foreign)
        m.render()
        annotations = m.artist(m.layer_ids[0])
        assert annotations[0].get_fontsize() == 20.0, annotations[0].get_fontsize()
        assert annotations[0].get_color() == "#ff0000", annotations[0].get_color()
        m.close()

    def test_labels_without_a_column_is_refused_by_name(self):
        """A labels layer that records no column is refused with a named ValueError, not a bare KeyError."""
        source = Map(crs=4326)
        source.labels(POINTS, "fid")
        foreign = _with_props(source, {"via": "labels"})
        source.close()
        # from_figure replays (draws) eagerly, so it is the one call that raises — keep it alone in the block
        # (SonarCloud S5778: a pytest.raises body should have a single possibly-throwing call).
        with pytest.raises(ValueError, match="no column to read label text"):
            Map.from_figure(foreign)


class TestForeignText:
    """Static `draw_text` places a web-shape text and keeps the size and colour it recorded."""

    def test_web_shape_text_keeps_size_and_colour(self):
        """A text recording the web style names and no crs draws at its point with that size and colour."""
        source = Map(crs=4326)
        source.text(5.0, 52.0, "Utrecht")
        web_props = {
            "lon": 5.0,
            "lat": 52.0,
            "s": "Utrecht",
            "text_size": 20.0,
            "color": "#ff0000",
            "halo_color": "#000000",
            "halo_width": 2.0,
        }
        foreign = _with_props(source, web_props)
        source.close()
        m = Map.from_figure(foreign)
        m.render()
        art = m.artist(m.layer_ids[0])
        assert art.get_fontsize() == 20.0, art.get_fontsize()
        assert art.get_color() == "#ff0000", art.get_color()
        m.close()

    def test_text_with_a_recorded_crs_is_reprojected(self):
        """A text that records a crs takes the reprojecting branch (not the as-is one)."""
        source = Map(crs=4326)
        source.text(5.0, 52.0, "Utrecht")
        foreign = _with_props(
            source,
            {
                "lon": 5.0,
                "lat": 52.0,
                "crs": 4326,
                "s": "Utrecht",
                "text_size": 12.0,
                "color": "#ffffff",
                "halo_color": "#000000",
                "halo_width": 1.0,
            },
        )
        source.close()
        m = Map.from_figure(foreign)
        m.render()
        assert m.artist(m.layer_ids[0]).get_position() == (5.0, 52.0), m.artist(
            m.layer_ids[0]
        ).get_position()
        m.close()

    def test_text_without_a_halo_draws_no_stroke(self):
        """``halo_width`` of 0 folds to no ``path_effects`` stroke (the no-halo branch)."""
        source = Map(crs=4326)
        source.text(5.0, 52.0, "Utrecht")
        foreign = _with_props(
            source,
            {
                "lon": 5.0,
                "lat": 52.0,
                "s": "Utrecht",
                "text_size": 14.0,
                "color": "#00ff00",
                "halo_color": "#000000",
                "halo_width": 0.0,
            },
        )
        source.close()
        m = Map.from_figure(foreign)
        m.render()
        assert m.artist(m.layer_ids[0]).get_path_effects() == [], m.artist(
            m.layer_ids[0]
        ).get_path_effects()
        m.close()
