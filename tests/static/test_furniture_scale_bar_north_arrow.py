"""Scale-bar and north-arrow furniture on the static tier (SMF-1 / SMF-2).

cleopatra 0.46 ships the drawing methods (`GeoMixin.add_scale_bar` / `add_north_arrow`) and
`digitalearth.base.registry` already registers the `scale_bar` / `north_arrow` furniture, but the static `Map`
exposed no builder to place them. These tests pin the four halves of wiring them in:

- the builders chain (`-> Self`, return `self`) and draw an inset `Axes` reachable through an accessor;
- each records a `Furniture` on the figure description, so it is not an unrecorded one-off like `stamp`;
- the description round-trips (`figure_spec -> to_dict -> from_dict -> draw_figure`) and reproduces the furniture;
- the tier declares `scale_bar` / `north_arrow` as features it supports.
"""

from dataclasses import replace

import matplotlib

matplotlib.use("Agg")

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.colors import Normalize
from matplotlib.text import Text
from pyramids.dataset import Dataset, GeoReference
from pyramids.feature import FeatureCollection

from digitalearth.base.spec import Bounds, FigureSpec, Furniture, LayerTree
from digitalearth.static import Map
from digitalearth.static.builders.decoration import (
    _anchor_from_location,
    _furniture_placement,
    draw_furniture,
)
from digitalearth.static.capabilities import CAPABILITIES


def _on_the_axes(m: Map) -> list[str]:
    """Return what a map's axes holds, as a reader of the picture would list it.

    Args:
        m: The map to read.

    Returns:
        The words of every non-empty text on the axes and its insets, and the class name of every other
        artist, sorted. A scale bar is an inset axes, a backing box and several texts, so a bar left behind
        shows up several times over.
    """
    found = []
    for artist in m.ax.get_children():
        inner = artist.texts if isinstance(artist, Axes) else []
        for held in (artist, *inner):
            words = held.get_text() if isinstance(held, Text) else type(held).__name__
            if words:
                found.append(words)
    return sorted(found)


def _covered(m: Map) -> float:
    """Return the length a map's scale bar covers on its axes, in the units of the x axis.

    Args:
        m: The map to read.

    Returns:
        The distance between the two ends of the bar.
    """
    bar = m.furniture_artist("scale_bar").get_window_extent()
    ends = m.ax.transData.inverted().transform([(bar.x0, bar.y0), (bar.x1, bar.y1)])
    return float(ends[1][0] - ends[0][0])


@pytest.fixture
def dem():
    """A small synthetic single-band raster in a metric CRS, so a scale-bar length reads as ground distance.

    Returns:
        Dataset: a 6x8 increasing-value raster in EPSG:3857 (metres).
    """
    arr = np.arange(48, dtype="float32").reshape(6, 8)
    geo = (0.0, 1000.0, 0.0, 0.0, 0.0, -1000.0)
    return Dataset.from_array(arr=arr, geo_ref=GeoReference(geo=geo, epsg=3857))


class TestScaleBarBuilder:
    """`Map.scale_bar` places a scale bar as recorded furniture and chains."""

    def test_returns_self_and_draws_an_axes(self, dem):
        """scale_bar returns the same Map and the drawn bar is a reachable inset Axes.

        Test scenario:
            A field is drawn, then `scale_bar(2000)`; the call returns `self` and
            `furniture_artist("scale_bar")` is the frameless inset axes cleopatra drew.
        """
        m = Map(crs=3857)
        m.field(dem)
        out = m.scale_bar(2000)
        assert out is m, "scale_bar must return self so the call chains"
        assert isinstance(m.furniture_artist("scale_bar"), Axes), (
            "the drawn bar should be reachable as an Axes"
        )
        m.close()

    def test_records_furniture_on_the_figure(self, dem):
        """The bar is described on the panel, not drawn as an unrecorded artist.

        Test scenario:
            After `scale_bar(2000)`, the figure's one panel carries a `scale_bar` furniture entry.
        """
        m = Map(crs=3857)
        m.field(dem)
        m.scale_bar(2000, label="2 km")
        kinds = [item.kind for item in m.figure_spec.panels[0].furniture]
        assert "scale_bar" in kinds, (
            f"expected a scale_bar furniture entry, got {kinds}"
        )
        m.close()


class TestNorthArrowBuilder:
    """`Map.north_arrow` places a north arrow as recorded furniture and chains."""

    def test_returns_self_and_records_furniture(self, dem):
        """north_arrow returns self and records a north_arrow furniture entry.

        Test scenario:
            After `north_arrow(rotation=0.0)`, the call returns `self` and the panel carries a
            `north_arrow` furniture entry reachable as an inset Axes.
        """
        m = Map(crs=3857)
        m.field(dem)
        out = m.north_arrow()
        assert out is m, "north_arrow must return self so the call chains"
        kinds = [item.kind for item in m.figure_spec.panels[0].furniture]
        assert "north_arrow" in kinds, (
            f"expected a north_arrow furniture entry, got {kinds}"
        )
        assert isinstance(m.furniture_artist("north_arrow"), Axes), (
            "the drawn arrow should be reachable"
        )
        m.close()


class TestFurnitureRoundTrip:
    """Furniture survives `figure_spec -> to_dict -> from_dict -> draw_figure`."""

    def test_scale_bar_and_north_arrow_reproduced_from_a_stored_figure(
        self, dem, tmp_path
    ):
        """A stored figure redraws its furniture into a fresh map.

        Test scenario:
            A map with a field (from a real file so the figure can serialise), a scale bar and a north arrow
            is described, serialised and read back, then drawn into a fresh map; the fresh map's panel carries
            the same two furniture kinds.
        """
        path = tmp_path / "dem.tif"
        dem.io.to_file(str(path))

        src = Map(crs=3857)
        src.field(str(path))
        src.scale_bar(2000, label="2 km")
        src.north_arrow(rotation=0.0)
        stored = src.figure_spec.to_dict()
        src.close()

        redrawn = Map(crs=3857).draw_figure(FigureSpec.from_dict(stored))
        kinds = sorted(item.kind for item in redrawn.figure_spec.panels[0].furniture)
        assert kinds == ["north_arrow", "scale_bar"], (
            f"furniture not reproduced from the stored figure: {kinds}"
        )
        redrawn.close()

    @pytest.mark.parametrize(
        ("frame", "length"),
        [
            pytest.param((0.0, -3000.0, 2000.0, 0.0), 500.0, id="inside-the-data"),
            pytest.param(
                (-50_000.0, -50_000.0, 50_000.0, 50_000.0), 20_000.0, id="around-it"
            ),
            pytest.param(None, 2000.0, id="no-frame"),
        ],
    )
    def test_the_bar_covers_the_length_it_names(self, dem, frame, length):
        """The bar of a rebuilt map is as long on the map as the one it was described from.

        Args:
            dem: The synthetic metric raster fixture, 8 km wide.
            frame: The region the map is framed on, or `None` for one that fits its data.
            length: The length of the bar, in metres.

        Test scenario:
            The bar was sized on the extent of the data and the frame was set after it. On 2 km of an 8 km
            raster it covered a quarter of its length, and the bar of a wider frame did not fit at all. The
            label was right each time, so the bar itself is measured.
        """
        with Map(crs=3857) as first:
            first.field(dem)
            if frame is not None:
                first.set_bounds(frame)
            first.scale_bar(length)
            assert _covered(first) == pytest.approx(length)
            with Map.from_figure(first.figure_spec) as again:
                assert _covered(again) == pytest.approx(length)
                assert again.viewport == first.viewport


class TestScaleBarUnitSystems:
    """A scale bar rounds to a readable ground length when given a unit system (PAR-F3)."""

    @pytest.mark.parametrize("system", ["metric", "imperial", "astro"])
    def test_a_unit_system_is_recorded_and_drawn(self, dem, system):
        """`scale_bar(units=…)` records the system and draws without error.

        Args:
            dem: The synthetic metric raster fixture.
            system: The unit system under test.

        Test scenario:
            The ``units`` and ``metres_per_unit`` keywords ride the furniture ``options`` through to the drawn
            bar, so the recorded entry carries both and an inset axes is produced for each system.
        """
        m = Map(crs=3857)
        m.field(dem)
        assert m is m.scale_bar(2000, units=system, metres_per_unit=1.0)
        item = next(
            f for f in m.figure_spec.panels[0].furniture if f.kind == "scale_bar"
        )
        assert item.options["units"] == system, item.options
        assert item.options["metres_per_unit"] == 1.0, item.options
        assert m.furniture_artist("scale_bar") is not None
        m.close()

    def test_units_survive_a_figure_round_trip(self, dem, tmp_path):
        """A stored figure redraws a unit-system scale bar with the same system and scale.

        Args:
            dem: The synthetic metric raster fixture.
            tmp_path: Temporary directory for the serialisable field source.

        Test scenario:
            A bar given ``units="imperial"`` and a per-unit ground distance is described, serialised and read
            back; the redrawn panel's scale bar carries the same two values, so the unit system is portable, not
            a draw-time-only detail.
        """
        path = tmp_path / "dem.tif"
        dem.io.to_file(str(path))

        src = Map(crs=3857)
        src.field(str(path))
        src.scale_bar(2000, units="imperial", metres_per_unit=111_320.0)
        stored = src.figure_spec.to_dict()
        src.close()

        redrawn = Map(crs=3857).draw_figure(FigureSpec.from_dict(stored))
        item = next(
            f for f in redrawn.figure_spec.panels[0].furniture if f.kind == "scale_bar"
        )
        assert item.options["units"] == "imperial", item.options
        assert item.options["metres_per_unit"] == 111_320.0, item.options
        redrawn.close()


class TestLocationSetsAnchor:
    """A cleopatra `location` sets the abstract corner the panel records."""

    def test_location_maps_to_the_recorded_anchor(self, dem):
        """Passing location='upper right' records the scale bar in the top-right corner.

        Test scenario:
            `scale_bar(2000, location="upper right")` records a furniture entry whose anchor is 'top-right'.
        """
        m = Map(crs=3857)
        m.field(dem)
        m.scale_bar(2000, location="upper right")
        item = next(
            f for f in m.figure_spec.panels[0].furniture if f.kind == "scale_bar"
        )
        assert item.anchor == "top-right", (
            f"location should map to the top-right anchor, got {item.anchor!r}"
        )
        m.close()


class TestAnchorDrivesDrawnPosition:
    """An explicit `anchor=` moves the drawn furniture, not only the recorded corner (L1)."""

    def test_anchor_top_right_draws_in_the_upper_half(self, dem):
        """`scale_bar(anchor="top-right")` both records top-right and draws the bar in the upper half.

        Test scenario:
            With no `location=`, an explicit `anchor="top-right"` derives cleopatra's `location`, so the drawn
            inset axes sits in the upper half (y0 > 0.5) and the recorded corner agrees.
        """
        m = Map(crs=3857)
        m.field(dem)
        m.scale_bar(2000, anchor="top-right")
        item = next(
            f for f in m.figure_spec.panels[0].furniture if f.kind == "scale_bar"
        )
        assert item.anchor == "top-right", "the recorded corner should be top-right"
        y0 = float(m.furniture_artist("scale_bar").get_position().y0)
        assert y0 > 0.5, (
            f"anchor='top-right' should draw in the upper half, got y0={y0}"
        )
        m.close()


class TestRecordedAnchorMatchesDrawnCorner:
    """The recorded Furniture.anchor always matches the corner the bar is actually drawn in (M1/L1)."""

    def test_default_scale_bar_records_and_draws_the_registered_corner(self, dem):
        """A default `scale_bar(2000)` draws in — and records — the registry's default corner (bottom-left).

        Test scenario:
            With no anchor/location, the registered default anchor (bottom-left) drives both the record and
            the drawing, instead of leaving the draw to cleopatra's own differing default (lower right).
        """
        m = Map(crs=3857)
        m.field(dem)
        m.scale_bar(2000)
        item = next(
            f for f in m.figure_spec.panels[0].furniture if f.kind == "scale_bar"
        )
        assert item.anchor == "bottom-left", (
            f"default anchor should be bottom-left, got {item.anchor!r}"
        )
        pos = m.furniture_artist("scale_bar").get_position()
        assert pos.x0 < 0.5, f"default bar should draw at the left, got x0={pos.x0}"
        assert pos.y0 < 0.5, f"default bar should draw at the bottom, got y0={pos.y0}"
        m.close()

    def test_explicit_location_wins_over_anchor_in_the_record(self, dem):
        """When both are given, an explicit `location` drives drawing and the record follows it, not `anchor`.

        Test scenario:
            `scale_bar(2000, anchor="top-right", location="lower left")` draws lower-left and records
            bottom-left (the location's corner), matching the docstring — not top-right.
        """
        m = Map(crs=3857)
        m.field(dem)
        m.scale_bar(2000, anchor="top-right", location="lower left")
        item = next(
            f for f in m.figure_spec.panels[0].furniture if f.kind == "scale_bar"
        )
        assert item.anchor == "bottom-left", (
            f"an explicit location should win the record, got {item.anchor!r}"
        )
        pos = m.furniture_artist("scale_bar").get_position()
        assert pos.x0 < 0.5, f"the bar should draw at the left, got x0={pos.x0}"
        assert pos.y0 < 0.5, f"the bar should draw at the bottom, got y0={pos.y0}"
        m.close()


class TestDrawFurnitureRefusals:
    """The furniture drawer refuses a kind it does not draw, and a scale bar with no length."""

    def test_unknown_kind_is_refused(self):
        """A registered-but-undrawn furniture kind is refused by the static drawer.

        Test scenario:
            `draw_furniture(ax, Furniture("attribution"))` raises KeyError — 'attribution' is a registered
            furniture kind, but not one the static tier draws.
        """
        fig, ax = plt.subplots()
        attribution = Furniture("attribution")
        with pytest.raises(KeyError, match="draws no"):
            draw_furniture(ax, attribution)
        plt.close(fig)

    def test_scale_bar_without_length_is_refused(self):
        """A scale_bar furniture carrying no length is refused.

        Test scenario:
            `draw_furniture(ax, Furniture("scale_bar"))` raises KeyError naming the missing 'length'.
        """
        fig, ax = plt.subplots()
        lengthless = Furniture("scale_bar")
        with pytest.raises(KeyError, match="needs a 'length'"):
            draw_furniture(ax, lengthless)
        plt.close(fig)


class TestFurnitureHelpers:
    """Direct coverage of the placement helpers' edge branches."""

    def test_anchor_from_location_none_returns_none(self):
        """`_anchor_from_location(None)` returns None (take the registered default).

        Test scenario:
            With no cleopatra location, there is no anchor to derive.
        """
        assert _anchor_from_location(None) is None, (
            "no location means no derived anchor"
        )

    def test_placement_leaves_an_unmapped_anchor_without_a_location(self):
        """An anchor outside the four corners injects no location and is left for Furniture to refuse.

        Test scenario:
            `_furniture_placement("scale_bar", "middle", {})` records "middle" and adds no location.
        """
        spec, recorded = _furniture_placement("scale_bar", "middle", {})
        assert recorded == "middle", (
            "the unmapped anchor is still recorded (Furniture refuses it later)"
        )
        assert "location" not in spec, (
            "no cleopatra location is injected for an unmapped anchor"
        )

    def test_furniture_artist_refuses_an_unplaced_kind(self, dem):
        """`furniture_artist` raises KeyError for a kind that was never placed.

        Test scenario:
            A map with only a scale bar has no north arrow to hand back.
        """
        m = Map(crs=3857)
        m.field(dem)
        m.scale_bar(2000)
        with pytest.raises(KeyError, match="no 'north_arrow' furniture"):
            m.furniture_artist("north_arrow")
        m.close()


class TestCapabilitiesDeclareFurniture:
    """The tier declares the two furniture kinds it now supports."""

    def test_features_name_scale_bar_and_north_arrow(self):
        """CAPABILITIES.features contains scale_bar and north_arrow.

        Test scenario:
            Both furniture names are advertised as features the static tier supports.
        """
        assert "scale_bar" in CAPABILITIES.features, (
            "scale_bar must be declared as a supported feature"
        )
        assert "north_arrow" in CAPABILITIES.features, (
            "north_arrow must be declared as a supported feature"
        )


class TestPlacingAKindAgain:
    """A panel carries one item of each kind, and the axes shows the one it carries."""

    def test_a_second_scale_bar_takes_the_first_off_the_axes(self, dem):
        """Two calls leave what the second alone would have drawn.

        Args:
            dem: The synthetic metric raster fixture.

        Test scenario:
            The panel described the 2000 m bar and the axes showed both, one painted over the other.
        """
        with Map(crs=3857) as once, Map(crs=3857) as twice:
            once.field(dem).north_arrow(rotation=0.0).scale_bar(2000)
            twice.field(dem).scale_bar(1000).north_arrow(rotation=0.0).scale_bar(2000)
            assert _on_the_axes(twice) == _on_the_axes(once)
            lengths = [
                item.options["length"]
                for item in twice.figure_spec.panels[0].furniture
                if item.kind == "scale_bar"
            ]
            assert lengths == [2000]

    @pytest.mark.parametrize(
        "asked",
        [{"length": 90_000}, {"length": 1000, "color": "not-a-colour"}],
        ids=["longer-than-the-axes", "a-colour-nobody-knows"],
    )
    def test_a_refused_second_bar_leaves_the_first_alone(self, dem, asked):
        """A bar that cannot be drawn costs the map neither its own bar nor an unfinished one.

        Args:
            dem: The synthetic metric raster fixture.
            asked: A bar cleopatra refuses, before it draws anything or after it has started.
        """
        with Map(crs=3857) as m:
            m.field(dem).scale_bar(2000)
            before, placed = _on_the_axes(m), m.furniture_artist("scale_bar")
            with pytest.raises(ValueError):
                m.scale_bar(**asked)
            assert _on_the_axes(m) == before
            assert m.furniture_artist("scale_bar") is placed


class TestDrawingAFigureOverFurniture:
    """`draw_figure` replaces a map's furniture as it replaces its layers."""

    def test_the_maps_own_furniture_comes_off(self, dem):
        """The axes ends up holding what a fresh map of the same figure holds.

        Args:
            dem: The synthetic metric raster fixture.

        Test scenario:
            Both maps carry a bar and an arrow. The map's own were dropped from its record and left on
            the axes, so two bars with different labels were painted over each other.
        """
        with Map(crs=3857) as theirs, Map(crs=3857) as m:
            theirs.field(dem, name="t").scale_bar(1000).north_arrow(rotation=0.0)
            m.field(dem, name="m").scale_bar(2000).north_arrow(rotation=0.0)
            figure = theirs.figure_spec
            m.draw_figure(figure)
            with Map.from_figure(figure) as fresh:
                assert _on_the_axes(m) == _on_the_axes(fresh)
            placed = m.furniture_artist("scale_bar")
            assert placed in m.ax.child_axes

    def test_a_figure_without_furniture_leaves_none(self, dem):
        """Nothing is left on the axes that the figure does not describe.

        Args:
            dem: The synthetic metric raster fixture.
        """
        with Map(crs=3857) as theirs, Map(crs=3857) as m:
            theirs.field(dem, name="t")
            m.field(dem, name="m").scale_bar(2000).north_arrow(rotation=0.0)
            m.draw_figure(theirs.figure_spec)
            assert _on_the_axes(m) == _on_the_axes(theirs)
            assert m.figure_spec.panels[0].furniture == ()
            with pytest.raises(KeyError, match="placed furniture is"):
                m.furniture_artist("scale_bar")

    def test_the_maps_own_figure_leaves_one_of_each(self, dem):
        """Redrawing what the map shows changes nothing on the axes.

        Args:
            dem: The synthetic metric raster fixture.
        """
        with Map(crs=3857) as m:
            m.field(dem).scale_bar(2000).north_arrow(rotation=0.0)
            before = _on_the_axes(m)
            m.draw_figure(m.figure_spec).draw_figure(m.figure_spec)
            assert _on_the_axes(m) == before

    def test_a_refused_layer_leaves_the_furniture_on_the_axes(self, dem):
        """The old bar comes off only once the new layers are drawn.

        Args:
            dem: The synthetic metric raster fixture.

        Test scenario:
            The figure's second layer is of a kind this backend has no drawer for.
        """
        with Map(crs=3857) as theirs, Map(crs=3857) as m:
            theirs.field(dem, name="t").field(dem, name="top").scale_bar(1000)
            figure = theirs.figure_spec
            drawn, last = tuple(figure.layers)
            refused = replace(
                figure, layers=LayerTree((drawn, replace(last, kind="terrain")))
            )
            m.field(dem, name="m").scale_bar(2000)
            before, placed = _on_the_axes(m), m.furniture_artist("scale_bar")
            with pytest.raises(KeyError, match="does not draw 'terrain' layers"):
                m.draw_figure(refused)
            assert _on_the_axes(m) == before
            assert m.furniture_artist("scale_bar") is placed

    def test_a_refused_scale_bar_takes_the_layers_back_too(self, dem):
        """A figure whose furniture cannot be drawn is refused whole.

        Args:
            dem: The synthetic metric raster fixture.

        Test scenario:
            The map is framed on 500 m and the figure carries a bar of 2000 m, which does not fit. The
            arrow before it in the figure does, so there is something half-done to take off. The layers
            were drawn by then, and stayed, while the map's own bar stayed on the axes described by
            nothing.
        """
        with Map(crs=3857) as theirs, Map(crs=3857) as m:
            theirs.field(dem, name="t").north_arrow(rotation=0.0).scale_bar(2000)
            m.field(dem, name="m", norm=Normalize(0.0, 99.0))
            m.set_bounds([0.0, -500.0, 500.0, 0.0]).scale_bar(100)
            figure, own = theirs.figure_spec, m.figure_spec
            before, placed = _on_the_axes(m), m.furniture_artist("scale_bar")
            with pytest.raises(ValueError, match="does not fit"):
                m.draw_figure(figure)
            assert _on_the_axes(m) == before
            assert m.furniture_artist("scale_bar") is placed
            assert (m.figure_spec.layers, m.figure_spec.sources) == (
                own.layers,
                own.sources,
            )
            assert m.figure_spec.panels[0].furniture == own.panels[0].furniture
            assert m.artist("m").get_clim() == (0.0, 99.0)
            assert m._layer_placements == {"m": "in the display CRS"}

    def test_a_refused_scale_bar_takes_the_frame_back(self, dem):
        """The map is framed for the bar, and looks where it looked when the bar is refused.

        Args:
            dem: The synthetic metric raster fixture.

        Test scenario:
            The figure is framed on 500 m and its bar is 2000 m long, so the frame is set and the bar does
            not fit. Both maps hold the same graticule, whose lines are cut to the view: nine meridians for
            the map's own frame, and two for the refused one.
        """
        with Map(crs=3857) as theirs, Map(crs=3857) as m:
            theirs.field(dem, name="t").graticule(0.01, labels=False, name="grid")
            theirs.scale_bar(2000)
            view = replace(
                theirs.viewport, bounds=Bounds(100.0, -600.0, 600.0, -100.0, 3857)
            )
            figure = theirs.figure_spec
            figure = replace(figure, panels=(replace(figure.panels[0], view=view),))
            m.field(dem, name="m").set_bounds((-500.0, -2000.0, 7500.0, 500.0))
            m.graticule(0.01, labels=False, name="grid").scale_bar(1000)
            own, before = m.figure_spec, _on_the_axes(m)
            limits = (m.ax.get_xlim(), m.ax.get_ylim())
            lines = [line.tolist() for line in m.artist("grid")]
            with pytest.raises(ValueError, match="does not fit"):
                m.draw_figure(figure)
            kept = (m.ax.get_xlim(), m.ax.get_ylim())
            assert kept == limits
            assert m.figure_spec == own
            assert _on_the_axes(m) == before
            assert [line.tolist() for line in m.artist("grid")] == lines
            assert _covered(m) == pytest.approx(1000.0)

    def test_drawing_the_old_layers_again_does_not_move_the_view(self, dem):
        """The view goes back after the layers, in whatever order they are drawn again.

        Args:
            dem: The synthetic metric raster fixture, 8 km wide.

        Test scenario:
            The map's wells lie 20 km beyond its raster, and the figure has wells under the same id. So the
            wells are drawn again first and the raster after them, and a raster frames the axes on itself.
        """
        wells = gpd.GeoDataFrame(geometry=gpd.points_from_xy([0, 20_000], [0, -20_000]))
        with Map(crs=3857) as theirs, Map(crs=3857) as m:
            for each in (m.field(dem, name="dem"), theirs):
                each.points(FeatureCollection(wells.set_crs(3857)), name="wells")
            long = Furniture("scale_bar", options={"length": 90_000})
            figure = theirs.figure_spec
            figure = replace(
                figure, panels=(replace(figure.panels[0], furniture=(long,)),)
            )
            limits = (m.ax.get_xlim(), m.ax.get_ylim())
            assert limits[0][1] > 20_000
            with pytest.raises(ValueError, match="does not fit"):
                m.draw_figure(figure)
            kept = (m.ax.get_xlim(), m.ax.get_ylim())
            assert kept == limits
