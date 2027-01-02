"""Keyed-XYZ basemap dispatch on the interactive tier (#160).

Named ``test_interactive_*`` so the ``test-interactive`` pixi task — which globs
``tests/test_interactive_*.py`` and runs in the ``interactive`` env — actually picks it up.

Nothing here needs a real Planet key or the network.
"""

import pytest

FAKE_KEY = "FAKE-KEY-NOT-REAL"


@pytest.fixture(autouse=True)
def _need_engine(monkeypatch):
    """Skip the module without the interactive extra, and give every test a credential that is not a real key.

    Args:
        monkeypatch: pytest's environment patcher, which restores the environment afterwards.
    """
    pytest.importorskip("geoviews")
    monkeypatch.setenv("PLANET_API_KEY", FAKE_KEY)


class TestInteractiveTierDispatch:
    """``InteractiveMap.tiles`` resolving a keyed preset (HoloViz / GeoViews)."""

    def test_the_preset_becomes_a_wmts_with_upper_cased_placeholders(self):
        """GeoViews wants ``{Z}/{X}/{Y}``, so the lower-case template is converted on the way in.

        Test scenario:
            Handing GeoViews the lower-case form yields a WMTS that requests literal ``{z}`` tiles.
        """
        from digitalearth.interactive import InteractiveMap

        m = InteractiveMap().basemap("Planet.NICFI", preset={"date": "2024-01"})
        url = m.layers[0].data
        assert "{Z}/{X}/{Y}" in url, f"placeholders were not upper-cased: {url}"
        assert FAKE_KEY in url, "the credential never reached the element"
        assert "planet_medres_normalized_analytic_2024-01_mosaic" in url, (
            f"wrong mosaic: {url}"
        )

    def test_preset_keywords_without_a_preset_provider_are_refused(self):
        """``preset=`` means nothing to a catalog provider, so it is an error rather than ignored.

        Test scenario:
            Silently dropping it would render CartoLight while the caller believed they got NICFI.
        """
        from digitalearth.interactive import InteractiveMap

        interactive_map = InteractiveMap()
        with pytest.raises(ValueError, match="no preset keywords"):
            interactive_map.basemap("CartoLight", preset={"date": "2024-01"})

    def test_ordinary_providers_are_unaffected(self):
        """A catalog name still resolves through the GeoViews tile sources as before."""
        from digitalearth.interactive import InteractiveMap

        assert InteractiveMap().basemap("CartoLight").layers, (
            "the ordinary tile path stopped working"
        )


class TestUpperPlaceholders:
    """The Bokeh placeholder casing, which lives in this backend rather than in ``base/``."""

    def test_every_copy_of_the_three_tokens_is_upper_cased(self):
        """GeoViews substitutes ``{Z}/{X}/{Y}`` case-sensitively, so each copy has to be rewritten.

        Test scenario:
            The path placeholders and a second ``{z}`` in the query string both change; the credential
            and the other query parameters do not. The name previously claimed only the tile-coordinate
            *path* was touched, which the second ``{z}`` contradicts.
        """
        from digitalearth.interactive.decoration.decoration import _upper_placeholders

        out = _upper_placeholders("https://a/{z}/{x}/{y}.png?api_key=abc&m={z}x")
        assert out == "https://a/{Z}/{X}/{Y}.png?api_key=abc&m={Z}x", out

    def test_no_other_placeholder_is_touched(self):
        """``{mosaic}`` and ``{api_key}`` are the tile service's, not Bokeh's, and must survive as they are."""
        from digitalearth.interactive.decoration.decoration import _upper_placeholders

        out = _upper_placeholders("https://a/{mosaic}/{z}/{x}/{y}?k={api_key}")
        assert out == "https://a/{mosaic}/{Z}/{X}/{Y}?k={api_key}", out


class TestAttributionIsCarried:
    """NICFI is non-commercial-only, so its attribution is a licence obligation, not decoration."""

    @staticmethod
    def _rendered(element):
        """Render an element and return its figure title and every tile attribution in it.

        Args:
            element: A HoloViews/GeoViews element or overlay.

        Returns:
            ``(title, attributions)`` as Bokeh built them — what a viewer actually gets.
        """
        import holoviews as hv

        figure = hv.render(element)
        attributions = [
            renderer.tile_source.attribution
            for renderer in figure.renderers
            if getattr(renderer, "tile_source", None) is not None
        ]
        return figure.title.text, attributions

    def test_the_rendered_tiles_carry_the_attribution(self):
        """Bokeh's slot for this is the tile source, which is what its attribution control shows.

        Test scenario:
            Setting the element ``label`` instead put the text in the plot *title*, which is not an
            attribution and is not where anyone looks for one.
        """
        from digitalearth.interactive import InteractiveMap

        m = InteractiveMap().basemap("Planet.NICFI", preset={"date": "2024-01"})
        _, attributions = self._rendered(m.layers[0])
        assert attributions, "the rendered tiles carry no attribution at all"
        assert "Planet Labs" in attributions[0], attributions[0]
        assert "non-commercial" in attributions[0], "the licence note was dropped"

    def test_it_survives_an_overlay_with_data(self):
        """Tiles are only ever useful underneath data, so that is the case that has to work.

        Test scenario:
            An element label reaches the title only when the element *is* the plot; overlay it and the
            title comes from the Overlay, so the attribution was displayed nowhere at all.
        """
        import holoviews as hv

        from digitalearth.interactive import InteractiveMap

        m = InteractiveMap().basemap("Planet.NICFI", preset={"date": "2024-01"})
        _, attributions = self._rendered(m.layers[0] * hv.Points([(0.0, 0.0)]))
        assert any("Planet Labs" in text for text in attributions), attributions

    def test_the_plot_title_is_left_alone(self):
        """The title belongs to the caller; writing the attribution there silently overrode it."""
        from digitalearth.interactive import InteractiveMap

        m = InteractiveMap().basemap("Planet.NICFI", preset={"date": "2024-01"})
        title, _ = self._rendered(m.layers[0])
        assert title == "", f"the attribution hijacked the title: {title!r}"
        assert m.layers[0].label == "", (
            "the element key was changed, so .opts/.select stop matching"
        )

    def test_the_credential_is_not_in_the_attribution(self):
        """The attribution is displayed to every viewer; the key must not travel with it."""
        from digitalearth.interactive import InteractiveMap

        m = InteractiveMap().basemap("Planet.NICFI", preset={"date": "2024-01"})
        _, attributions = self._rendered(m.layers[0])
        assert FAKE_KEY not in "".join(attributions), (
            "the credential leaked into the attribution"
        )


class TestTheAttributionHookLeavesOtherRenderersAlone:
    """A figure holds the data renderers too, and the hook must only touch the tile sources."""

    def test_only_tile_renderers_are_written_to(self):
        """The hook walks every renderer in the plot, so it has to recognise which ones are tiles.

        Test scenario:
            A glyph renderer has no ``tile_source``; assigning an attribution to one would either fail
            or invent an attribute on someone else's object.
        """
        from digitalearth.interactive.decoration.decoration import _attribution_hook

        class TileRenderer:
            """Stands in for a Bokeh tile renderer."""

            def __init__(self):
                self.tile_source = type("Source", (), {"attribution": ""})()

        class GlyphRenderer:
            """Stands in for a Bokeh glyph renderer, which has no tile source."""

        tiles, glyphs = TileRenderer(), GlyphRenderer()
        plot = type(
            "Plot",
            (),
            {"handles": {"plot": type("Fig", (), {"renderers": [glyphs, tiles]})()}},
        )()
        _attribution_hook("ATTR")(plot, None)

        assert tiles.tile_source.attribution == "ATTR", (
            "the tile source was not written to"
        )
        assert not hasattr(glyphs, "tile_source"), (
            "the hook invented an attribute on a glyph renderer"
        )


class TestAProviderWhoseOwnFieldsAreInItsTemplate:
    """A provider built with the key already substituted in cannot be written down at all."""

    @staticmethod
    def _leaky_provider():
        """Return a provider whose `url` *and* `name` both carry its credential verbatim.

        Returns:
            An `xyzservices.TileProvider` with no spelling left that a figure could hold.
        """
        import xyzservices

        return xyzservices.TileProvider(
            name=f"Example {FAKE_KEY}",
            url=f"https://tiles.example/{FAKE_KEY}/{{z}}/{{x}}/{{y}}.png",
            attribution="(c) Example",
            apikey=FAKE_KEY,
        )

    def test_it_is_described_as_nothing(self):
        """A figure carries a description, and a description is shared — so it carries no credential.

        Test scenario:
            The loop tries `url` and then `name`, and both are rejected here because the key appears in
            them verbatim. Falling out of that loop with no answer is the case that must be `None`:
            returning the last spelling tried, or the provider itself, writes the credential into every
            saved figure and every notebook that holds one.
        """
        from digitalearth.interactive.decoration.decoration import _provider_description

        assert _provider_description(self._leaky_provider()) is None, (
            "a provider with no credential-free spelling must be described as nothing"
        )

    def test_a_template_that_still_holds_its_placeholder_is_described_by_url(self):
        """The positive control: the ordinary provider, whose key is still a ``{apikey}`` token.

        Test scenario:
            Without this, a guard that answered `None` for every provider would pass the check above and
            silently drop every basemap from every figure.
        """
        import xyzservices

        from digitalearth.interactive.decoration.decoration import _provider_description

        template = "https://tiles.example/{z}/{x}/{y}.png?k={apikey}"
        ordinary = xyzservices.TileProvider(
            name="Example",
            url=template,
            attribution="(c) Example",
            apikey=FAKE_KEY,
        )
        assert _provider_description(ordinary) == template, (
            "a provider whose template still holds its placeholder is describable"
        )


class TestAProviderDescribedByItsNameDrawsBackFromTheFigure:
    """The middle branch of `_provider_description`: a provider written down as its own name (round 2, M9).

    The credential guard rejects a `url` in which any non-public field's value appears verbatim, because
    such a template may be one a key was substituted into. Esri's polar maps carry `variant="Arctic_Imagery"`
    and HERE's carry `variant="explore.day"`, both of which appear in their own templates, so 22 of the 880
    catalogued providers fall through to being described by **name**. `_build_tiles` resolved only the
    GeoViews catalog, which spells those names without the dot, so the written figure raised
    `ValueError: unknown tile provider 'Esri.ArcticImagery'` when it was drawn back.

    The guard is left as it is — it leaks no key across all 880 — and the resolution is what changed.
    """

    @staticmethod
    def _described_by_name():
        """Return the catalogued providers the description writes down as their own name.

        Returns:
            `{name: provider}` for every `xyzservices` provider whose `url` the credential guard rejects,
            so that its name is what a figure carries.
        """
        import xyzservices
        import xyzservices.providers as xyz

        from digitalearth.interactive.decoration.decoration import _provider_description

        found = {}

        def walk(bunch):
            """Collect the leaf providers of one `xyzservices` bunch.

            Args:
                bunch: A `xyzservices.Bunch`, which nests providers by service.
            """
            for value in bunch.values():
                if isinstance(value, xyzservices.TileProvider):
                    found[value.name] = value
                else:
                    walk(value)

        walk(xyz)
        return {
            name: provider
            for name, provider in found.items()
            if _provider_description(provider) == name
        }

    def test_the_branch_is_reachable_at_all(self):
        """The positive control: something really is described by name, or the rest proves nothing."""
        by_name = self._described_by_name()
        assert by_name, "no catalogued provider is described by its name any more"

    def test_every_name_the_description_writes_can_be_resolved_back(self):
        """A figure that writes cleanly must draw back; a name it cannot resolve breaks that promise.

        Test scenario:
            The whole catalog rather than one provider, because the failing set is decided by which
            services happen to repeat a field value inside their own URL — a property of the catalog,
            which moves with every `xyzservices` release. A credential is passed for all of them: 17 of
            the 22 are HERE styles, which need one, and a figure never carries a key, so the key is the
            map's to supply.
        """
        from digitalearth.interactive import InteractiveMap

        interactive_map = InteractiveMap()
        refused = {}
        try:
            for name in self._described_by_name():
                try:
                    interactive_map._build_tiles(name, FAKE_KEY)
                except Exception as err:  # the failure under test is the refusal itself
                    refused[name] = f"{type(err).__name__}: {err}"
        finally:
            interactive_map.close()
        assert not refused, f"{len(refused)} described names did not resolve: {refused}"

    def test_a_keyless_polar_provider_keeps_its_own_tiles(self):
        """Resolving by name must reach the same service, not a near-miss with a similar name.

        Test scenario:
            `Esri.ArcticImagery` is spelled `EsriArcticImagery` in the GeoViews catalog and
            `Esri.AntarcticImagery` sits one letter away, so a fallback that matched loosely could hand
            back the wrong pole without anything noticing.
        """
        from digitalearth.interactive import InteractiveMap

        interactive_map = InteractiveMap()
        try:
            element = interactive_map._build_tiles("Esri.ArcticImagery", None)
        finally:
            interactive_map.close()
        assert "Arctic_Imagery" in str(element.data), element.data

    def test_a_name_nothing_catalogues_is_still_refused_by_name(self):
        """The fallback must not turn a typo into a silent blank basemap.

        Test scenario:
            The refusal is what tells a caller a provider name is wrong; widening resolution must not
            widen it into accepting anything.
        """
        from digitalearth.interactive import InteractiveMap

        interactive_map = InteractiveMap()
        try:
            with pytest.raises(ValueError, match="unknown tile provider"):
                interactive_map._build_tiles("NoSuchProviderAnywhere", None)
        finally:
            interactive_map.close()

    def test_a_keyed_provider_resolved_by_name_says_so_when_no_key_is_held(self):
        """Resolving a name must not draw a service's `{apiKey}` placeholder as if it were a URL.

        Test scenario:
            A figure carries no credential by design, so a HERE basemap read back on another machine has
            none. Building its template unfilled would request tiles that 404 with nothing said; the
            refusal names the field, as the keyed preset and the Stadia entry already do.
        """
        from digitalearth.interactive import InteractiveMap

        interactive_map = InteractiveMap()
        try:
            with pytest.raises(ImportError, match="needs an api_key"):
                interactive_map._build_tiles("HERE.exploreDay", None)
        finally:
            interactive_map.close()

    def test_a_key_that_is_held_reaches_the_template(self):
        """The positive control for the refusal above: with a key, the same name draws.

        Test scenario:
            Without this, making `_build_tiles` refuse every keyed provider outright would pass the check
            above while taking the basemap away from every caller who did supply a key.
        """
        from digitalearth.interactive import InteractiveMap

        interactive_map = InteractiveMap()
        try:
            element = interactive_map._build_tiles("HERE.exploreDay", FAKE_KEY)
        finally:
            interactive_map.close()
        url = str(element.data)
        assert FAKE_KEY in url, f"the credential never reached the template: {url}"
        assert "{Z}/{X}/{Y}" in url, f"placeholders were not upper-cased: {url}"


class TestACartoBasemap:
    """CARTO serves its raster basemaps with a key only, and a watermark without one (#914)."""

    @pytest.fixture(autouse=True)
    def _no_key(self, monkeypatch):
        """Start without a key, whatever the machine has."""
        monkeypatch.delenv("CARTO_API_KEY", raising=False)

    def test_a_key_reaches_the_address(self):
        """And stays out of the figure, as every key does."""
        from digitalearth.interactive import InteractiveMap

        m = InteractiveMap().basemap("CartoLight", api_key="abc")
        assert m.layers[0].data.endswith("/light_all/{Z}/{X}/{Y}.png?key=abc")
        assert "abc" not in str(m.figure_spec.to_dict())

    def test_a_preset_is_refused_although_there_is_a_key(self):
        """A CARTO raster has no dates, so a caller who gave one is told, and not shown another picture."""
        from digitalearth.interactive import InteractiveMap

        interactive_map = InteractiveMap()
        with pytest.raises(ValueError, match="takes no preset keywords; \\['date'\\]"):
            interactive_map.basemap(
                "CartoDark", api_key="abc", preset={"date": "2024-01"}
            )

    def test_without_one_the_map_is_drawn_and_the_reason_given(self):
        """Also for the one the constructor names."""
        from loguru import logger

        from digitalearth.interactive import InteractiveMap

        said = []
        sink = logger.add(lambda message: said.append(str(message)), level="WARNING")
        try:
            m = InteractiveMap(crs=3857, tiles="CartoDark")
            m.render()
        finally:
            logger.remove(sink)
        assert m.layers
        assert [("CARTO_API_KEY" in line) for line in said] == [True]

    def test_no_basemap_a_viewer_can_pick_needs_a_key(self):
        """The menu has no place to give one."""
        from digitalearth.base.basemaps import is_carto_basemap, is_keyed_basemap
        from digitalearth.interactive.app.dashboard import _BASEMAP_CHOICES

        assert not any(
            is_carto_basemap(each) or is_keyed_basemap(each)
            for each in _BASEMAP_CHOICES
        )
