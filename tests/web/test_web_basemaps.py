"""Keyed-XYZ basemap dispatch on the web tier (#160).

Named ``test_web_*`` so the ``test-web`` pixi task — which globs ``tests/test_web_*.py`` and runs in the
``web`` env — actually picks it up. Filed under ``test_basemaps.py`` these were skipped in every CI job,
because no tier task globbed that name and the ``dev`` env has no maplibre.

Nothing here needs a real Planet key or the network.
"""

import pytest

FAKE_KEY = "FAKE-KEY-NOT-REAL"


@pytest.fixture(autouse=True)
def _need_engine(monkeypatch):
    """Skip the module without the web extra, and give every test a credential that is not a real key.

    Args:
        monkeypatch: pytest's environment patcher, which restores the environment afterwards.
    """
    pytest.importorskip("maplibre")
    monkeypatch.setenv("PLANET_API_KEY", FAKE_KEY)


def _first_raster_source(web_map):
    """Return the source spec the map registered, by replaying its layers against a recorder.

    Args:
        web_map: A `WebMap` a basemap has been added to.

    Returns:
        The first registered source dict — the only way to see the spec without rendering a widget.
    """
    recorded = {}

    class Recorder:
        """Captures what a layer registers instead of building a MapLibre widget."""

        def add_source(self, src_id, source):
            """Record the source spec."""
            recorded[src_id] = source

        def add_layer(self, layer):
            """Ignore the layer; only the source is under test."""

    # The queue, not `layers`: `_apply_layer` takes the entries the widget build hands it,
    # and `layers` reports each described entry already resolved to the object it drew.
    for entry in web_map._queued:
        web_map._apply_layer(Recorder(), entry)
    assert recorded, "no source was registered"
    return next(iter(recorded.values()))


class TestWebTierDispatch:
    """``WebMap.basemap`` resolving a keyed preset (MapLibre)."""

    def test_the_preset_becomes_a_raster_source_carrying_the_key(self):
        """The web tier emits the tile URL into a MapLibre raster source.

        Test scenario:
            Replaying the registered layer against a recorder is the only way to see the source spec
            without rendering a widget.
        """
        from digitalearth.web import WebMap

        recorded = {}

        class Recorder:
            def add_source(self, src_id, source):
                recorded[src_id] = source

            def add_layer(self, layer):
                pass

        m = WebMap().basemap("Planet.NICFI", preset={"date": "2024-01"})
        # The queue, not `layers`: `_apply_layer` takes the entries the widget build hands it,
        # and `layers` reports each described entry already resolved to the object it drew.
        for entry in m._queued:
            m._apply_layer(Recorder(), entry)
        assert recorded, "no source was registered"
        source = next(iter(recorded.values()))
        assert source["type"] == "raster", (
            f"expected a raster source, got {source['type']!r}"
        )
        assert FAKE_KEY in source["tiles"][0], "the credential never reached the source"
        assert "Planet Labs" in source["attribution"], "the attribution was not carried"

    def test_a_preset_on_an_ordinary_provider_is_refused(self):
        """A preset means nothing to CartoDark, so it is an error rather than a silent no-op.

        Test scenario:
            Silently ignoring it would render the wrong basemap and look like the preset failed.
        """
        from digitalearth.web import WebMap

        web_map = WebMap()
        with pytest.raises(ValueError, match="no preset keywords"):
            web_map.basemap("CartoDark", preset={"date": "2024-01"})

    def test_the_unknown_provider_error_lists_the_presets(self):
        """A caller who mistypes a preset should see the presets among the options.

        Test scenario:
            The message previously listed only the four token-free names.
        """
        from digitalearth.web import WebMap

        web_map = WebMap()
        with pytest.raises(ValueError, match=r"Planet\.NICFI"):
            web_map.basemap("NotARealBasemap")

    def test_ordinary_providers_still_work(self):
        """The four token-free basemaps are unaffected by the dispatch."""
        from digitalearth.web import WebMap

        assert WebMap().basemap("CartoDark").layers, (
            "the ordinary basemap path stopped registering layers"
        )


class TestPresetKeywordErrors:
    """M6: a typo'd style keyword must not be blamed on the preset machinery."""

    def test_a_misspelled_style_keyword_is_a_type_error(self):
        """``opacty=`` is a typo for ``opacity``, not an attempt to use a preset.

        Test scenario:
            ``**preset`` swallows every unknown keyword, so before this the caller was told their
            "preset keywords" were wrong — about a preset they never mentioned.
        """
        from digitalearth.web import WebMap

        web_map = WebMap()
        with pytest.raises(TypeError, match="opacty"):
            web_map.basemap("CartoDark", opacty=0.5)

    def test_a_preset_keyword_written_loose_is_an_unexpected_argument(self):
        """With `preset` an explicit parameter, there is no ``**preset`` left to swallow anything.

        Test scenario:
            ``date=`` was a preset keyword the signature absorbed; now Python reports it the same way it
            reports any other keyword the method does not take.
        """
        from digitalearth.web import WebMap

        web_map = WebMap()
        with pytest.raises(TypeError, match="date"):
            web_map.basemap("CartoDark", date="2024-01")


class TestSavedOutputCarriesTheKey:
    """H1: the exposure the module docstring warns about is pinned here, not left to be discovered."""

    def test_the_html_contains_the_credential(self):
        """A saved web map is a secret, because the browser needs the key to fetch the tiles.

        Test scenario:
            This is how an XYZ service authenticates and cannot be avoided, so it is asserted rather
            than guarded — if a future change ever strips the key, the basemap silently stops loading
            and this test says why. The module docstring documents the same thing in prose.
        """
        from digitalearth.web import WebMap

        html = WebMap().basemap("Planet.NICFI", preset={"date": "2024-01"}).to_html()
        assert FAKE_KEY in html, (
            "the key is gone from the saved page, so its tiles cannot load"
        )


class TestACredentialWithNothingToAuthenticate:
    """L6: the web tier hoisted api_key into its signature too, and dropped it just as silently."""

    def test_an_api_key_on_a_token_free_provider_is_refused(self):
        """OpenStreetMap needs no credential, so passing one is a misunderstanding worth reporting."""
        from digitalearth.web import WebMap

        web_map = WebMap()
        with pytest.raises(ValueError, match="takes no api_key"):
            web_map.basemap("OSM", api_key="x")

    def test_a_keyed_preset_still_takes_one(self):
        """The guard sits after the keyed branch returns, and must stay there."""
        from digitalearth.web import WebMap

        WebMap().basemap("Planet.NICFI", preset={"date": "2024-01"}, api_key=FAKE_KEY)


class TestTheServiceZoomCeilingReachesMapLibre:
    """L3: `max_zoom` was inert everywhere; the web tier is the one that can act on it."""

    def test_a_keyed_preset_bounds_the_raster_source(self):
        """Past the service's deepest level MapLibre should stretch tiles, not request 404s.

        Test scenario:
            Without ``maxzoom`` on the source, zooming past NICFI's ceiling asks Planet for levels it
            does not publish — a wall of failed requests, each carrying the credential.
        """
        from digitalearth.web import WebMap

        m = WebMap().basemap("Planet.NICFI", preset={"date": "2024-01"})
        source = _first_raster_source(m)
        assert source["maxzoom"] == 20, source

    def test_an_ordinary_provider_is_left_unbounded(self):
        """A token-free provider declares no ceiling, and inventing one would clamp a working basemap."""
        from digitalearth.web import WebMap

        source = _first_raster_source(WebMap().basemap("CartoDark"))
        assert "maxzoom" not in source, source


class TestACartoBasemap:
    """CARTO serves its raster basemaps with a key only, and a watermark without one (#914)."""

    @pytest.fixture(autouse=True)
    def _no_key(self, monkeypatch):
        """Start without a key, whatever the machine has."""
        monkeypatch.delenv("CARTO_API_KEY", raising=False)

    @pytest.mark.parametrize("from_environment", [False, True])
    def test_a_key_reaches_the_address(
        self, monkeypatch, from_environment, warning_log
    ):
        """Given with the call, or held by the environment."""
        from digitalearth.web import WebMap

        if from_environment:
            monkeypatch.setenv("CARTO_API_KEY", "abc")
        given = {} if from_environment else {"api_key": "abc"}
        source = _first_raster_source(WebMap().basemap("CartoLight", **given))
        assert source["tiles"] == [
            "https://basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png?key=abc"
        ]
        assert warning_log == []

    @pytest.mark.parametrize("name", ["CartoLight", "CartoDB.Positron"])
    def test_without_one_the_map_is_drawn_and_the_reason_given(self, name, warning_log):
        """The service calls its watermark a success, so nothing else would tell."""
        from digitalearth.web import WebMap

        source = _first_raster_source(WebMap().basemap(name))
        assert source["tiles"] == [
            "https://basemaps.cartocdn.com/light_all/{z}/{x}/{y}.png"
        ]
        assert [("CARTO_API_KEY" in line) for line in warning_log] == [True]

    def test_it_takes_no_preset(self):
        """A key does not make it one."""
        from digitalearth.web import WebMap

        web_map = WebMap()
        with pytest.raises(ValueError, match="no preset keywords"):
            web_map.basemap("CartoLight", api_key="abc", preset={"date": "2024-01"})


class TestWhatIsAskedOfABasemap:
    """One table of provider, key, preset and environment: the address asked for, or the refusal."""

    MONTH = {"date": "2024-01"}
    NICFI = (
        "https://tiles.planet.com/basemaps/v1/planet-tiles/planet_medres_normalized_analytic_2024-01_mosaic"
        "/gmap/{z}/{x}/{y}.png?api_key="
    )
    CARTO = "https://basemaps.cartocdn.com/dark_all/{z}/{x}/{y}.png"
    OSM = "https://tile.openstreetmap.org/{z}/{x}/{y}.png"
    NO_PRESET = "takes no preset keywords; ['date'] apply only to a keyed preset such as 'Planet.NICFI'"
    NO_KEY = (
        "takes no api_key; it is a token-free source. Credentials apply only to a keyed preset such as "
        "'Planet.NICFI' and to CARTO's basemaps"
    )

    @staticmethod
    def _set_keys(monkeypatch, held):
        """Give the environment both keys, or neither.

        Args:
            monkeypatch: pytest's environment patcher.
            held: Whether the environment holds the keys.
        """
        for name, value in (
            ("PLANET_API_KEY", "env-planet"),
            ("CARTO_API_KEY", "env-carto"),
        ):
            if held:
                monkeypatch.setenv(name, value)
            else:
                monkeypatch.delenv(name, raising=False)

    @pytest.mark.parametrize(
        "provider, api_key, preset, held, address",
        [
            ("Planet.NICFI", "given", MONTH, False, NICFI + "given"),
            ("Planet.NICFI", "given", MONTH, True, NICFI + "given"),
            ("Planet.NICFI", None, MONTH, True, NICFI + "env-planet"),
            ("Planet.NICFI", "", MONTH, True, NICFI + "env-planet"),
            ("CartoDark", None, None, False, CARTO),
            ("CartoDark", "", None, False, CARTO),
            ("CartoDark", "given", None, False, CARTO + "?key=given"),
            ("CartoDark", "given", None, True, CARTO + "?key=given"),
            ("CartoDark", None, {}, True, CARTO + "?key=env-carto"),
            ("OSM", None, None, True, OSM),
            ("OSM", None, {}, False, OSM),
        ],
    )
    def test_the_address(self, monkeypatch, provider, api_key, preset, held, address):
        """A key given wins over the environment's, and an open basemap carries neither.

        Args:
            monkeypatch: pytest's environment patcher.
            provider: The basemap asked for.
            api_key: The key given with the call.
            preset: The preset keywords given with the call.
            held: Whether the environment holds both keys.
            address: The tile address the source must ask for.
        """
        from digitalearth.web import WebMap

        self._set_keys(monkeypatch, held)
        web_map = WebMap().basemap(provider, api_key=api_key, preset=preset)
        assert _first_raster_source(web_map)["tiles"] == [address]

    @pytest.mark.parametrize(
        "provider, api_key, preset, error, message",
        [
            ("OSM", None, MONTH, ValueError, f"basemap('OSM') {NO_PRESET}"),
            ("OSM", "given", MONTH, ValueError, f"basemap('OSM') {NO_PRESET}"),
            (
                "CartoDark",
                "given",
                MONTH,
                ValueError,
                f"basemap('CartoDark') {NO_PRESET}",
            ),
            ("OSM", "given", None, ValueError, f"basemap('OSM') {NO_KEY}"),
            ("OSM", "", None, ValueError, f"basemap('OSM') {NO_KEY}"),
            ("Nope", "given", None, ValueError, f"basemap('Nope') {NO_KEY}"),
            (
                "Nope",
                None,
                None,
                ValueError,
                "unknown basemap provider 'Nope'; choose one of ['CartoDark', 'CartoLight', 'CartoVoyager', "
                "'Esri.WorldGrayCanvas', 'OSM'], a keyed preset (Planet.NICFI), or pass a tile URL to tiles()",
            ),
            (
                "Planet.NICFI",
                None,
                MONTH,
                ValueError,
                "Planet.NICFI.analytic.2024-01 needs a credential: set the PLANET_API_KEY environment variable, "
                "or pass api_key=... . The key is never read from anywhere else and never hard-coded.",
            ),
            (
                "Planet.NICFI",
                "given",
                None,
                TypeError,
                "Planet.NICFI: missing a required argument: 'date'. Its keywords are ['date', 'flavour', 'mosaic'].",
            ),
        ],
    )
    def test_the_refusal(self, monkeypatch, provider, api_key, preset, error, message):
        """A stray preset is refused before a stray key, and both before an unknown name.

        Args:
            monkeypatch: pytest's environment patcher.
            provider: The basemap asked for.
            api_key: The key given with the call.
            preset: The preset keywords given with the call.
            error: The type raised.
            message: Its whole text.
        """
        from digitalearth.web import WebMap

        self._set_keys(monkeypatch, False)
        web_map = WebMap()
        with pytest.raises(error) as refused:
            web_map.basemap(provider, api_key=api_key, preset=preset)
        assert str(refused.value) == message
        assert web_map.layer_ids == []
