"""Package-level options a caller sets to steer digitalearth without reaching into a backend (#573)."""

import pytest

import digitalearth


@pytest.fixture(autouse=True)
def _restore_options():
    """Reset the option store after each test so one test's writes do not leak into another."""
    from digitalearth.base.options import _reset_options

    yield
    _reset_options()


def test_three_d_off_screen_defaults_to_auto():
    """The out-of-the-box value of the 3-D off-screen option is ``"auto"`` (#573)."""
    assert digitalearth.get_option("three_d.off_screen") == "auto"


@pytest.mark.parametrize("value", [True, False, "auto"])
def test_set_then_get_round_trips_each_valid_value(value):
    """Every accepted value round-trips through ``set_option``/``get_option`` (#573)."""
    digitalearth.set_option("three_d.off_screen", value)
    assert digitalearth.get_option("three_d.off_screen") == value


def test_set_option_rejects_an_unknown_name():
    """Setting an option digitalearth does not define is refused, echoing the rejected name (#573)."""
    with pytest.raises(ValueError, match="no_such_option"):
        digitalearth.set_option("three_d.no_such_option", True)


def test_get_option_rejects_an_unknown_name():
    """Reading an undefined option is refused rather than returning a silent ``None`` (#573)."""
    with pytest.raises(ValueError, match="no_such_option"):
        digitalearth.get_option("three_d.no_such_option")


def test_set_option_rejects_an_invalid_value():
    """A value outside ``True``/``False``/``"auto"`` for the off-screen option is refused (#573)."""
    with pytest.raises(ValueError, match="off_screen"):
        digitalearth.set_option("three_d.off_screen", "sometimes")


def test_interactive_inline_defaults_to_auto():
    """The interactive tier's inline option ships as ``"auto"``, mirroring ``web.inline`` (#634)."""
    assert digitalearth.get_option("interactive.inline") == "auto"


@pytest.mark.parametrize("value", ["widget", "static", "auto"])
def test_interactive_inline_round_trips_each_valid_value(value):
    """``interactive.inline`` accepts the same vocabulary as ``web.inline`` (#634)."""
    digitalearth.set_option("interactive.inline", value)
    assert digitalearth.get_option("interactive.inline") == value


def test_interactive_inline_rejects_an_invalid_value():
    """A value outside ``widget``/``static``/``auto`` for the interactive inline option is refused (#634)."""
    with pytest.raises(ValueError, match="interactive.inline"):
        digitalearth.set_option("interactive.inline", "nonsense")


class TestEnvironmentDefaults:
    """An environment variable seeds an option's default without importing digitalearth (#583)."""

    def test_env_var_seeds_a_string_option(self, monkeypatch):
        """DIGITALEARTH_WEB_INLINE seeds web.inline at (re)seed time, so a seam-only caller can choose it."""
        from digitalearth.base.options import _reset_options

        monkeypatch.setenv("DIGITALEARTH_WEB_INLINE", "static")
        _reset_options()
        assert digitalearth.get_option("web.inline") == "static"

    def test_env_var_coerces_a_boolean_option_true(self, monkeypatch):
        """A bool-valued option coerces its env string: DIGITALEARTH_THREE_D_OFF_SCREEN=true -> True."""
        from digitalearth.base.options import _reset_options

        monkeypatch.setenv("DIGITALEARTH_THREE_D_OFF_SCREEN", "true")
        _reset_options()
        assert digitalearth.get_option("three_d.off_screen") is True

    def test_env_var_coerces_a_boolean_option_false(self, monkeypatch):
        """The false spellings coerce to the bool False, not the truthy string ``"false"``."""
        from digitalearth.base.options import _reset_options

        monkeypatch.setenv("DIGITALEARTH_THREE_D_OFF_SCREEN", "false")
        _reset_options()
        assert digitalearth.get_option("three_d.off_screen") is False

    def test_set_option_overrides_the_env_var(self, monkeypatch):
        """set_option is the highest-priority lever: it wins over an env-seeded default (#583 scope)."""
        from digitalearth.base.options import _reset_options

        monkeypatch.setenv("DIGITALEARTH_WEB_INLINE", "static")
        _reset_options()
        digitalearth.set_option("web.inline", "widget")
        assert digitalearth.get_option("web.inline") == "widget"

    def test_invalid_env_value_is_ignored_with_a_warning(self, monkeypatch):
        """An env value the option rejects is not applied; the default stands and a warning says so."""
        from digitalearth.base.options import _reset_options

        monkeypatch.setenv("DIGITALEARTH_WEB_INLINE", "nonsense")
        with pytest.warns(UserWarning, match="DIGITALEARTH_WEB_INLINE"):
            _reset_options()
        assert digitalearth.get_option("web.inline") == "auto"

    def test_env_var_auto_for_a_bool_option_seeds_the_string(self, monkeypatch):
        """A non-bool-ish env value a bool option accepts (off_screen='auto') seeds the string unchanged."""
        from digitalearth.base.options import _reset_options

        monkeypatch.setenv("DIGITALEARTH_THREE_D_OFF_SCREEN", "auto")
        _reset_options()
        assert digitalearth.get_option("three_d.off_screen") == "auto"

    def test_no_env_var_keeps_the_registry_default(self, monkeypatch):
        """With the env var unset, the option falls back to its registered default."""
        from digitalearth.base.options import _reset_options

        monkeypatch.delenv("DIGITALEARTH_WEB_INLINE", raising=False)
        _reset_options()
        assert digitalearth.get_option("web.inline") == "auto"

    def test_env_var_seeds_the_interactive_inline_option(self, monkeypatch):
        """DIGITALEARTH_INTERACTIVE_INLINE seeds interactive.inline, as the web option's var does (#634)."""
        from digitalearth.base.options import _reset_options

        monkeypatch.setenv("DIGITALEARTH_INTERACTIVE_INLINE", "static")
        _reset_options()
        assert digitalearth.get_option("interactive.inline") == "static"
