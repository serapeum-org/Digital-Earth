"""Package-level options a caller sets to steer digitalearth without touching a backend's own config (#573).

digitalearth's contract is that a caller uses *digitalearth's* API, not the config of the backend that happens
to render — the same way they never touch Bokeh, MapLibre or PyVista globals directly. This module is the one
place that holds such a decision as a digitalearth setting: a small, validated key→value store, read by the
tier that owns each option's meaning.

The surface is deliberately tiny — :func:`set_option` and :func:`get_option`, keyed by a dotted name
(``"three_d.off_screen"``) so the namespace extends to future options without new top-level functions. The
store is engine-neutral: it imports no renderer and only holds plain values; the backend that reads an option
decides what it means. The first option is ``three_d.off_screen`` (``True`` / ``False`` / ``"auto"``, default
``"auto"``), which the 3-D tier reads to decide whether PyVista renders off-screen, so a notebook embed works
without the caller ever setting ``pyvista.OFF_SCREEN``.

Each option also reads an **environment variable** as its default, so a caller that must not import
digitalearth — a docs/notebook build that reaches the backend only through a host package's ``plot(...)`` seam —
can still choose the render mode (#583). The variable is ``DIGITALEARTH_`` + the dotted name upper-cased with
dots as underscores: ``DIGITALEARTH_WEB_INLINE`` seeds ``web.inline``, ``DIGITALEARTH_THREE_D_OFF_SCREEN`` seeds
``three_d.off_screen`` (its string is coerced: ``true``/``1``/``yes``/``on`` → ``True`` and
``false``/``0``/``no``/``off`` → ``False``). Precedence is ``set_option`` > environment > registered default —
the env var is only the seed, which an explicit :func:`set_option` still overrides. It mirrors PyVista's
``PYVISTA_OFF_SCREEN``: set it once in the environment, no cell change. An env value an option rejects is ignored
with a warning, leaving the default in place.

Examples:
    - Set a value and read it back (``"auto"`` is the registered default, and the env var seeds it otherwise):
        ```python
        >>> import digitalearth
        >>> digitalearth.set_option("three_d.off_screen", "auto")
        >>> digitalearth.get_option("three_d.off_screen")
        'auto'
        >>> digitalearth.set_option("three_d.off_screen", True)
        >>> digitalearth.get_option("three_d.off_screen")
        True
        >>> digitalearth.set_option("three_d.off_screen", "auto")

        ```
"""

import os
import warnings
from collections.abc import Callable
from typing import Any

__all__ = ["get_option", "set_option"]

#: Environment-string spellings coerced to booleans, so a bool option's env var reads naturally
#: (``DIGITALEARTH_THREE_D_OFF_SCREEN=true`` is ``True``, not the truthy string ``"true"``).
_ENV_TRUE = frozenset({"1", "true", "yes", "on"})
_ENV_FALSE = frozenset({"0", "false", "no", "off"})


def _valid_off_screen(value: Any) -> bool:
    """Whether ``value`` is an accepted ``three_d.off_screen`` setting (a bool, or ``"auto"``)."""
    return isinstance(value, bool) or value == "auto"


def _valid_web_inline(value: Any) -> bool:
    """Whether ``value`` is an accepted ``web.inline`` setting (``"widget"``, ``"static"`` or ``"auto"``)."""
    return value in ("widget", "static", "auto")


def _valid_interactive_inline(value: Any) -> bool:
    """Whether ``value`` is an accepted ``interactive.inline`` setting (``"widget"``, ``"static"`` or ``"auto"``).

    The interactive tier honours the same ``inline=`` vocabulary as the web tier (#634); only ``"static"``
    changes behaviour (a self-contained HTML render), while ``"widget"``/``"auto"`` keep the live-widget path.
    """
    return value in ("widget", "static", "auto")


#: Each option's validator, default, and a remedy phrase naming its accepted values (for the invalid-value
#: error). The dotted name is the public key; a new option is one row here plus the tier code that reads it —
#: no new top-level function.
_REGISTRY: dict[str, tuple[Callable[[Any], bool], Any, str]] = {
    "three_d.off_screen": (_valid_off_screen, "auto", "True, False or 'auto'"),
    "web.inline": (_valid_web_inline, "auto", "'widget', 'static' or 'auto'"),
    "interactive.inline": (
        _valid_interactive_inline,
        "auto",
        "'widget', 'static' or 'auto'",
    ),
}


def _env_name(name: str) -> str:
    """The environment variable that seeds option ``name`` (``web.inline`` -> ``DIGITALEARTH_WEB_INLINE``)."""
    return "DIGITALEARTH_" + name.upper().replace(".", "_")


def _coerce_env(raw: str) -> Any:
    """Coerce an environment string to a bool when it names one, else the stripped string itself."""
    low = raw.strip().lower()
    if low in _ENV_TRUE:
        return True
    if low in _ENV_FALSE:
        return False
    return raw.strip()


def _seed(name: str, validator: Callable[[Any], bool], default: Any) -> Any:
    """Return option ``name``'s seed: its environment value when set and valid, else the registered default.

    An env var that is set but holds a value the option rejects is ignored (the default stands) with a warning,
    so a typo surfaces instead of silently doing nothing. Bool coercion is applied only to options that accept
    a bool (``validator(True)``), so a future string option whose vocabulary includes a bool-ish word
    (``on``/``yes``/``true`` …) stays reachable as that string rather than being coerced away (review N2).
    """
    raw = os.environ.get(_env_name(name))
    if raw is None:
        return default
    value = _coerce_env(raw) if validator(True) else raw.strip()
    if validator(value):
        return value
    # No explicit stacklevel: seeding happens at import / _reset_options, where no caller frame is meaningful.
    warnings.warn(
        f"{_env_name(name)}={raw!r} is not a valid value for option {name!r}; ignoring it and using "
        f"the default {default!r}."
    )
    return default


def _seeded_values() -> dict[str, Any]:
    """Every option's seed value — environment-then-default — the live store starts from and resets to."""
    return {
        name: _seed(name, validator, default)
        for name, (validator, default, _remedy) in _REGISTRY.items()
    }


#: The live values, seeded from each option's environment variable (else its registry default). :func:`set_option`
#: writes here; :func:`get_option` reads here. Kept module-level (not a class) so the whole package shares one
#: store.
_VALUES: dict[str, Any] = _seeded_values()


def _known() -> str:
    """A comma-separated list of the defined option names, for an error message."""
    return ", ".join(sorted(_REGISTRY))


def set_option(name: str, value: Any) -> None:
    """Set a digitalearth package option.

    Args:
        name: The dotted option name, e.g. ``"three_d.off_screen"``.
        value: The new value. Each option validates its own: ``three_d.off_screen`` takes ``True``, ``False``
            or ``"auto"``.

    Raises:
        ValueError: when ``name`` is not a defined option (the message lists the known names), or when
            ``value`` is not valid for that option.

    Examples:
        - Set the 3-D tier to always render off-screen (so a notebook embed never opens a window):
            ```python
            >>> import digitalearth
            >>> digitalearth.set_option("three_d.off_screen", True)
            >>> digitalearth.get_option("three_d.off_screen")
            True
            >>> digitalearth.set_option("three_d.off_screen", "auto")

            ```
        - An unknown option is refused, naming what is available:
            ```python
            >>> import digitalearth
            >>> digitalearth.set_option("three_d.nope", True)  # doctest: +ELLIPSIS
            Traceback (most recent call last):
                ...
            ValueError: 'three_d.nope' is not a digitalearth option; known options: ...

            ```
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"{name!r} is not a digitalearth option; known options: {_known()}"
        )
    validator, _, remedy = _REGISTRY[name]
    if not validator(value):
        raise ValueError(
            f"{value!r} is not a valid value for option {name!r}; {name!r} takes {remedy}"
        )
    _VALUES[name] = value


def get_option(name: str) -> Any:
    """Return the current value of a digitalearth package option.

    Args:
        name: The dotted option name, e.g. ``"three_d.off_screen"``.

    Returns:
        The option's current value (its default until :func:`set_option` changes it).

    Raises:
        ValueError: when ``name`` is not a defined option — a typo returns no silent ``None``; the message
            lists the known names.

    Examples:
        - A value set through :func:`set_option` reads back unchanged (``"auto"`` is the default):
            ```python
            >>> import digitalearth
            >>> digitalearth.set_option("three_d.off_screen", "auto")
            >>> digitalearth.get_option("three_d.off_screen")
            'auto'

            ```
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"{name!r} is not a digitalearth option; known options: {_known()}"
        )
    return _VALUES[name]


def _reset_options() -> None:
    """Reset every option to its registered default (internal: used for test isolation).

    The store is process-wide configuration, set once and read where it matters (matplotlib's ``rcParams`` and
    pandas' options work the same way), so it is not thread-safe and a program configures it from one thread.
    This restores the seeds in one call so a test cannot leak a setting into the next. It re-reads the
    environment, exactly as import did, so the store after a reset matches a fresh interpreter. It is
    intentionally private: the public surface is :func:`set_option` / :func:`get_option` only.
    """
    _VALUES.clear()
    _VALUES.update(_seeded_values())
