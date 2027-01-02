"""Engine-neutral input guards the tiers share.

- **Which kind of data a builder was given.** A vector builder (`points` / `polygons` / `choropleth` / …) wants a
  vector layer. A pyramids raster handed to it instead is refused by name (:func:`require_vector`,
  :func:`reject_raster`) rather than failing wherever the builder first touches it. The check reads only `geometry`
  and `columns`, and knows a raster by duck type, never by importing `Dataset`. Each tier passes its own raster entry
  points, so the message routes the caller to `field()` / `timecube()` on the interactive tier and `field()` /
  `timeslider()` on the web tier.
- **Whether a number will do.** :func:`as_finite` reads one a figure can record, and :func:`above_zero` tests a sign.
- **Which name was meant.** :func:`did_you_mean` words the refusal of a name outside a vocabulary.

It imports no renderer, which keeps `base/` engine-neutral.
"""

import math
from collections.abc import Sequence
from difflib import get_close_matches
from typing import Any

#: The most column names a geometry-less-table error lists before truncating, so a wide frame does not print
#: a hundred names. The one place both tiers agree on the cap.
MAX_COLUMNS_IN_ERROR = 12


def reject_raster(data: Any, method: str, *, single: str, stack: str) -> None:
    """Raise ``TypeError`` when ``data`` is a pyramids raster, leaving anything else alone.

    For a builder that legitimately takes something other than a vector layer — a raw ``xyz`` point cloud, a
    UGRID mesh exposing ``node_x``/``node_y`` rather than ``geometry`` — where :func:`require_vector` would be
    too strict. A raster is recognised by reporting ``columns`` as an ``int`` (the grid width in cells); a
    table reports an ``Index`` of names and a bare sequence has no ``columns`` at all.

    Args:
        data: The caller's input.
        method: The calling builder name (quoted in the error, without parentheses).
        single: The tier's single-raster entry point, named in the message (e.g. ``"field"``).
        stack: The tier's raster-time-stack entry point, named in the message (e.g. ``"timecube"``).

    Raises:
        TypeError: when ``data`` is a pyramids raster.
    """
    if isinstance(getattr(data, "columns", None), int):
        raise TypeError(
            f"{method}() does not take a raster; got {type(data).__name__}. For a single raster use "
            f"{single}(); for a raster time stack pass a DatasetCollection to {stack}()."
        )


def require_vector(features: Any, method: str, *, single: str, stack: str) -> None:
    """Raise ``TypeError`` unless ``features`` is a vector layer.

    The shared input guard a tier calls so every vector builder rejects a raster the same way. Without it a
    pyramids raster reaches whichever expression the builder happens to run first and fails obscurely there —
    a ``Dataset`` reports ``columns`` as an ``int`` (the grid width in cells), so an attribute-membership test
    raises ``TypeError: argument of type 'int' is not iterable``, while other builders raise ``has no len()``,
    an ``AttributeError``, or nothing at all.

    Args:
        features: The caller's input, expected to be a pyramids ``FeatureCollection`` / GeoDataFrame.
        method: The calling builder name (quoted in the error, without parentheses).
        single: The tier's single-raster entry point, named in the message (e.g. ``"field"``).
        stack: The tier's raster-time-stack entry point, named in the message (e.g. ``"timecube"``).

    Raises:
        TypeError: when ``features`` exposes no ``geometry``. A table that has columns but no *active*
            geometry (``set_geometry`` never called) gets its own message naming ``set_geometry``, rather
            than being misreported as a raster.

    Examples:
        - A vector-like input passes the guard silently (the check returns nothing):
            ```python
            >>> from digitalearth.base.guards import require_vector
            >>> layer = type("Layer", (), {"geometry": ()})()
            >>> print(require_vector(layer, "points", single="field", stack="timecube"))
            None

            ```
        - A raster is turned away, and the message names the builder and the tier's raster entry points:
            ```python
            >>> from digitalearth.base.guards import require_vector
            >>> try:
            ...     require_vector(42, "points", single="field", stack="timecube")
            ... except TypeError as err:
            ...     print(str(err).split("(")[0], "|", "field" in str(err), "timecube" in str(err))
            points | True True

            ```
    """
    if hasattr(features, "geometry"):
        return
    # A raster reports `columns` as an int (the grid width); a table reports an Index of names. Telling the
    # two apart keeps a GeoDataFrame whose geometry was never activated from being called a raster.
    reject_raster(features, method, single=single, stack=stack)
    columns = getattr(features, "columns", None)
    if columns is not None:
        names = [str(name) for name in columns]
        shown = names[:MAX_COLUMNS_IN_ERROR]
        if len(names) > MAX_COLUMNS_IN_ERROR:
            shown.append(f"... (+{len(names) - MAX_COLUMNS_IN_ERROR} more)")
        raise TypeError(
            f"{method}() needs a layer with an active geometry column; got a "
            f"{type(features).__name__} whose columns are {shown}. Call set_geometry(...) on it first."
        )
    raise TypeError(
        f"{method}() needs a vector layer (a pyramids FeatureCollection / GeoDataFrame); got "
        f"{type(features).__name__}. For a single raster use {single}(); for a raster time stack "
        f"use {stack}() with a DatasetCollection."
    )


def as_finite(value: Any, argument: str, caller: str) -> float:
    """Return a builder's numeric keyword as a plain float, refusing one a figure cannot be written with.

    JSON has no spelling for NaN or infinity, so `FigureSpec.to_dict` refuses a figure whose description holds one,
    and names a path inside the description. Refusing at the call names what the caller wrote.

    Args:
        value: The keyword's value, as given.
        argument: The keyword's name, as the caller spells it.
        caller: The builder's name, for the message.

    Returns:
        The value as a `float`.

    Raises:
        ValueError: when `value` is NaN or infinite, or cannot be read as a number.
        OverflowError: when `value` is an integer too large for a float, from the conversion itself.

    Examples:
        - Whatever `float` reads comes back as a plain float:
            ```python
            >>> from digitalearth.base.guards import as_finite
            >>> as_finite(3, "size", "WebMap.symbols()"), as_finite("2.5", "size", "WebMap.symbols()")
            (3.0, 2.5)

            ```
        - Anything else is refused by the name the caller used:
            ```python
            >>> from digitalearth.base.guards import as_finite
            >>> try:
            ...     as_finite("wide", "size", "WebMap.symbols()")
            ... except ValueError as error:
            ...     print(error)
            WebMap.symbols() needs size= as a finite number; got 'wide'

            ```
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(
            f"{caller} needs {argument}= as a finite number; got {value!r}"
        ) from None
    if not math.isfinite(number):
        raise ValueError(
            f"{caller} needs {argument}= as a finite number; got {value!r}. A figure holding it could not "
            "be written down: JSON has no spelling for NaN or infinity"
        )
    return number


def above_zero(value: float) -> bool:
    """Return whether a number is above zero, which NaN is not.

    Written as `value <= 0`, a refusal would let NaN through.

    Args:
        value: The number.

    Examples:
        - A frame rate, a distance or a brightness has to be:
            ```python
            >>> from digitalearth.base.guards import above_zero
            >>> above_zero(0.5), above_zero(0), above_zero(float("nan"))
            (True, False, False)

            ```
    """
    return bool(value > 0)


def did_you_mean(kind: str, name: str, known: Sequence[str]) -> str:
    """Return the refusal message for a name outside a declared vocabulary, suggesting the nearest one.

    Args:
        kind: What the name is (`"dashboard widget"`, `"dashboard control"`), quoted in the message.
        name: The name the caller passed.
        known: The names that are valid, which the message lists and suggests from.

    Returns:
        A message naming the unknown value, the nearest match where there is one, and the valid set.

    Examples:
        - A near miss is suggested:
            ```python
            >>> from digitalearth.base.guards import did_you_mean
            >>> did_you_mean("dashboard control", "layer", ("layers", "time"))
            "unknown dashboard control 'layer' (did you mean 'layers'?); choose from ['layers', 'time']"

            ```
        - Nothing close leaves only the list:
            ```python
            >>> from digitalearth.base.guards import did_you_mean
            >>> did_you_mean("dashboard control", "zzz", ("layers", "time"))
            "unknown dashboard control 'zzz'; choose from ['layers', 'time']"

            ```
    """
    match = get_close_matches(str(name), [str(k) for k in known], n=1)
    suggestion = f" (did you mean {match[0]!r}?)" if match else ""
    return f"unknown {kind} {name!r}{suggestion}; choose from {list(known)}"
