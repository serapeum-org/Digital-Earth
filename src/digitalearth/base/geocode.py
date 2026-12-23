"""Place geocoding — turn a place name into a lon/lat bounding box (PAR-H1).

A thin wrapper over ``geopy`` (optional ``[geocode]`` extra) that resolves a name such as ``"Paris, France"``
to a ``(west, south, east, north)`` box in EPSG:4326, which the static tier's
:meth:`~digitalearth.static.builders.decoration.DecorationMixin.locate` then frames and tiles. It is
**engine-neutral** — no matplotlib, no renderer — so it lives in ``base``; it only turns a string into four
numbers, so it does not reimplement any GIS operation pyramids owns.

``geopy`` is imported lazily through :func:`_require_geopy`, so importing this module (and the rest of the
static tier) works without the extra; the import error names the extra to install. The default service is
Nominatim (OpenStreetMap), whose usage policy asks for a real user-agent and rate-limits heavy use.
"""

from typing import Any

__all__ = ["DEFAULT_USER_AGENT", "geocode_bbox"]

#: The user-agent sent to the geocoding service when the caller names none. Nominatim's policy requires a
#: non-generic identifier; a caller doing more than occasional lookups should pass their own.
DEFAULT_USER_AGENT = "digitalearth-geocoder"


def _require_geopy() -> Any:
    """Return ``geopy``'s ``Nominatim`` geocoder, or raise an error naming the extra to install.

    Returns:
        The ``geopy.geocoders.Nominatim`` class.

    Raises:
        ImportError: when ``geopy`` is not installed, naming the ``[geocode]`` extra (the ``_require_*``
            pattern the 3-D tier's optional-dependency guards use).
    """
    try:
        from geopy.geocoders import Nominatim
    except ImportError as error:
        raise ImportError(
            "place geocoding needs geopy, which is not installed; install the geocode extra: "
            "pip install 'digitalearth[geocode]'"
        ) from error
    # Reached only when the [geocode] extra is installed; the coverage-contributing CI envs do not install
    # it (so the import above always raises there), which is why this one line is excluded.
    return Nominatim  # pragma: no cover


def geocode_bbox(
    place: str, *, user_agent: str = DEFAULT_USER_AGENT
) -> tuple[float, float, float, float]:
    """Resolve a place name to its ``(west, south, east, north)`` bounding box in EPSG:4326.

    Args:
        place: A place name or address, e.g. ``"Paris, France"`` or ``"Lake Victoria"``.
        user_agent: The identifier sent to the geocoding service; the default is
            :data:`DEFAULT_USER_AGENT`. Nominatim's policy asks for a real one for anything but light use.

    Returns:
        ``(west, south, east, north)`` in degrees (lon/lat).

    Raises:
        ImportError: when ``geopy`` is not installed (see :func:`_require_geopy`).
        ValueError: when the service finds no place for ``place``.

    Examples:
        - The lookup needs the network and the ``[geocode]`` extra, so the call is only sketched:
            ```python
            >>> from digitalearth.base.geocode import geocode_bbox
            >>> west, south, east, north = geocode_bbox("Paris, France")   # doctest: +SKIP

            ```
    """
    nominatim = _require_geopy()
    location = nominatim(user_agent=user_agent).geocode(place)
    if location is None:
        raise ValueError(f"no place found for {place!r}")
    # Nominatim's raw bounding box is [south, north, west, east] as strings.
    south, north, west, east = (float(value) for value in location.raw["boundingbox"])
    return (west, south, east, north)
