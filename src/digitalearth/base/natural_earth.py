"""The Natural-Earth reference layers a map can carry, and the resolutions they are published at.

A reference layer is geography that is not the caller's data: coastlines, borders, land. Every tier draws some of them
from the same datasets, so the names are here once: the layer kind a figure records, the dataset the kind is read from,
and whether its features are lines, polygons or points. Nothing here reads a dataset or says how a layer is drawn.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

__all__ = ["REFERENCE_LAYERS", "RESOLUTIONS", "ReferenceLayer", "check_resolution"]

#: The scales Natural Earth is published at, coarsest first: 1:110, 1:50 and 1:10 million. Not every dataset has all
#: three: there are no urban areas at `"110m"`.
RESOLUTIONS: tuple[str, ...] = ("110m", "50m", "10m")


def check_resolution(resolution: Any, caller: str) -> None:
    """Refuse a resolution Natural Earth is not published at.

    Args:
        resolution: The caller's `resolution=`.
        caller: The call, as the message opens with it: `"WebMap.coastlines()"`.

    Raises:
        ValueError: when `resolution` is not one of :data:`RESOLUTIONS`, naming the three.
        TypeError: when `resolution` cannot be looked up at all, such as a list.

    Examples:
        - A published resolution passes, and the check returns nothing:
            ```python
            >>> from digitalearth.base.natural_earth import check_resolution
            >>> check_resolution("50m", "WebMap.coastlines()")

            ```
        - Any other is refused by name:
            ```python
            >>> from digitalearth.base.natural_earth import check_resolution
            >>> try:
            ...     check_resolution("5m", "WebMap.coastlines()")
            ... except ValueError as error:
            ...     print(str(error).split(" — ")[0])
            WebMap.coastlines() resolution='5m' must be one of ['10m', '110m', '50m']

            ```
    """
    if resolution not in frozenset(RESOLUTIONS):
        raise ValueError(
            f"{caller} resolution={resolution!r} must be one of {sorted(RESOLUTIONS)} — the resolutions "
            "Natural Earth publishes"
        )


@dataclass(frozen=True)
class ReferenceLayer:
    """One Natural-Earth reference layer, by the names it goes under.

    Attributes:
        kind: The registered layer kind a figure records it as.
        dataset: The name the dataset is read under.
        geometry: What its features are: `"line"`, `"polygon"` or `"point"`.

    Examples:
        - The kind and the dataset are mostly one word, and not always:
            ```python
            >>> from digitalearth.base.natural_earth import REFERENCE_LAYERS
            >>> [row.kind for row in REFERENCE_LAYERS.values() if row.kind != row.dataset]
            ['coastlines', 'cities']

            ```
    """

    kind: str
    dataset: str
    geometry: str


#: The reference layers by kind. A tier reads the ones it has a builder for; being here is not a claim that every tier
#: draws it.
REFERENCE_LAYERS: Mapping[str, ReferenceLayer] = MappingProxyType(
    {
        row.kind: row
        for row in (
            ReferenceLayer("coastlines", "coastline", "line"),
            ReferenceLayer("borders", "borders", "line"),
            ReferenceLayer("land", "land", "polygon"),
            ReferenceLayer("ocean", "ocean", "polygon"),
            ReferenceLayer("lakes", "lakes", "polygon"),
            ReferenceLayer("rivers", "rivers", "line"),
            ReferenceLayer("states", "states", "line"),
            ReferenceLayer("urban_areas", "urban_areas", "polygon"),
            ReferenceLayer("cities", "populated_places", "point"),
        )
    }
)
