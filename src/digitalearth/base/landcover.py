"""The classes of widely used land-cover maps: what each code means, and the colour it is always drawn in.

A raster drawn with `scheme="categorical"` gets one colour per code from a palette, and its key lists numbers. A map's
name in place of `"categorical"`, such as `scheme="worldcover"`, draws the same codes in the colours the provider
publishes. :func:`~digitalearth.base.raster_classes.classify_band` reads the name, so every tier that classifies a band
takes it. The tables are data, in `base/autostyle/library/landcover.yml`.
"""

from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

from digitalearth.base.symbology import MISSING_COLOR

__all__ = ["LandCover", "land_cover", "land_cover_names"]

_TABLES = Path(__file__).parent / "autostyle" / "library" / "landcover.yml"


@dataclass(frozen=True)
class LandCover:
    """One land-cover map's classes.

    Attributes:
        name: The name `scheme=` takes.
        title: What the map is called.
        dataset: Where its table was read: an Earth Engine catalogue id.
        classes: By code, the class's name and its `#rrggbb` colour.

    Examples:
        - What a code means, and its colour. A code the map does not have is grey, and named by its number:
            ```python
            >>> from digitalearth.base.landcover import land_cover
            >>> worldcover = land_cover("worldcover")
            >>> worldcover.labels_of([10, 80, 7])
            ('Tree cover', 'Permanent water bodies', '7')
            >>> worldcover.colors_of([10, 80, 7])
            ('#006400', '#0064c8', '#cccccc')

            ```
    """

    name: str
    title: str
    dataset: str
    classes: MappingProxyType[int, tuple[str, str]]

    def labels_of(self, codes: Sequence[int]) -> tuple[str, ...]:
        """Return what some codes mean.

        Args:
            codes: The codes.

        Returns:
            A name per code; the number itself for a code this map does not have.
        """
        return tuple(
            self.classes[code][0] if code in self.classes else str(code)
            for code in codes
        )

    def colors_of(self, codes: Sequence[int]) -> tuple[str, ...]:
        """Return the colours of some codes.

        Args:
            codes: The codes.

        Returns:
            A colour per code; the shared colour of missing data for a code this map does not have.
        """
        return tuple(
            self.classes[code][1] if code in self.classes else MISSING_COLOR
            for code in codes
        )


@cache
def _tables() -> dict[str, LandCover]:
    """Read every table, once.

    Returns:
        The maps by name.
    """
    held = yaml.safe_load(_TABLES.read_text(encoding="utf-8"))
    return {
        name: LandCover(
            name=name,
            title=table["title"],
            dataset=table["dataset"],
            classes=MappingProxyType(
                {
                    code: (label, color)
                    for code, (label, color) in table["classes"].items()
                }
            ),
        )
        for name, table in held.items()
    }


def land_cover_names() -> list[str]:
    """Return the names of the land-cover maps whose classes are known.

    Returns:
        The names `scheme=` takes, in any case, sorted.

    Examples:
        - The maps:
            ```python
            >>> from digitalearth.base.landcover import land_cover_names
            >>> land_cover_names()
            ['corine', 'dynamic_world', 'igbp', 'nlcd', 'worldcover']

            ```
    """
    return sorted(_tables())


def land_cover(scheme: Any) -> LandCover | None:
    """Return the land-cover map a `scheme` names.

    Args:
        scheme: The caller's `scheme=`.

    Returns:
        The map, whatever the name's case. `None` when the scheme is anything else.

    Examples:
        - A classification is not a land-cover map:
            ```python
            >>> from digitalearth.base.landcover import land_cover
            >>> land_cover("NLCD").title, land_cover("quantiles")
            ('USGS National Land Cover Database', None)

            ```
    """
    return _tables().get(scheme.lower()) if isinstance(scheme, str) else None
