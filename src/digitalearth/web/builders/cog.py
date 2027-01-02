"""What `WebMap.cog()` checks before a page is asked to read a file on a server.

The page reads the pixels and Python never does, so a mistake that Python does not catch shows as an empty map.
"""

import math
from collections.abc import Iterable, Sequence
from numbers import Integral
from typing import Any

__all__ = [
    "READER_CRS",
    "chosen_bands",
    "names_its_colors",
    "opened_file",
    "packing",
    "value_range",
]

#: The CRS the page's reader takes. It places tiles and does not reproject.
READER_CRS = 3857

#: How many bits "opaque" fills in a band of transparency that is not made of bytes: GDAL writes 32767 for signed 16-bit
#: numbers, and 255 for everything wider.
_OPAQUE_BITS = {"int8": 7, "int16": 15}


def value_range(rescale: Any, call: str) -> tuple[float, float]:
    """Check the two values the colours span.

    Args:
        rescale: The caller's `rescale=`.
        call: The public method, for the message.

    Returns:
        The lower and the upper value.

    Raises:
        ValueError: when it is not two finite numbers in rising order. Text is refused too: its characters can be
            read as numbers, so `b"ab"` came back as `(97.0, 98.0)` and `"12"` as `(1.0, 2.0)`.

    Examples:
        - Two values that read as numbers come back as floats, the lower first, whatever holds them:
            ```python
            >>> from digitalearth.web.builders.cog import value_range
            >>> value_range((300, 4800), "WebMap.cog()")
            (300.0, 4800.0)
            >>> value_range(["0", "255"], "WebMap.cog()")
            (0.0, 255.0)

            ```
        - Text is not two numbers, though its two characters could be read as 1 and 2:
            ```python
            >>> from digitalearth.web.builders.cog import value_range
            >>> value_range("12", "WebMap.cog()")
            Traceback (most recent call last):
                ...
            ValueError: WebMap.cog() needs rescale as two finite numbers, the lower first; got '12'

            ```
        - A pair with the higher value first is refused, and the message names the method it was called for:
            ```python
            >>> from digitalearth.web.builders.cog import value_range
            >>> value_range((4800, 300), "WebMap.cog()")
            Traceback (most recent call last):
                ...
            ValueError: WebMap.cog() needs rescale as two finite numbers, the lower first; got (4800, 300)

            ```

    See Also:
        digitalearth.web.builders.raster.RasterMixin.cog: the builder whose `rescale=` this checks, before it
            asks the server for the file.
    """
    try:
        if isinstance(rescale, (str, bytes)):
            raise TypeError("text is not two numbers")
        low, high = (float(value) for value in rescale)
    except (TypeError, ValueError):
        low = high = float("nan")
    if not (math.isfinite(low) and math.isfinite(high)) or low >= high:
        raise ValueError(
            f"{call} needs rescale as two finite numbers, the lower first; got {rescale!r}"
        )
    return low, high


def opened_file(address: str, *, call: str) -> Any:
    """Open a file on a server to look at it, refusing one the page could not draw.

    Args:
        address: The file's address.
        call: The public method, for the messages.

    Returns:
        The pyramids dataset, of which only the header has been read.

    Raises:
        RuntimeError: when the file cannot be opened at that address.
        ValueError: when it is not an `http(s)` address, or the file is not in Web Mercator.
    """
    if not address.lower().startswith(("http://", "https://")):
        raise ValueError(
            f"{call} needs an http(s) address; got {address!r}. For a file of your own, use field() with "
            'tiles=TileRoute("cog", path)'
        )
    from pyramids.dataset import Dataset

    dataset = Dataset.read_file(address)
    if dataset.epsg != READER_CRS:
        raise ValueError(
            f"{call} draws a file in Web Mercator (EPSG:{READER_CRS}) only, because the page does not reproject; "
            f"{address} is in EPSG:{dataset.epsg}. Open it with pyramids and pass it to field(), whose "
            'TileRoute("cog", path) writes one the page can read'
        )
    return dataset


def names_its_colors(dataset: Any) -> bool:
    """Whether a file says which of its bands are red, green and blue, so the page can draw it as it describes itself.

    Args:
        dataset: The opened file.

    Returns:
        `False` when the first three bands are not marked with those colours, in that order.
    """
    colors = dataset.bands.band_color
    return [colors.get(place) for place in range(3)] == ["red", "green", "blue"]


def packing(dataset: Any, bands: Sequence[int]) -> dict[str, Any]:
    """Return what the page has to know about how a file stores its numbers.

    Args:
        dataset: The opened file.
        bands: The 1-based bands that are drawn.

    Returns:
        `unpack`, each band's scale and offset, unless every band holds its values as they are. And `opaque_bits`, how
        many bits "opaque" fills in the band of transparency GDAL adds to a file without a missing value, unless that
        is all of them.
    """
    kind = str(dataset.dtype[0])
    opaque = (
        {}
        if kind in {"uint8", "uint16"}
        else {"opaque_bits": _OPAQUE_BITS.get(kind, 8)}
    )
    pairs = [
        (float(dataset.bands.scale[band - 1]), float(dataset.bands.offset[band - 1]))
        for band in bands
    ]
    plain = all(pair == (1.0, 0.0) for pair in pairs)
    return opaque if plain else {"unpack": pairs, **opaque}


def chosen_bands(dataset: Any, bands: Any, *, call: str) -> tuple[int, ...]:
    """Resolve which bands are drawn.

    Args:
        dataset: The opened file.
        bands: The caller's `bands=`.
        call: The public method, for the messages.

    Returns:
        One 1-based band to colour, or three for red, green and blue.

    Raises:
        ValueError: when `bands` is neither one band nor three, or names one the file does not have.
    """
    held = int(dataset.band_count)
    if bands is None:
        # A fourth band is transparency. More of them are measurements, whatever they are stored as.
        picture = held in {3, 4} and all(
            str(kind) == "uint8" for kind in dataset.dtype[:3]
        )
        return (1, 2, 3) if picture else (1,)
    several = isinstance(bands, Iterable) and not isinstance(bands, str)
    named = tuple(bands) if several else (bands,)
    whole = all(isinstance(b, Integral) and not isinstance(b, bool) for b in named)
    if not whole or len(named) not in {1, 3}:
        raise ValueError(f"{call} takes one band, or three; got {bands!r}")
    chosen = tuple(int(band) for band in named)
    outside = [band for band in chosen if not 1 <= band <= held]
    if outside:
        raise ValueError(
            f"{call} cannot draw band {outside[0]}: the file has {held}, numbered from 1"
        )
    return chosen
