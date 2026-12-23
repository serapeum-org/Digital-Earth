"""What `WebMap.cog()` checks before a page is asked to read a file on a server.

The page reads the pixels and Python never does, so a mistake that Python does not catch shows as an empty map.
"""

from typing import Any

__all__ = ["READER_CRS", "chosen_bands", "value_range"]

#: The CRS the page's reader takes. It places tiles and does not reproject.
READER_CRS = 3857


def value_range(rescale: Any, call: str) -> tuple[float, float]:
    """Check the two values the colours span.

    Args:
        rescale: The caller's `rescale=`.
        call: The public method, for the message.

    Returns:
        The lower and the upper value.

    Raises:
        ValueError: when it is not two finite numbers in rising order.
    """
    try:
        low, high = (float(value) for value in rescale)
    except (TypeError, ValueError):
        low = high = float("nan")
    if not low < high or low == float("-inf") or high == float("inf"):
        raise ValueError(
            f"{call} needs rescale as two finite numbers, the lower first; got {rescale!r}"
        )
    return low, high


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
        picture = held >= 3 and all(str(kind) == "uint8" for kind in dataset.dtype[:3])
        return (1, 2, 3) if picture else (1,)
    chosen = (bands,) if isinstance(bands, int) else tuple(bands)
    whole = all(isinstance(b, int) and not isinstance(b, bool) for b in chosen)
    if not whole or len(chosen) not in {1, 3}:
        raise ValueError(f"{call} takes one band, or three; got {bands!r}")
    outside = [band for band in chosen if not 1 <= band <= held]
    if outside:
        raise ValueError(
            f"{call} cannot draw band {outside[0]}: the file has {held}, numbered from 1"
        )
    return chosen
