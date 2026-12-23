"""Small images a layer draws with: an arrowhead, and the tiles of a pattern fill.

MapLibre repeats an icon along a line and tiles an image over a polygon, but it has no shapes of its own; the page has
to be given the pixels. They are worked out here, so a map needs no image file and no network to draw them.
"""

from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

import numpy as np

__all__ = ["PATTERNS", "MapImage", "PageImages", "arrow_image", "pattern_image"]

#: The fills `pattern_image` can draw.
PATTERNS: tuple[str, ...] = ("stripes", "cross", "dots")

#: How a signed distance field is stored, which is MapLibre's own convention: the edge sits at three quarters of the
#: range, and the value falls to nothing this many pixels outside it.
_FIELD_EDGE = 0.75
_FIELD_REACH = 8.0


class PageImages(Protocol):
    """Pictures a layer draws with, which the page is given by a call before the layer is added."""

    #: The call that takes them.
    method: ClassVar[str]

    def call(self) -> tuple[Any, ...]:
        """Return the arguments of the call."""
        ...


@dataclass(frozen=True)
class MapImage:
    """An image the page is given under a name, for a layer to draw with.

    Attributes:
        id: The name a layer refers to it by.
        pixels: RGBA values, `(height, width, 4)` and `uint8`.
        recolored: Whether the layer paints it in a colour of its own. Such an image holds a distance field in its
            alpha channel, not a picture.
    """

    method: ClassVar[str] = "addImage"

    id: str
    pixels: np.ndarray
    recolored: bool = False

    def call(self) -> tuple[str, dict[str, Any], dict[str, bool]]:
        """Return the arguments of MapLibre's `addImage`.

        Returns:
            The name, the image as plain numbers, and its options.
        """
        height, width, _ = self.pixels.shape
        data = {"width": width, "height": height, "data": self.pixels.ravel().tolist()}
        return self.id, data, {"sdf": self.recolored}


def _distance_to_triangle(x: np.ndarray, y: np.ndarray, corners: Any) -> np.ndarray:
    """Return each pixel's distance to a triangle's outline, negative inside it.

    Args:
        x: The pixels' x coordinates.
        y: The pixels' y coordinates.
        corners: The three `(x, y)` corners, clockwise on screen.

    Returns:
        The distances, in pixels.
    """
    nearest = np.full(x.shape, np.inf)
    inside = np.ones(x.shape, dtype=bool)
    for (ax, ay), (bx, by) in zip(corners, [*corners[1:], corners[0]]):
        dx, dy = bx - ax, by - ay
        along = np.clip(((x - ax) * dx + (y - ay) * dy) / (dx * dx + dy * dy), 0, 1)
        nearest = np.minimum(
            nearest, np.hypot(x - ax - along * dx, y - ay - along * dy)
        )
        inside &= dx * (y - ay) - dy * (x - ax) >= 0
    return np.where(inside, -nearest, nearest)


def arrow_image(image_id: str, *, side: int = 32) -> MapImage:
    """Draw an arrowhead pointing right, which is along the line it is placed on.

    Args:
        image_id: The name to give it.
        side: The image's side, in pixels.

    Returns:
        The arrowhead, to be painted in the line's own colour.
    """
    margin = 7.0
    corners = [
        (margin, margin),
        (side - margin, side / 2),
        (margin, side - margin),
    ]
    y, x = np.mgrid[0:side, 0:side] + 0.5
    field = _FIELD_EDGE - _distance_to_triangle(x, y, corners) / _FIELD_REACH
    pixels = np.zeros((side, side, 4), dtype=np.uint8)
    pixels[..., 3] = np.clip(field, 0, 1) * 255
    return MapImage(image_id, pixels, recolored=True)


def pattern_image(
    image_id: str, pattern: str, color: str, *, side: int = 16
) -> MapImage:
    """Draw one tile of a pattern fill, clear between the marks.

    Args:
        image_id: The name to give it.
        pattern: One of :data:`PATTERNS`.
        color: The marks' colour, in any spelling matplotlib reads.
        side: The tile's side, in pixels.

    Returns:
        The tile. Its opposite edges meet, so it repeats without a seam.

    Raises:
        ValueError: for a pattern that is not one of the three, or a colour matplotlib cannot read.
    """
    from matplotlib.colors import to_rgba

    if pattern not in PATTERNS:
        raise ValueError(f"pattern= must be one of {list(PATTERNS)}; got {pattern!r}")
    y, x = np.mgrid[0:side, 0:side] + 0.5
    # Distance from the nearest mark's centre line, measured around the tile so that the edges agree.
    rising = np.abs((x + y + side / 2) % side - side / 2) / np.sqrt(2)
    if pattern == "stripes":
        distance = rising
    elif pattern == "cross":
        falling = np.abs((x - y + side / 2) % side - side / 2) / np.sqrt(2)
        distance = np.minimum(rising, falling)
    else:
        distance = np.hypot(x - side / 2, y - side / 2) - 2.0
    cover = np.clip(1.5 - distance, 0, 1)
    pixels = np.zeros((side, side, 4), dtype=np.uint8)
    red, green, blue, alpha = to_rgba(color)
    pixels[..., :3] = np.round(np.array([red, green, blue]) * 255)
    pixels[..., 3] = np.round(cover * alpha * 255)
    return MapImage(image_id, pixels)
