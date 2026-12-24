"""A web map on paper: the browser's own picture of it, on a page with a title, a scale bar and a north arrow.

The map is drawn by the browser, because nothing else draws every layer of it alike. It is drawn once more for the page,
as many pixels to the inch as the print asks for, so its lines and its letters are sharp. What stands around it is drawn
as lines and text, which a PDF keeps as such.
"""

import asyncio
import io
import math
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from loguru import logger

__all__ = ["PAPER_SIZES", "PrintPage", "page_picture"]

#: The papers that go by a name, as millimetres across and down.
PAPER_SIZES: dict[str, tuple[float, float]] = {
    "a0": (841, 1189),
    "a1": (594, 841),
    "a2": (420, 594),
    "a3": (297, 420),
    "a4": (210, 297),
    "a5": (148, 210),
    "letter": (215.9, 279.4),
    "legal": (215.9, 355.6),
    "tabloid": (279.4, 431.8),
}

#: The most pixels a printed map may have. The browser and the program that reads its picture both give up above about
#: this.
_MOST_PIXELS = 170_000_000

#: What a page can be written as.
_FORMATS = (".pdf", ".png", ".svg", ".jpg", ".jpeg")

_INCH = 25.4
#: How many of a page's pixels are an inch, whatever the screen has.
_CSS_DPI = 96
#: The space around the map, and what a line of text above or below it takes, in millimetres.
_MARGIN, _TITLE, _CAPTION = 10.0, 12.0, 7.0

#: The widest and highest a map may be drawn, in pixels. What the graphics card can do is the limit below that.
MAX_CANVAS = [16384, 16384]

#: How long to wait for the map's last tile, in milliseconds.
_PATIENCE = 60_000

#: What a reader of paper has no use for. The credits of the basemap are kept, and shown whole.
_PAPER_CSS = """
body { margin: 0; }
.maplibregl-ctrl-group, .maplibregl-ctrl-scale, .maplibregl-ctrl-attrib-button, .maplibregl-ctrl-logo,
.de-live-problem { display: none !important; }
"""

#: Wait until everything is drawn, and tell how the map is seen, whether it was `whole` when the patience ran out, how
#: many pixels it was `drawn` across, and the `problem` it shows, if any.
#: `null` when the page made no map. The map is asked, and not listened to: it tells of its loading once, which may be
#: before anybody listens.
_WHEN_DRAWN = """([id, patience]) => new Promise((resolve) => {
  const started = Date.now();
  const look = () => {
    const map = window.DE && window.DE.maps[id];
    const ready = Boolean(map && map._deReady);
    // Features read from an address come after the map has loaded.
    const whole = ready && !map._deAwaited && map.loaded() && map.areTilesLoaded();
    if (!whole && Date.now() - started < patience) return setTimeout(look, 100);
    if (!map) return resolve(null);
    if (!ready) return resolve({ late: true });
    const view = { lat: map.getCenter().lat, zoom: map.getZoom(), bearing: map.getBearing(), pitch: map.getPitch() };
    // What was added last fades in for a moment.
    const note = map.getContainer().querySelector(".de-live-problem");
    const said = { drawn: map.getCanvas().width, problem: note ? note.textContent : null };
    setTimeout(() => resolve({ ...view, whole, ...said }), 500);
  };
  look();
})"""


@dataclass(frozen=True)
class PrintPage:
    """What a printed map stands on, and what stands around it.

    Attributes:
        paper: The name of a paper, such as `"A4"`, or its width and height in millimetres.
        landscape: Whether the longer side of a named paper lies across.
        dpi: How many pixels to the inch the map is drawn with.
        title: The line over the map; `None` leaves no room for one.
        caption: The line under it, for a source or a date.
        scale_bar: Whether to draw one.
        north_arrow: Whether to draw one.

    Raises:
        ValueError: for a paper nobody named, one too small for a map, or a `dpi` out of range or too high for the
        paper.

    Examples:
        - The space an A4 page leaves for the map, in millimetres:
            ```python
            >>> from digitalearth.web.output.printing import PrintPage
            >>> PrintPage("A4", title="Rivers").map_size
            (277.0, 178.0)
            >>> PrintPage((100, 80)).map_size
            (80.0, 60.0)

            ```
    """

    paper: str | tuple[float, float] = "A4"
    landscape: bool = True
    dpi: int = 300
    title: str | None = None
    caption: str | None = None
    scale_bar: bool = True
    north_arrow: bool = True

    def __post_init__(self) -> None:
        """Refuse a page no map fits on."""
        if isinstance(self.paper, str) and self.paper.lower() not in PAPER_SIZES:
            raise ValueError(
                f"paper is one of {[name.upper() for name in PAPER_SIZES]}, or a width and a height in millimetres; "
                f"got {self.paper!r}"
            )
        if not 50 <= self.dpi <= 1200:
            raise ValueError(f"dpi is from 50 to 1200; got {self.dpi!r}")
        if min(self.map_size) < 20:
            raise ValueError(f"a page of {self.size} mm leaves no room for a map")
        across, down = self.map_size
        most = math.floor(math.sqrt(_MOST_PIXELS / (across * down)) * _INCH)
        if self.dpi > most:
            raise ValueError(
                f"a map of {across:g} by {down:g} mm can be printed with at most {most} dpi; got {self.dpi}"
            )

    @property
    def size(self) -> tuple[float, float]:
        """The page's width and height, in millimetres."""
        if not isinstance(self.paper, str):
            width, height = self.paper
            return float(width), float(height)
        short, long = PAPER_SIZES[self.paper.lower()]
        return (long, short) if self.landscape else (short, long)

    @property
    def map_size(self) -> tuple[float, float]:
        """The map's width and height, in millimetres."""
        width, height = self.size
        used = (_TITLE if self.title else 0) + (_CAPTION if self.caption else 0)
        return width - 2 * _MARGIN, height - 2 * _MARGIN - used

    @property
    def pixels(self) -> tuple[int, int]:
        """The map's width and height as a page counts them, 96 to the inch."""
        across, down = self.map_size
        return round(across / _INCH * _CSS_DPI), round(down / _INCH * _CSS_DPI)

    def write(
        self, picture: Any, view: dict[str, float], path: str | os.PathLike[str]
    ) -> Path:
        """Put a picture of the map on the page, and write it.

        Args:
            picture: The picture.
            view: How the map was seen: the `lat` of its centre, its `zoom`, `bearing` and `pitch`.
            path: Where. Its ending says as what.

        Returns:
            The path.
        """
        from cleopatra.styling.furniture import (
            NorthArrow,
            ScaleBar,
            add_north_arrow,
            add_scale_bar,
        )
        from matplotlib.figure import Figure
        from matplotlib.patheffects import withStroke

        width, height = self.size
        across, down = self.map_size
        bottom = _MARGIN + (_CAPTION if self.caption else 0)
        figure = Figure(figsize=(width / _INCH, height / _INCH), facecolor="white")
        axes = figure.add_axes(
            (_MARGIN / width, bottom / height, across / width, down / height)
        )
        wide, high = self.pixels
        # Measured in the page's pixels, which is what the map's scale is known in.
        axes.imshow(
            picture, extent=(0, wide, 0, high), aspect="auto", interpolation="none"
        )
        axes.set_xticks([])
        axes.set_yticks([])
        if self.title:
            above = (bottom + down + _TITLE / 2) / height
            figure.text(
                0.5, above, self.title, ha="center", va="center", size=16, weight="bold"
            )
        if self.caption:
            below = (_MARGIN + _CAPTION / 2 - 1) / height
            figure.text(
                _MARGIN / width, below, self.caption, ha="left", va="center", size=8
            )
        # A tilted map has no one scale: what is far away is drawn smaller.
        if self.scale_bar and abs(view["pitch"]) < 0.5:
            length, label = _bar(metres_per_pixel(view["lat"], view["zoom"]), wide)
            place = ScaleBar(
                label=label, location="lower left", ticks=False, label_size=8, box=True
            )
            add_scale_bar(axes, length, place)
        if self.north_arrow:
            # MapLibre turns the map; the arrow turns the other way.
            arrow = add_north_arrow(
                axes,
                -view["bearing"],
                NorthArrow(location="upper right", pad=(0.02, 0.05)),
            )
            # A map is dark or light, and the arrow has to be seen on both.
            for part in (*arrow.patches, *arrow.texts):
                part.set_path_effects([withStroke(linewidth=3, foreground="white")])
        target = Path(path)
        # The picture is stored as it was taken. Without this a PDF would draw it again at another size.
        figure.savefig(target, dpi=self.dpi)
        return target


def metres_per_pixel(latitude: float, zoom: float) -> float:
    """Return how many metres on the ground a page's pixel is, in the middle of a flat web map.

    Args:
        latitude: The latitude of the middle.
        zoom: The zoom level, as MapLibre counts it.

    Returns:
        The metres.

    Examples:
        - Half as many for each level:
            ```python
            >>> from digitalearth.web.output.printing import metres_per_pixel
            >>> round(metres_per_pixel(0, 0)), round(metres_per_pixel(0, 1)), round(metres_per_pixel(60, 0))
            (78272, 39136, 39136)

            ```
    """
    around = 2 * math.pi * 6_378_137.0
    return float(around * math.cos(math.radians(latitude)) / (512 * 2**zoom))


def _bar(metres: float, wide: int) -> tuple[float, str]:
    """Choose a scale bar: a round distance that takes at most a quarter of the map.

    Args:
        metres: How many metres a pixel is.
        wide: The map's width in pixels.

    Returns:
        The bar's length in pixels, and its label.
    """
    most = metres * wide / 4
    power = 10.0 ** math.floor(math.log10(most))
    distance = max(step * power for step in (1, 2, 5) if step * power <= most)
    label = f"{distance / 1000:,.12g} km" if distance >= 1000 else f"{distance:,.12g} m"
    return distance / metres, label


def check_format(path: str | os.PathLike[str], caller: str) -> None:
    """Refuse a file a page cannot be written as.

    Args:
        path: The file.
        caller: The public method, for the message.

    Raises:
        ValueError: for another ending.
    """
    ending = Path(path).suffix.lower()
    if ending not in _FORMATS:
        raise ValueError(
            f"{caller} writes {', '.join(_FORMATS)}; got {ending or path!r}"
        )


def _warn_of(view: dict[str, Any], wanted: int, dpi: int) -> None:
    """Say what a printed map lacks.

    Args:
        view: What the page told of its map.
        wanted: How many pixels across it was to be drawn.
        dpi: How many to the inch that is.
    """
    if not view.get("whole", True):
        logger.warning(
            "save_print: parts of the map had not arrived after {} seconds, and are missing from the page",
            _PATIENCE // 1000,
        )
    if view.get("problem"):
        logger.warning("save_print: the map has a problem: {}", view["problem"])
    drawn = view.get("drawn") or wanted
    # A pixel or two is rounding.
    if drawn < wanted - 2:
        logger.warning(
            "save_print: the map was drawn {} pixels across and not {}, which is {} to the inch; take a smaller paper "
            "or a lower dpi for a sharp print",
            drawn,
            wanted,
            round(dpi * drawn / wanted),
        )


def page_picture(
    html: str, container: str, pixels: tuple[int, int], dpi: int
) -> tuple[Any, dict[str, Any]]:
    """Draw a map's page in a browser nobody sees, and take a picture of the map.

    The browser is driven from a thread and an event loop of its own. In a notebook a loop runs already, and on Windows
    it is one of a kind that cannot start another program.

    Args:
        html: The page.
        container: The id of the map's element.
        pixels: The map's width and height, 96 to the inch.
        dpi: How many pixels to the inch the picture has.

    Returns:
        The picture, as a Pillow image, and how the map was seen.

    Raises:
        ImportError: when Playwright is not installed.
        RuntimeError: when the page does not draw the map.
    """
    from concurrent.futures import ThreadPoolExecutor

    try:
        from playwright.async_api import async_playwright
    except ImportError as error:
        raise ImportError(
            "a printed map is drawn by a headless browser, which is not part of digitalearth[web]. Install it with "
            "`pip install playwright && python -m playwright install chromium`"
        ) from error

    def draw() -> tuple[Any, dict[str, Any]]:
        """Run the browser in this thread, to the end."""
        starts_programs = getattr(asyncio, "ProactorEventLoop", None)
        with asyncio.Runner(loop_factory=starts_programs) as runner:
            return runner.run(_pictured(async_playwright, html, container, pixels, dpi))

    with ThreadPoolExecutor(max_workers=1) as own:
        return own.submit(draw).result()


async def _pictured(
    playwright: Any, html: str, container: str, pixels: tuple[int, int], dpi: int
) -> tuple[Any, dict[str, Any]]:
    """Do what :func:`page_picture` says, in the event loop it is run in.

    Args:
        playwright: What starts Playwright.
        html: The page.
        container: The id of the map's element.
        pixels: The map's width and height, 96 to the inch.
        dpi: How many pixels to the inch the picture has.

    Returns:
        The picture, and how the map was seen.

    Raises:
        RuntimeError: when the page does not draw the map.
    """
    import tempfile

    from PIL import Image

    wide, high = pixels
    with tempfile.TemporaryDirectory() as folder:
        page_file = Path(folder) / "map.html"
        page_file.write_text(html, encoding="utf-8")
        async with playwright() as play:
            browser = await play.chromium.launch()
            try:
                page = await browser.new_page(
                    viewport={"width": wide, "height": high},
                    device_scale_factor=dpi / _CSS_DPI,
                )
                page.set_default_timeout(_PATIENCE)
                await page.goto(page_file.as_uri())
                await page.add_style_tag(content=_PAPER_CSS)
                # The script ends by itself: Playwright sets no limit to one.
                view = await page.evaluate(_WHEN_DRAWN, [container, _PATIENCE])
                if view is None:
                    raise RuntimeError(
                        "the browser drew no map; open it with show() to see why"
                    )
                if view.get("late"):
                    raise RuntimeError(
                        f"the map's background had not loaded after {_PATIENCE // 1000} seconds, and nothing is drawn "
                        "before it; try again, or take another style="
                    )
                _warn_of(view, round(wide * dpi / _CSS_DPI), dpi)
                shot = await page.locator(f"#{container}").screenshot()
            finally:
                await browser.close()
    with warnings.catch_warnings():
        # Pillow warns of a large picture, which might come from a stranger. This one is our own.
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        return Image.open(io.BytesIO(shot)).convert("RGB"), view
