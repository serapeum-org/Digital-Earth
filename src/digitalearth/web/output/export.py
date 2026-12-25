"""ExportMixin — web-tier export & sharing (DW.6, recipe W7).

The headline of the tier: turn any ``WebMap`` into a shareable artifact.

* ``to_html`` — the standalone HTML string (optionally fully offline);
* offline bundling — inline the ``maplibre-gl`` JS/CSS that ``to_html`` otherwise CDN-references, so the page
  opens with no network (best-effort: fetched once at save time);
* PNG snapshot — render the HTML in a headless browser and screenshot it. The browser is an **optional,
  gated** dependency (not in the ``[web]`` extra): ``save(*.png)`` raises an actionable ``ImportError`` when
  neither Playwright nor Selenium is installed, rather than failing obscurely.
* ``save_animation`` — one screenshot per time step, encoded at ``fps`` frames per second (the rate every
  tier's animation entry point takes). The encoder is chosen from the output: a ``.gif`` is encoded by Pillow
  (which arrives with matplotlib), a ``.mp4`` by ffmpeg via ``imageio-ffmpeg``; ``format=`` forces either one.
  The frame pipeline — render one page per step, screenshot it — is identical for both. ``animate``,
  ``to_gif`` and a seconds-per-frame ``duration=`` were its older spellings.

``WebMapBase.save`` dispatches HTML vs. PNG and the ``offline`` flag here (the base sits first in the MRO, so
these are hooks it calls, not overrides). urllib / browser libs are imported lazily.
"""

import itertools
import math
import os
import pathlib
import re
import tempfile
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any, Self

from loguru import logger

from digitalearth.base.animation import DEFAULT_FPS
from digitalearth.base.stylefiles import LayerStyle, StyleClass, hex_color
from digitalearth.web.client.page import PageWriter
from digitalearth.web.core.base import DEFAULT_TITLE
from digitalearth.web.output.browser import drive

# `DEFAULT_FPS` is imported above rather than declared here: the rate every tier's animation entry point
# defaults to lives in `digitalearth.base.animation`, so one number means one speed whichever backend renders
# the series. It stays importable from this module because that is where this tier's callers and tests already
# reach for it.


def _write_gif(frames: list, path: str, *, duration: float, loop: int) -> None:
    """Encode PNG frames into an animated GIF.

    Pillow does the encoding — it arrives with matplotlib, so a GIF needs no dependency the tier does not
    already have. The MP4 counterpart (:func:`_write_mp4`) needs ffmpeg and is gated accordingly.

    Args:
        frames: Paths to the rendered PNG frames, in order.
        path: Where to write the GIF.
        duration: Seconds each frame is held.
        loop: Repeat count; ``0`` loops forever.

    Raises:
        ValueError: when there are no frames to write. ``save_animation`` cannot reach this — it refuses a
            series of fewer than two steps first — but this function is the encoder for any frame list, so
            it checks rather than writing a GIF with nothing in it.
    """
    from PIL import Image

    if not frames:
        raise ValueError("no frames to write")
    images = []
    for frame in frames:
        # Closed before the GIF is written: PIL opens lazily, and a still-open frame keeps a Windows file
        # handle on the caller's temporary directory, which then fails to delete.
        with Image.open(frame) as handle:
            images.append(handle.convert("RGB"))
    images[0].save(
        path,
        save_all=True,
        append_images=images[1:],
        duration=int(duration * 1000),
        loop=int(loop),
    )


def _require_ffmpeg() -> Any:
    """Import and return the ``imageio-ffmpeg`` encoder, or raise an actionable ``ImportError``.

    ffmpeg is an optional dependency ``digitalearth[web]`` does not pull (just as the headless browser the
    frames themselves need is not). This is the one place that names the missing package and the GIF
    fallback, so :meth:`ExportMixin.save_animation` can probe it **before** rendering any frame and
    :func:`_write_mp4` can import it at encode time, both failing with the same sentence rather than obscurely
    inside ffmpeg.

    Returns:
        The imported ``imageio_ffmpeg`` module.

    Raises:
        ImportError: when ``imageio-ffmpeg`` (the bundled ffmpeg encoder) is not installed.
    """
    try:
        import imageio_ffmpeg
    except ImportError as err:
        raise ImportError(
            "MP4 export needs imageio-ffmpeg (the bundled ffmpeg encoder), which is not part of "
            "digitalearth[web]. Install it with `pip install imageio-ffmpeg`, or save a .gif instead."
        ) from err
    return imageio_ffmpeg


def _write_mp4(frames: list, path: str, *, fps: float) -> None:
    """Encode PNG frames into an H.264 MP4 video.

    The frame pipeline is the GIF encoder's — one rendered PNG per time step, in order — and only the
    encoder differs: ``imageio-ffmpeg`` streams the frames through ffmpeg's libx264 rather than Pillow
    writing a GIF. ffmpeg is an optional dependency ``digitalearth[web]`` does not pull (just as the headless
    browser the frames themselves need is not), so a missing encoder raises an actionable ``ImportError``
    rather than failing obscurely.

    Args:
        frames: Paths to the rendered PNG frames, in order.
        path: Where to write the MP4.
        fps: Frames per second of playback.

    Raises:
        ValueError: when there are no frames to write — the same guard the GIF encoder keeps, since this is
            the encoder for any frame list.
        ImportError: when ``imageio-ffmpeg`` (the bundled ffmpeg encoder) is not installed.
    """
    import numpy as np
    from PIL import Image

    if not frames:
        raise ValueError("no frames to write")
    imageio_ffmpeg = _require_ffmpeg()

    arrays = []
    for frame in frames:
        # Closed before encoding, for the same Windows file-handle reason the GIF encoder closes its frames.
        with Image.open(frame) as handle:
            arrays.append(np.asarray(handle.convert("RGB")))
    height, width = arrays[0].shape[:2]
    # macro_block_size=1 keeps each frame's own dimensions instead of silently padding them up to a multiple
    # of 16, so the MP4 is the size the map drew — the fidelity the GIF path gets from Pillow for free.
    # `-f mp4` forces the container: ffmpeg otherwise picks the muxer from the path suffix, so a `format="mp4"`
    # written to a non-`.mp4` name would encode an empty file under the wrong muxer.
    writer = imageio_ffmpeg.write_frames(
        path,
        size=(width, height),
        fps=float(fps),
        macro_block_size=1,
        output_params=["-f", "mp4"],
    )
    writer.send(None)  # seed the generator-coroutine before the first frame
    try:
        for array in arrays:
            writer.send(array.tobytes())
    finally:
        writer.close()


#: CDN asset URLs (js/css) ``to_html`` references, matched for offline inlining.
_ASSET_RE = re.compile(
    r'<(script|link)[^>]*?(?:src|href)="(?P<url>https?://[^"]+?\.(?:js|css))"[^>]*?>(?:</script>)?'
)

#: One full trips loop plays over this many real seconds for the live driver — the same wall-clock period the
#: saved-page runtime uses (``TRIPS_LOOP_WALL_MS`` in ``de_maplibre.js``), so the two paths animate at one pace.
_TRIPS_LOOP_SECONDS = 10.0


#: Frames per second `play()` pushes when neither it nor a `trips()` layer names a rate.
_PLAY_FPS = 12.0


def _playback_fps(trips: list[dict], fps: float | None) -> float:
    """Return the frame rate the live driver pushes at.

    Args:
        trips: The trips entries from the animation spec, each with the ``fps`` its `trips()` call named.
        fps: The rate given to `play()`, or ``None``.

    Returns:
        `fps` when given; otherwise the highest rate a trips layer asked for, since one overlay carries them
        all; otherwise :data:`_PLAY_FPS`.
    """
    if fps is not None:
        return float(fps)
    return max((t["fps"] for t in trips if t["fps"] is not None), default=_PLAY_FPS)


def _trip_time_range(layers: list[dict], layer_id: str) -> tuple[float, float] | None:
    """Return ``(min, max)`` of every timestamp across a trips layer's rows, or ``None`` when it has none.

    Args:
        layers: The deck.gl layer specs (each a dict with an ``id`` and row ``data``).
        layer_id: The trips layer whose timestamp span is wanted.

    Returns:
        The span the clock sweeps ``currentTime`` across, or ``None`` when the layer or its times are absent.
    """
    times: list[float] = []
    for layer in layers:
        if layer.get("id") != layer_id:
            continue
        for row in layer.get("data") or []:
            times.extend(row.get("timestamps") or [])
    return (min(times), max(times)) if times else None


def _trip_phase(frame: int, fps: float, loop: bool) -> float:
    """Return the ``0..1`` position within the trips loop at frame ``frame``.

    A looping layer wraps every :data:`_TRIPS_LOOP_SECONDS`; a non-looping one rises once to ``1`` and holds.

    Args:
        frame: The zero-based frame index.
        fps: Frames per second being pushed.
        loop: Whether the layer loops.

    Returns:
        The phase in ``[0, 1]``.
    """
    wall_seconds = frame / fps
    if loop:
        return (wall_seconds % _TRIPS_LOOP_SECONDS) / _TRIPS_LOOP_SECONDS
    return min(wall_seconds / _TRIPS_LOOP_SECONDS, 1.0)


def _set_layer_current_time(layers: list[dict], layer_id: str, current: float) -> None:
    """Set ``currentTime`` on the deck layer with ``layer_id`` in place.

    Args:
        layers: The deck.gl layer specs (mutated in place).
        layer_id: The layer to advance.
        current: The new ``currentTime``.
    """
    for layer in layers:
        if layer.get("id") == layer_id:
            layer["currentTime"] = current


def _advance_trips_frame(
    layers: list[dict], trips: list[dict], ranges: dict, frame: int, fps: float
) -> None:
    """Set each trips layer's ``currentTime`` for frame ``frame`` (mutating ``layers`` in place).

    Each layer's time is its span start plus the frame's phase across its span (the per-call `duration`, or the
    timestamps' own span). A layer whose span is unknown (no timestamps) is skipped.

    Args:
        layers: The deck.gl layer specs (mutated in place).
        trips: The trips entries from the animation spec (``layerId`` / ``duration`` / ``loop``).
        ranges: Each trips `layerId` mapped to its ``(min, max)`` timestamp span (or ``None``).
        frame: The zero-based frame index.
        fps: Frames per second being pushed.
    """
    for cfg in trips:
        span_range = ranges.get(cfg["layerId"])
        if span_range is None:
            continue
        start, end = span_range
        span = cfg["duration"] if cfg["duration"] is not None else end - start
        if span <= 0:
            span = 1.0
        current = start + _trip_phase(frame, fps, cfg["loop"]) * span
        _set_layer_current_time(layers, cfg["layerId"], current)


def _camera_easeto_calls(
    camera: dict, fps: float, frames: int
) -> dict[int, list[dict]]:
    """Schedule the camera tour's ``easeTo`` options by the frame index they should be pushed at.

    The map already opened at keyframe 0, so the tour eases from there to keyframe 1, 2, … Each leg is pushed
    when its start time (the sum of the earlier legs' durations) falls due, converted to a frame index at `fps`.
    A looping tour then eases back to keyframe 0 and starts over until `frames` runs out, as the saved page does.

    Args:
        camera: The camera tour ``{"keyframes": [...], "loop": ...}``.
        fps: Frames per second being pushed.
        frames: How many frames will be pushed; a looping tour is scheduled up to this many.

    Returns:
        A mapping of frame index to the list of ``easeTo`` option dicts to push at that frame.
    """
    keyframes = camera.get("keyframes") or []
    legs = [{"duration": 2000.0, **keyframe} for keyframe in keyframes[1:]]
    due: Iterable[dict] = legs
    if camera.get("loop"):
        legs += [{"duration": 2000.0, **keyframe} for keyframe in keyframes[:1]]
        # A tour that takes no time would repeat forever on one frame, so it plays once.
        if any(leg["duration"] > 0 for leg in legs):
            due = itertools.cycle(legs)
    schedule: dict[int, list[dict]] = {}
    elapsed_ms = 0.0
    for leg in due:
        index = int(round(elapsed_ms / 1000.0 * fps))
        if index >= frames:
            break
        schedule.setdefault(index, []).append(dict(leg))
        elapsed_ms += leg["duration"]
    return schedule


if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.web.core.base import WebMapBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object


#: What a style file calls the features of each kind of MapLibre layer.
_STYLE_SHAPES = {"circle": "point", "line": "line", "fill": "polygon"}


def _class_colors(expression: Any) -> list[str]:
    """Return the colours an expression gives the classes of a column, in their order.

    Args:
        expression: A colour as a builder writes it: a `match` over names, or a `step` over ranges inside a `case`.

    Returns:
        The colours, without the one of missing data. Empty for a ramp, which has no classes.
    """
    if expression[0] == "match":
        return list(expression[3:-1:2])
    stepped = expression[2] if expression[0] == "case" else expression
    return list(stepped[2::2]) if stepped[0] == "step" else []


def _constant_paint(
    layer_id: str, paint: Mapping[str, Any], name: str, default: Any
) -> Any:
    """Return a paint value, or the default where it changes from feature to feature.

    Args:
        layer_id: The layer, for the warning.
        paint: The layer's paint, in MapLibre's spelling.
        name: The property.
        default: What a style file gets when it cannot say what the layer has.
    """
    value = paint.get(name, default)
    if isinstance(value, (str, int, float)):
        return value
    logger.warning(
        "layer {!r}: {} follows a column, which a style file cannot say; {} is written",
        layer_id,
        name,
        default,
    )
    return default


class ExportMixin(_MixinBase):
    """Export builders (HTML / offline HTML / PNG) for :class:`~digitalearth.web.map.WebMap`.

    A capability mixin of :class:`~digitalearth.web.map.WebMap`: it is only ever composed into that map class, never
    instantiated or subclassed on its own. Its methods reach the layer registry, the display CRS and the render/save
    lifecycle — and the sibling mixins' methods — through ``self``, and only the composition supplies those.

    The ``if TYPE_CHECKING`` base declared above the class is what records that contract for a type checker: it
    resolves each ``self.<attr>`` against :class:`~digitalearth.web.core.base.WebMapBase`, the state ``WebMap`` inherits.
    At runtime that base is plain ``object``, so composing this mixin leaves the ``WebMap`` MRO exactly what it was
    before the annotation.

    See Also:
        digitalearth.web.map.WebMap: the composition that supplies the state these methods use.
        digitalearth.web.core.base.WebMapBase: the typing-only base declared above the class.
    """

    def to_html(
        self, *, title: str = DEFAULT_TITLE, offline: bool = False, **kwargs: Any
    ) -> str:
        """Return the map as a standalone HTML string.

        The string has no location on disk, so a tiled-raster (``TileRoute``) reference is expressed relative to
        the working directory the page is assumed to open from — never as an absolute machine path. :meth:`save`,
        which does know the page's directory, rebases relative to that instead.

        Args:
            title: HTML document title.
            offline: When True, inline the ``maplibre-gl`` JS/CSS so the page needs no network (best-effort).
            **kwargs: Forwarded to ``MapWidget.to_html``.

        Returns:
            The HTML document as a string.

        Raises:
            ImportError: when the ``web`` extra is not installed.
        """
        # to_html has no page location on disk, so it assumes the page opens from the working directory and
        # expresses a tiled reference relative to it — never an absolute machine path (#628, review M1).
        widget = self._build_map_widget(base_dir=".", live=False)
        html = self._page_writer(widget).html(title=title, **kwargs)
        return self._inline_offline_assets(html) if offline else html

    @staticmethod
    def _deck_layers_of(widget: Any) -> list[dict]:
        """Return a mutable copy of the deck.gl layer specs the widget recorded (the overlay's layers).

        Read off the serialized ``addDeckOverlay`` call so the live driver can mutate a trips layer's
        ``currentTime`` frame by frame and re-push them. Deep-copied so mutation does not disturb the widget's
        own recorded state.

        Args:
            widget: The built map widget.

        Returns:
            The overlay's layer specs, or an empty list when the map drew no deck overlay.
        """
        import copy

        for method, args in widget.to_dict().get("calls", []):
            if method == "addDeckOverlay" and args:
                return copy.deepcopy(list(args[0]))
        return []

    def play(self, *, seconds: float = 10.0, fps: float | None = None) -> Self:
        """Animate the **live** widget: sweep the trips clock and play the camera tour, in the notebook.

        The saved page animates itself (the export runtime's `requestAnimationFrame` clock); the live widget
        has no such clock we can drive, so this pushes frames to it from Python for `seconds` at `fps` — each
        frame advances every `trips()` layer's `currentTime` across its time span (looping over the same
        ten-second wall-clock period the saved page uses) and re-pushes the deck overlay, and the `tour()`
        keyframes are eased through on schedule. It **blocks** for `seconds` while it plays, and the smoothness
        is bounded by the widget's messaging rate — the saved page is the better artefact for a long or smooth
        animation. Display the map in one cell and call this in a later one: until the map has loaded, frames
        only queue up, and they all arrive at once when it does.

        Args:
            seconds: How long to play, in real seconds.
            fps: Frames per second to push to the widget; ``None`` uses the highest `fps` given to a `trips()`
                layer, or 12 when none was.

        Returns:
            This map (chainable).

        Raises:
            ValueError: when the map has no animation to play (no `trips()` layer and no `tour()`).
        """
        import time

        spec = self._animation_spec()
        if spec is None:
            raise ValueError(
                "play(): the map has no animation to play — add a trips() layer or a tour() first"
            )
        # Drive the bare MapWidget, never render()'s return value: with a time-slider or basemap picker that
        # return is an ipywidgets wrapper (a VBox) that has no to_dict/set_deck_layers. render() stores the bare
        # widget on self._widget regardless, so build one if needed and read it back from there.
        if self._widget is None:
            self.render()
        widget = self._widget
        trips = spec["trips"]
        # Read the layers off a fresh build, not the widget: once displayed, it has emptied the queue they were in.
        layers = (
            self._deck_layers_of(
                self._build_map_widget(with_controls=False, base_dir=".", live=False)
            )
            if trips
            else []
        )
        tooltip = self._deck_tooltips(layers)
        rate = _playback_fps(trips, fps)
        ranges = {t["layerId"]: _trip_time_range(layers, t["layerId"]) for t in trips}
        frames = max(1, int(round(seconds * rate)))
        camera_calls = (
            _camera_easeto_calls(spec["camera"], rate, frames) if spec["camera"] else {}
        )
        for i in range(frames):
            if trips and layers:
                _advance_trips_frame(layers, trips, ranges, i, rate)
                # Update the overlay render() added: add_deck_layers would stack another one every frame. Each
                # frame is its own copy, because a widget not displayed yet queues the object, not its values.
                widget.set_deck_layers([dict(layer) for layer in layers], tooltip)
            for options in camera_calls.get(i, []):
                widget.add_call("easeTo", options)
            time.sleep(1.0 / rate)
        return self

    @staticmethod
    def _inline_offline_assets(html: str) -> str:
        """Inline CDN ``<script src>`` / ``<link href>`` assets into ``html`` for offline use (best-effort).

        Fetches each referenced ``.js`` / ``.css`` URL once and replaces the tag with an inline
        ``<script>`` / ``<style>`` block, so the page opens without a network. A fetch failure (offline at
        save time) raises a clear error rather than silently shipping a still-online page.

        Args:
            html: The HTML produced by ``to_html`` (CDN-referencing).

        Returns:
            HTML with the external JS/CSS inlined.

        Raises:
            RuntimeError: when an asset cannot be fetched (e.g. no network at save time).
        """
        import urllib.request

        def _replace(match: "re.Match") -> str:
            url = match.group("url")
            try:
                with urllib.request.urlopen(url, timeout=30) as response:  # noqa: S310 - fixed CDN https URLs  # nosec B310
                    body = response.read().decode("utf-8")
            except Exception as err:  # network/offline at save time — fail loudly, don't ship a broken page
                raise RuntimeError(
                    f"offline=True could not fetch {url!r} to inline it; a network is needed at save time"
                ) from err
            if url.endswith(".css"):
                return f"<style>{body}</style>"
            return f"<script>{body}</script>"

        new_html, replaced = _ASSET_RE.subn(_replace, html)
        if replaced == 0 and re.search(r'https?://[^"\']+\.(?:js|css)', html):
            # The page still references a CDN asset our regex did not match — don't claim it is offline.
            raise RuntimeError(
                "offline=True found CDN asset references but inlined none of them; the to_html tag format "
                "may have changed. Report this so the inliner regex can be updated."
            )
        return new_html

    def _render_png(
        self, path: str, *, title: str = DEFAULT_TITLE, **kwargs: Any
    ) -> pathlib.Path:
        """Render the map to a PNG via a headless browser and return its path (gated optional dep).

        Tries Playwright, then Selenium; both render the standalone HTML offscreen and screenshot it. Neither
        is in the ``[web]`` extra, so this raises an actionable ``ImportError`` when no browser is available.

        Args:
            path: Output ``*.png`` file.
            title: HTML document title.
            **kwargs: Reserved for headless-browser options, and not forwarded to ``to_html``. Two keys
                are recognised: ``widget``, a pre-built map widget to render instead of building a fresh
                one (how :meth:`save_animation` renders a frame with one step visible), and ``kind``, the export
                name quoted in the missing-browser error so a GIF failure does not talk about PNG.

        Returns:
            The :class:`pathlib.Path` written.

        Raises:
            ImportError: when neither Playwright nor Selenium is installed.
        """
        # kwargs are reserved for future headless-browser options; they are NOT forwarded into to_html
        # (which would surface unknown-keyword errors from deep inside maplibre). `widget` is the one
        # exception: an animation frame hands in a widget it has already set the step visibility on.
        widget = kwargs.pop("widget", None)
        kind = kwargs.pop("kind", "PNG")
        _ = kwargs
        # No animation: a picture is one frame of it.
        html = PageWriter(
            widget or self._build_map_widget(with_controls=False, live=False)
        ).html(title=title)
        with tempfile.TemporaryDirectory() as tmp:
            html_path = pathlib.Path(tmp) / "map.html"
            html_path.write_text(html, encoding="utf-8")
            url = html_path.as_uri()
            for renderer in (self._png_via_playwright, self._png_via_selenium):
                try:
                    renderer(url, str(path))
                    return pathlib.Path(path)
                except ImportError:
                    continue
        raise ImportError(
            f"{kind} export needs a headless browser, which is not part of digitalearth[web]. Install "
            "Playwright (`pip install playwright && python -m playwright install chromium`) or Selenium + "
            "a driver."
        )

    def save_print(
        self,
        path: str | os.PathLike[str],
        *,
        title: str | None = None,
        caption: str | None = None,
        paper: str | tuple[float, float] = "A4",
        landscape: bool = True,
        dpi: int = 300,
        scale_bar: bool = True,
        north_arrow: bool = True,
    ) -> pathlib.Path:
        """Write the map on a page for print: a PDF, or a picture of one.

        The page has the map, a title, a scale bar and a north arrow, and the legends the map has. The map is drawn as
        many pixels to the inch as `dpi` asks for, so it is sharp on paper, and shows the credits of its basemap. In a
        PDF it is a picture, and what stands around it is text and lines. Buttons, sliders and tables are left out.

        Args:
            path: Where. The ending says as what: `.pdf`, `.png`, `.svg` or `.jpg`.
            title: The line over the map.
            caption: The line under it, for a source or a date.
            paper: `"A0"` to `"A5"`, `"letter"`, `"legal"`, `"tabloid"`, or a width and a height in millimetres.
            landscape: Whether the longer side of a named paper lies across.
            dpi: How many pixels to the inch the map is drawn with. A graphics card has a limit, often 16384 pixels
                across; a print beyond it is drawn as finely as the card can, and a warning says how finely.
            scale_bar: Whether to draw one. It holds in the middle of the map. A tilted map gets none, because what is
                far away is drawn smaller there.
            north_arrow: Whether to draw one.

        Returns:
            The path written.

        Raises:
            ImportError: when Playwright is not installed; it is not part of `digitalearth[web]`.
            RuntimeError: when the basemap does not load within a minute.
            ValueError: for another ending, a paper nobody named or without room for a map, or a `dpi` out of range or
                too high for the paper.

        Examples:
            - A landscape A4 page:
                ```python
                >>> from digitalearth.web import WebMap                                    # doctest: +SKIP
                >>> m = WebMap(style="positron").field("examples/data/acc4000.tif")        # doctest: +SKIP
                >>> m.save_print("flow.pdf", title="Flow accumulation", caption="Source: HydroSHEDS")  # doctest: +SKIP
                WindowsPath('flow.pdf')

                ```

        See Also:
            save: writes the page a browser shows, or a snapshot of it.
            digitalearth.api.to_backend: draws fields, lines, polygons, labels and text again as a figure of lines.
        """
        from digitalearth.web.output.htmldoc import HtmlDocument
        from digitalearth.web.output.printing import (
            MAX_CANVAS,
            PrintPage,
            check_format,
            page_picture,
        )

        check_format(path, "WebMap.save_print()")
        page = PrintPage(
            paper=paper,
            landscape=landscape,
            dpi=dpi,
            title=title,
            caption=caption,
            scale_bar=scale_bar,
            north_arrow=north_arrow,
        )
        state = self._build_map_widget(with_controls=False, live=False).to_dict()
        # MapLibre draws no wider than 4096 pixels unless it is told that it may.
        options = {**state["mapOptions"], "maxCanvasSize": MAX_CANVAS}
        document = HtmlDocument.single(
            {**state, "mapOptions": options},
            height=page.pixels[1],
            container_id="print",
        )
        picture, view = page_picture(
            document.render(title=title or DEFAULT_TITLE), "print", page.pixels, dpi
        )
        return page.write(picture, view, path)

    def layer_style(self, layer_id: str | None = None) -> LayerStyle:
        """Return how a layer of features is drawn, in the terms other mapping programs have.

        Args:
            layer_id: The layer; `None` takes the one drawn last.

        Returns:
            Its shape, its classes and their colours, its outline, width and size.

        Raises:
            KeyError: when no layer has that id.
            ValueError: when the layer is not one of points, lines or polygons, or its colours follow a column without
                steps.

        See Also:
            save_style: writes it to a file.
        """
        chosen = self._last_layer_id if layer_id is None else layer_id
        if chosen is None:
            raise ValueError(
                "WebMap.layer_style() has no layer to read: draw one first"
            )
        layer = self.get_layer(chosen)
        props = layer.symbology.props
        shape = _STYLE_SHAPES.get(str(props.get("maplibre_type")))
        if shape is None:
            raise ValueError(
                f"layer {chosen!r} ({layer.kind}) is not drawn as points, lines or polygons, which is what a style "
                "file describes"
            )
        paint = dict(props.get("paint") or {})
        kind = {"point": "circle", "polygon": "fill"}.get(shape, "line")

        look: dict[str, Any] = {
            "opacity": float(_constant_paint(chosen, paint, f"{kind}-opacity", 1.0)),
            "outline_color": None,
            "name": layer.label or chosen,
        }
        if shape == "line":
            look["width"] = float(_constant_paint(chosen, paint, "line-width", 1.0))
        elif shape == "polygon":
            outline = paint.get("fill-outline-color")
            look["outline_color"] = None if outline is None else hex_color(outline)
        else:
            look["size"] = 2 * float(
                _constant_paint(chosen, paint, "circle-radius", 5.0)
            )
        encoding = layer.symbology.encoding("color")
        drawn = paint.get(f"{kind}-color", "#3388ff")
        # Asked of what is drawn: a layer another tier described may have classes, and be drawn here in one colour.
        if isinstance(drawn, str):
            return LayerStyle(shape, (StyleClass(hex_color(drawn)),), **look)
        if encoding is None or encoding.field is None or encoding.scale is None:
            raise ValueError(
                f"the colours of layer {chosen!r} ({layer.kind}) are not those of one column's values or ranges, which "
                "is what a style file describes"
            )
        return LayerStyle.from_scale(
            shape, encoding.field, encoding.scale, _class_colors(drawn), **look
        )

    def save_style(
        self, path: str | os.PathLike[str], layer_id: str | None = None
    ) -> pathlib.Path:
        """Write a layer's style to a file that QGIS and map servers read.

        Read one with `LayerStyle.read(path)`; its `options(table)` are the options of `choropleth()`.

        Args:
            path: Where. `.sld` is the open standard and `.qml` is QGIS's own format.
            layer_id: The layer; `None` takes the one drawn last.

        Returns:
            The path.

        Raises:
            KeyError: when no layer has that id.
            ValueError: for another ending, or for a layer whose style neither format has: see `layer_style`.

        Examples:
            - Take a map's colours to a desktop program:
                ```python
                >>> import tempfile
                >>> from pathlib import Path
                >>> import geopandas as gpd
                >>> from pyramids.feature import FeatureCollection
                >>> from shapely.geometry import box
                >>> from digitalearth import LayerStyle
                >>> from digitalearth.web import WebMap
                >>> areas = FeatureCollection(
                ...     {"use": ["farm", "town"]}, geometry=[box(4, 52, 5, 53), box(5, 52, 6, 53)], crs=4326
                ... )
                >>> m = WebMap().choropleth(areas, column="use", scheme="categorical")
                >>> with tempfile.TemporaryDirectory() as folder:
                ...     style = LayerStyle.read(m.save_style(Path(folder) / "use.sld"))
                >>> [each.value for each in style.classes]
                ['farm', 'town']

                ```
        """
        return self.layer_style(layer_id).write(path)

    def save_animation(
        self,
        path: str,
        *,
        fps: float = DEFAULT_FPS,
        loop: int = 0,
        title: str = DEFAULT_TITLE,
        format: str | None = None,
    ) -> pathlib.Path:
        """Write a temporal map's steps as an animated GIF or an MP4 video (recipe W7).

        A time series is the case where a moving image says most, and it is also the case a web page
        carries worst — a saved page shows a step picker, not an animation, and nothing could be pasted
        into a report. The other two tiers have had ``save_animation`` all along.

        One frame is rendered per time step, by making that step the only visible one and screenshotting
        the page, so the frames are the same pixels the map draws. That frame pipeline is shared by both
        output kinds; only the encoder differs — a GIF is written by Pillow, an MP4 by ffmpeg (via
        ``imageio-ffmpeg``).

        Args:
            path: Where to write the animation. The suffix picks the encoder when ``format`` is not given:
                ``.mp4`` encodes a video, anything else (``.gif`` by convention) a GIF.
            fps: Frames per second — the rate every tier's animation entry point takes, with the same
                default (:data:`DEFAULT_FPS`, ``3.0``, declared once in
                :mod:`digitalearth.base.animation`), so one number means one speed across the whole
                package. This entry point used to be spelled ``duration=0.8`` (one frame held 0.8 s, i.e.
                1.25 fps); a call that names no rate now renders faster, and ``fps=1.25`` restores the
                previous speed.
            loop: How many times to repeat; ``0`` loops forever. GIF only — an MP4 carries no loop field
                (a player or the HTML ``<video loop>`` attribute decides), so it is ignored for ``.mp4``.
            title: HTML document title used while rendering.
            format: Force the encoder — ``"gif"`` or ``"mp4"`` — regardless of the path suffix; ``None``
                infers it from the suffix.

        Returns:
            The :class:`pathlib.Path` written.

        Raises:
            ValueError: when the map has no time steps to animate, or fewer than two; when ``fps`` is not a
                finite positive number (a zero rate has no frame to hold, and a ``nan``/``inf`` one is no
                rate at all); or when ``format`` is neither ``"gif"`` nor ``"mp4"``.
            ImportError: when no headless browser is installed — the same gated dependency the PNG snapshot
                needs, deliberately not part of ``digitalearth[web]`` — or, for an MP4, when
                ``imageio-ffmpeg`` is absent.

        Examples:
            - Animate a raster stack to a GIF, or to an MP4 by changing the suffix:
                ```python
                >>> from digitalearth.web import WebMap                           # doctest: +SKIP
                >>> from pyramids.dataset.collection import DatasetCollection   # doctest: +SKIP
                >>> stack = DatasetCollection.from_files(["jan.tif", "feb.tif"])  # doctest: +SKIP
                >>> WebMap().basemap().timeslider(stack).save_animation("out.gif")       # doctest: +SKIP
                >>> WebMap().basemap().timeslider(stack).save_animation("out.mp4")       # doctest: +SKIP

                ```

        See Also:
            digitalearth.web.temporal.temporal.TemporalMixin.timeslider: builds the steps this animates.
        """
        if not math.isfinite(float(fps)):
            raise ValueError(f"fps= must be a finite rate; got {fps!r}")
        if float(fps) <= 0:
            raise ValueError(f"fps= must be positive; got {fps!r}")
        container = self._animation_format(path, format)
        if container == "mp4":
            # Probe the encoder before rendering a single frame — each render launches a headless browser, so
            # a missing encoder must not cost the whole (slow) render first. This matches the up-front format
            # validation above; `_write_mp4` imports it again at encode time, raising the same message (L1).
            _require_ffmpeg()
        frames = self._temporal_frames()
        with tempfile.TemporaryDirectory() as work:
            images = [
                self._frame_png(
                    pathlib.Path(work) / f"frame{index}.png",
                    frame,
                    title,
                    kind=container.upper(),
                )
                for index, frame in enumerate(frames)
            ]
            if container == "mp4":
                _write_mp4(images, path, fps=float(fps))
            else:
                _write_gif(images, path, duration=1.0 / float(fps), loop=loop)
        return pathlib.Path(path)

    @staticmethod
    def _animation_format(path: str, fmt: str | None) -> str:
        """Resolve which encoder :meth:`save_animation` should use: ``"gif"`` or ``"mp4"``.

        ``fmt`` wins when given, so a caller can force the encoder regardless of the filename; otherwise the
        path suffix decides, defaulting to GIF for any non-``.mp4`` name (the historical behaviour, where
        ``save_animation`` always wrote a GIF).

        Args:
            path: The output path, whose suffix is consulted when ``fmt`` is ``None``.
            fmt: An explicit ``"gif"``/``"mp4"`` override, or ``None`` to infer from ``path``.

        Returns:
            Either ``"gif"`` or ``"mp4"``.

        Raises:
            ValueError: when ``fmt`` names a format that is neither GIF nor MP4.
        """
        if fmt is not None:
            chosen = str(fmt).lower().lstrip(".")
        else:
            suffix = pathlib.Path(str(path)).suffix.lower().lstrip(".")
            chosen = suffix if suffix == "mp4" else "gif"
        if chosen not in {"gif", "mp4"}:
            raise ValueError(f"animation format must be 'gif' or 'mp4'; got {fmt!r}")
        return chosen

    def _temporal_frames(self) -> list:
        """Return the visible-layer set for each time step, oldest first.

        Returns:
            One list of layer ids per step — the layers that must be visible in that frame.

        Raises:
            ValueError: when there is no series to animate, naming what to add.
        """
        config = getattr(self, "_temporal", None)
        layer_ids = list((config or {}).get("layer_ids") or [])
        # The `mode != "raster"` gate is a deliberate policy, not a capability limit: since WB-4 a vector
        # series also builds one addressable layer per step, so `[[id] for id in layer_ids]` would render it
        # frame-by-frame exactly as the raster stack does. A vector series is exported as the saved-page
        # step picker instead; dropping this gate is all it would take to animate one, if that is ever wanted.
        if config is None or (config.get("mode") != "raster") or len(layer_ids) < 2:
            raise ValueError(
                "save_animation() needs a raster time series with at least two steps; add one with "
                "timeslider(collection). A vector time-slider is exported as a layer-switcher step picker "
                "rather than rendered to animation frames."
            )
        return [[layer_id] for layer_id in layer_ids]

    def _frame_png(
        self, path: Any, visible: list, title: str, *, kind: str = "GIF"
    ) -> pathlib.Path:
        """Render one animation frame by showing only ``visible`` and screenshotting the page.

        Args:
            path: Where to write this frame.
            visible: The layer ids to show; every other step layer is hidden.
            title: HTML document title used while rendering.
            kind: The export name quoted in the missing-browser error — ``"GIF"`` or ``"MP4"``, threaded from
                the resolved container so an MP4 save does not report a GIF failure (N1).

        Returns:
            The frame's :class:`pathlib.Path`.
        """
        config = self._temporal or {}
        steps = list(config.get("layer_ids") or [])
        widget = self._build_map_widget(with_controls=False, live=False)
        for layer_id in steps:
            widget.set_visibility(layer_id, layer_id in visible)
        return self._render_png(str(path), title=title, widget=widget, kind=kind)

    @staticmethod
    def _png_via_playwright(url: str, path: str) -> None:
        """Screenshot `url` to `path` with Playwright, in a notebook too.

        Args:
            url: The page's address.
            path: The PNG file to write.

        Raises:
            ImportError: when Playwright is not installed.
        """
        from playwright.async_api import async_playwright

        async def shoot() -> None:
            """Open the page, let the map draw, and take the picture."""
            async with async_playwright() as play:
                browser = await play.chromium.launch()
                try:
                    page = await browser.new_page(
                        viewport={"width": 1024, "height": 768}
                    )
                    await page.goto(url, wait_until="networkidle")
                    # let MapLibre finish the first render
                    await page.wait_for_timeout(1500)
                    await page.screenshot(path=path)
                finally:
                    await browser.close()

        drive(shoot)

    @staticmethod
    def _png_via_selenium(url: str, path: str) -> None:
        """Screenshot ``url`` to ``path`` with headless Selenium (raises ImportError if not installed)."""
        from selenium import webdriver
        from selenium.webdriver.chrome.options import Options

        options = Options()
        options.add_argument("--headless=new")
        options.add_argument("--window-size=1024,768")
        driver = webdriver.Chrome(options=options)
        try:
            driver.get(url)
            driver.implicitly_wait(2)
            driver.save_screenshot(path)
        finally:
            driver.quit()


def swipe_html(
    before: Any, after: Any, *, title: str = DEFAULT_TITLE, height: int = 600
) -> str:
    """Return a standalone HTML page that wipes between two maps (WB-13).

    A module-level function, not a method, because it **composes two maps** into one artifact —
    the same reason ``grid`` / ``shared_colorbar`` are functions. The page overlays the two maps,
    keeps their cameras in sync, and clips the ``after`` map to the right of a draggable divider,
    so a viewer wipes between two states of the same area (two basemaps, two dates, before/after an
    event). It is rendered through :class:`~digitalearth.web.output.htmldoc.HtmlDocument`, our own export
    document, because py-maplibregl's single-container ``to_html`` cannot host two maps in one page.

    Args:
        before: The map shown on the **left** of the divider (a :class:`~digitalearth.web.map.WebMap`).
        after: The map shown on the **right** of the divider, clipped to it.
        title: The HTML document title.
        height: The map height in CSS pixels.

    Returns:
        The standalone HTML document as a string.
    """
    from digitalearth.web.layout import played
    from digitalearth.web.output.htmldoc import HtmlDocument

    document = HtmlDocument.swipe(
        before._build_map_widget(live=False).to_dict(),
        after._build_map_widget(live=False).to_dict(),
        height=height,
        animations=played((before, after), linked=True),
    )
    return document.render(title=title)


def save_swipe(
    before: Any,
    after: Any,
    path: str,
    *,
    title: str = DEFAULT_TITLE,
    height: int = 600,
    offline: bool = False,
) -> pathlib.Path:
    """Write a WB-13 swipe page (see :func:`swipe_html`) to ``path``.

    Args:
        before: The map shown on the left of the divider.
        after: The map shown on the right of the divider.
        path: Where to write the ``.html`` file.
        title: The HTML document title.
        height: The map height in CSS pixels.
        offline: When ``True``, inline the maplibre-gl CDN assets so the page opens with no network
            (best-effort; fetched once at save time), the same contract ``to_html(offline=True)`` has.

    Note:
        If a map carries a geocoder, its MapTiler API key is serialised into the written file — a
        client-side geocoder cannot query MapTiler without it. Use a referrer-restricted key when
        sharing the page.

    Returns:
        The :class:`pathlib.Path` written.

    Raises:
        RuntimeError: when ``offline=True`` and an asset cannot be fetched (no network at save time).
    """
    html = swipe_html(before, after, title=title, height=height)
    if offline:
        html = ExportMixin._inline_offline_assets(html)
    out = pathlib.Path(path)
    out.write_text(html, encoding="utf-8")
    return out


def minimap_html(
    main: Any,
    *,
    overview: Any = None,
    title: str = DEFAULT_TITLE,
    height: int = 600,
    mini_size: tuple[int, int] = (200, 150),
) -> str:
    """Return a standalone HTML page with a main map and a synced overview minimap (WB-20).

    A module-level function for the same reason as :func:`swipe_html` — it composes a main map and
    an overview into one artifact. The overview follows the main map at a lower zoom, draws a
    rectangle of the main map's current view, and recentres the main map when clicked. It is
    rendered through our own :class:`~digitalearth.web.output.htmldoc.HtmlDocument`, because py-maplibregl's
    single-container ``to_html`` cannot host the second (overview) map.

    Args:
        main: The main map (a :class:`~digitalearth.web.map.WebMap`), shown full size.
        overview: The map drawn in the inset; ``None`` uses a plain ``WebMap().basemap()`` overview.
        title: The HTML document title.
        height: The main map height in CSS pixels.
        mini_size: ``(width, height)`` of the overview inset, in CSS pixels.

    Returns:
        The standalone HTML document as a string.
    """
    from digitalearth.web.map import WebMap
    from digitalearth.web.output.htmldoc import HtmlDocument

    inset = overview if overview is not None else WebMap().basemap()
    document = HtmlDocument.minimap(
        main._build_map_widget(live=False).to_dict(),
        inset._build_map_widget(live=False).to_dict(),
        height=height,
        mini_size=mini_size,
    )
    return document.render(title=title)


def save_minimap(
    main: Any,
    path: str,
    *,
    overview: Any = None,
    title: str = DEFAULT_TITLE,
    height: int = 600,
    mini_size: tuple[int, int] = (200, 150),
    offline: bool = False,
) -> pathlib.Path:
    """Write a WB-20 minimap page (see :func:`minimap_html`) to ``path``.

    Args:
        main: The main map, shown full size.
        path: Where to write the ``.html`` file.
        overview: The inset map; ``None`` uses a plain basemap overview.
        title: The HTML document title.
        height: The main map height in CSS pixels.
        mini_size: ``(width, height)`` of the overview inset, in CSS pixels.
        offline: When ``True``, inline the maplibre-gl CDN assets (best-effort, fetched once).

    Note:
        If a map carries a geocoder, its MapTiler API key is serialised into the written file — a
        client-side geocoder cannot query MapTiler without it. Use a referrer-restricted key when
        sharing the page.

    Returns:
        The :class:`pathlib.Path` written.

    Raises:
        RuntimeError: when ``offline=True`` and an asset cannot be fetched (no network at save time).
    """
    html = minimap_html(
        main, overview=overview, title=title, height=height, mini_size=mini_size
    )
    if offline:
        html = ExportMixin._inline_offline_assets(html)
    out = pathlib.Path(path)
    out.write_text(html, encoding="utf-8")
    return out


def measure_html(
    map_: Any,
    *,
    distance: bool = True,
    area: bool = True,
    title: str = DEFAULT_TITLE,
    height: int = 600,
) -> str:
    """Return a standalone HTML page with a live on-map measure readout (WB-17).

    The page adds a draw control; drawing a line shows its geodesic length and drawing a polygon
    shows its area, updated live in an on-map panel. It is rendered through our own
    :class:`~digitalearth.web.output.htmldoc.HtmlDocument` because the readout needs the live map object
    and injected page JS, which py-maplibregl's sealed export does not expose. The readout is a
    convenience; the exact geodesic measure is still ``WebMap.drawn_features()`` through pyramids.

    The map is passed **without** calling :meth:`~digitalearth.web.decoration.decoration.DecorationMixin.measure`
    — the draw control is added by this page's own runtime, so a plain map is all that is needed.

    Args:
        map_: The map to measure on (a :class:`~digitalearth.web.map.WebMap`).
        distance: Offer the line tool and show the drawn length.
        area: Offer the polygon tool and show the drawn area.
        title: The HTML document title.
        height: The map height in CSS pixels.

    Returns:
        The standalone HTML document as a string.
    """
    from digitalearth.web.output.htmldoc import HtmlDocument

    document = HtmlDocument.measure(
        map_._build_map_widget(live=False).to_dict(),
        height=height,
        distance=distance,
        area=area,
    )
    return document.render(title=title)


def save_measure(
    map_: Any,
    path: str,
    *,
    distance: bool = True,
    area: bool = True,
    title: str = DEFAULT_TITLE,
    height: int = 600,
    offline: bool = False,
) -> pathlib.Path:
    """Write a WB-17 live-measure page (see :func:`measure_html`) to ``path``.

    Args:
        map_: The map to measure on.
        path: Where to write the ``.html`` file.
        distance: Offer the line tool and show the drawn length.
        area: Offer the polygon tool and show the drawn area.
        title: The HTML document title.
        height: The map height in CSS pixels.
        offline: When ``True``, inline the CDN assets (both maplibre-gl and mapbox-gl-draw) so the
            page opens with no network (best-effort, fetched once at save time).

    Note:
        If a map carries a geocoder, its MapTiler API key is serialised into the written file — a
        client-side geocoder cannot query MapTiler without it. Use a referrer-restricted key when
        sharing the page.

    Returns:
        The :class:`pathlib.Path` written.

    Raises:
        RuntimeError: when ``offline=True`` and an asset cannot be fetched (no network at save time).
    """
    html = measure_html(map_, distance=distance, area=area, title=title, height=height)
    if offline:
        html = ExportMixin._inline_offline_assets(html)
    out = pathlib.Path(path)
    out.write_text(html, encoding="utf-8")
    return out
