"""Animation export knobs forwarded to PyVista's movie/GIF writers (IM1).

`orbit`/`record` forward an `export_options` mapping to the active writer: `open_movie` for a video suffix,
`open_gif` otherwise. Verified against a fake plotter that captures the writer kwargs, so no real encoder or
display is needed.
"""

import pytest

from digitalearth.three_d.temporal.animation import _open_writer


class _FakeWriter:
    """A stand-in frame writer so `_open_writer`'s `mwriter` guard passes."""

    def close(self):
        """No-op close."""


class _FakePlotter:
    """Records the kwargs passed to `open_movie` / `open_gif` without encoding anything."""

    def __init__(self):
        self.movie_kwargs = None
        self.gif_kwargs = None
        self.mwriter = _FakeWriter()

    def open_movie(self, filename, **kwargs):
        """Capture the movie writer kwargs."""
        self.movie_kwargs = kwargs

    def open_gif(self, filename, **kwargs):
        """Capture the GIF writer kwargs."""
        self.gif_kwargs = kwargs


def test_movie_export_options_reach_open_movie():
    """A video suffix forwards `export_options` (e.g. `quality`) to `open_movie` beside `framerate`."""
    plotter = _FakePlotter()
    _open_writer(plotter, "scene.mp4", 12.0, export_options={"quality": 9})
    assert plotter.movie_kwargs == {"framerate": 12.0, "quality": 9}, (
        plotter.movie_kwargs
    )


def test_gif_export_options_reach_open_gif():
    """A GIF path forwards `export_options` (loop/palettesize/subrectangles) to `open_gif` beside `fps`."""
    plotter = _FakePlotter()
    _open_writer(
        plotter,
        "scene.gif",
        8.0,
        export_options={"loop": 1, "palettesize": 64, "subrectangles": True},
    )
    assert plotter.gif_kwargs == {
        "fps": 8.0,
        "loop": 1,
        "palettesize": 64,
        "subrectangles": True,
    }, plotter.gif_kwargs


def test_no_export_options_keeps_the_bare_writer_call():
    """Without `export_options` the writer gets only its frame-rate keyword, unchanged."""
    plotter = _FakePlotter()
    _open_writer(plotter, "scene.gif", 10.0)
    assert plotter.gif_kwargs == {"fps": 10.0}, plotter.gif_kwargs
