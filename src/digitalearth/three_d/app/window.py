"""WindowMixin — a desktop window that leaves Python free to go on changing the scene."""

from typing import TYPE_CHECKING, Any, Self

if TYPE_CHECKING:  # pragma: no cover - resolved by the type checker, never at runtime
    from digitalearth.three_d.core.base import Scene3DBase as _MixinBase
else:  # at runtime the mixin stays a plain class, so the composed MRO is unchanged
    _MixinBase = object

__all__ = ["WindowMixin"]


class WindowMixin(_MixinBase):
    """Adds :meth:`window` to a :class:`~digitalearth.three_d.scene3d.Scene3D`."""

    def window(self, **kwargs: Any) -> Self:
        """Open the scene in a desktop window that does not wait to be closed.

        :meth:`~digitalearth.three_d.core.base.Scene3DBase.show` stops Python until its window is closed. This returns
        at once, and whatever is added to the scene or changed on it afterwards shows in the window. It needs the `qt`
        extra (`pip install digitalearth[qt]`).

        In IPython and Jupyter on a desktop the window stays alive by itself. A script has to hand over to it at its
        end, with `scene.plotter.app.exec()`.

        Args:
            **kwargs: Forwarded to `pyvistaqt.BackgroundPlotter`, such as `window_size` and `title`.

        Returns:
            This scene, whose plotter is now the window.

        Raises:
            ImportError: when the `qt` extra is not installed.
        """
        background = _require_pyvistaqt()
        old = self._plotter
        camera = None if old is None else self.camera
        settings = {**self._plotter_settings, **kwargs}
        # A window that is not on the screen is no window.
        settings.pop("off_screen", None)
        if settings.get("theme") is None:
            from digitalearth.three_d.core.base import house_theme

            settings["theme"] = house_theme()
        settings = {
            name: value for name, value in settings.items() if value is not None
        }
        self.plotter = background(**settings)
        self._renderer.draw_again()
        if old is not None and camera is not None:
            self.camera = camera
            old.close()
        self.plotter.render()
        return self


def _require_pyvistaqt() -> Any:
    """Return the class of the window.

    Raises:
        ImportError: saying what to install.
    """
    try:
        from pyvistaqt import BackgroundPlotter
    except ImportError as error:
        raise ImportError(
            "Scene3D.window() needs a Qt window toolkit; install the qt extra: pip install digitalearth[qt]"
        ) from error
    return BackgroundPlotter
