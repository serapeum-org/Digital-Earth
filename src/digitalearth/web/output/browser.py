"""Drive a browser nobody sees, from a script and from a notebook alike."""

import asyncio
from collections.abc import Callable, Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

__all__ = ["drive"]

Result = TypeVar("Result")


def drive(work: Callable[[], Coroutine[Any, Any, Result]]) -> Result:
    """Run `work` to its end, in a thread and an event loop of its own.

    In a notebook an event loop runs already, and a second one cannot run in the same thread. On Windows it is also of
    a kind that cannot start another program, which a browser is, so the kind that can is asked for by name.

    Args:
        work: What to run; called without arguments, it returns the coroutine.

    Returns:
        What the coroutine returns. What it raises is raised here.

    Examples:
        - It works where a loop is running, as in a cell of a notebook:
            ```python
            >>> import asyncio
            >>> from digitalearth.web.output.browser import drive
            >>> async def picture():
            ...     return "map.png"
            >>> async def cell():
            ...     return drive(picture)
            >>> asyncio.run(cell())
            'map.png'

            ```
    """

    def run() -> Result:
        """Run it in this thread."""
        starts_programs = getattr(asyncio, "ProactorEventLoop", None)
        with asyncio.Runner(loop_factory=starts_programs) as runner:
            return runner.run(work())

    with ThreadPoolExecutor(max_workers=1) as own:
        return own.submit(run).result()
