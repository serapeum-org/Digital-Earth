"""The `pyramids.plot_backends` entry points as `pyproject.toml` declares them, for the tests of that seam.

pyramids discovers a plot backend from the **installed** metadata, which is a copy of the declaration made
when the package was installed. A test that reads the installed copy checks the environment it runs in; a
test that reads the declaration checks the source tree, and so sees a name the moment it is declared. These
helpers hold the second reading once, and turn it into the registry pyramids would build from it. Not a test
module itself (no `test_` names) and engine-free: loading an entry point imports only
`digitalearth.pyramids_backend`, which imports no drawing stack.
"""

import tomllib
from collections.abc import Callable
from importlib.metadata import EntryPoint
from pathlib import Path
from typing import Any

#: The group pyramids resolves a `plot(backend=…)` name through.
GROUP = "pyramids.plot_backends"

#: The project file the entry points are declared in: two levels up from this folder.
PYPROJECT = Path(__file__).resolve().parents[2] / "pyproject.toml"


def declared_plot_backends() -> dict[str, str]:
    """Read the declared entry points of :data:`GROUP`.

    Returns:
        Each backend name against the `module:attr` it is declared as.
    """
    project = tomllib.loads(PYPROJECT.read_text(encoding="utf-8"))["project"]
    return dict(project["entry-points"][GROUP])


def registry_from_declaration() -> dict[str, Callable[..., Any]]:
    """Load every declared entry point, the way pyramids' discovery loads an installed one.

    Returns:
        Each backend name against its render callable: what `pyramids.base._plot_backends` holds after
        discovery in an environment whose installed metadata matches the declaration.
    """
    return {
        name: EntryPoint(name=name, value=target, group=GROUP).load()
        for name, target in declared_plot_backends().items()
    }
