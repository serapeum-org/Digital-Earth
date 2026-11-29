"""Repo-root pytest configuration.

The only thing here is a guard that keeps the suite hermetic to the ``DIGITALEARTH_*`` environment variables the
package options read (#583). Because those variables seed ``base.options`` at import and on every
``_reset_options()``, a value exported in the developer's or CI runner's environment — exactly what the feature
invites people to do — would otherwise flow into tests and doctests that assert a registered default and turn
them spuriously red. Clearing them per item makes every test and ``--doctest-modules src`` run independent of the
ambient environment; the env-seeding tests set their own variable in-body after this fixture has cleared the
slate. Living at the repo root, it applies to ``tests/`` and to the ``src/`` doctests alike (``tests/conftest.py``
reaches only the former).
"""

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_digitalearth_env():
    """Clear every ``DIGITALEARTH_*`` variable for the duration of each test/doctest, then restore it.

    So a value exported in the ambient environment cannot leak into a test or doctest that reads the package
    options, and a test that sets one itself (the env-seeding cases) starts from a known-clean slate.
    """
    saved = {
        k: os.environ.pop(k) for k in list(os.environ) if k.startswith("DIGITALEARTH_")
    }
    try:
        yield
    finally:
        os.environ.update(saved)
