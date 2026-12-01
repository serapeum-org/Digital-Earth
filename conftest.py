"""Repo-root pytest configuration.

The only thing here is a guard that keeps the suite hermetic to the ``DIGITALEARTH_*`` environment variables the
package options read (#583). Those variables seed ``base.options`` at import — which happens at collection, before
any fixture runs — and on every ``_reset_options()``, so a value exported in the developer's or CI runner's
environment (exactly what the feature invites) is already in the live option store by the time a test runs.
Clearing ``os.environ`` alone would not undo that stale seed, so the fixture also calls ``_reset_options()`` after
clearing (reseeding the store from the now-empty env) and again after restoring, leaving both the environment and
the store as it found them. A test or doctest that asserts a registered default is then independent of the ambient
environment; the env-seeding tests set their own variable in-body after this fixture has cleared the slate.

It reaches ``tests/`` but **not** the ``src/`` doctests that ``--doctest-modules`` collects (a repo-root conftest
fixture does not apply to them), so the two default-asserting ``options.py`` doctests are made hermetic in-place
instead (they set the value before reading it).
"""

import os

import pytest


@pytest.fixture(autouse=True)
def _isolate_digitalearth_env():
    """Clear every ``DIGITALEARTH_*`` variable for the duration of each test/doctest, then restore it.

    So a value exported in the ambient environment cannot leak into a test or doctest that reads the package
    options, and a test that sets one itself (the env-seeding cases) starts from a known-clean slate.
    """
    # Reseed the option store too, not just the environment: base.options is seeded at import (collection),
    # which happens before this fixture runs, so a value exported in the ambient env is already in the live
    # store. Clearing os.environ alone would leave that stale seed in place (review R2-M1).
    from digitalearth.base.options import _reset_options

    saved = {
        k: os.environ.pop(k) for k in list(os.environ) if k.startswith("DIGITALEARTH_")
    }
    _reset_options()
    try:
        yield
    finally:
        os.environ.update(saved)
        _reset_options()
