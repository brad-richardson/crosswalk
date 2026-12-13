# SPDX-License-Identifier: MIT
"""The one numba decorator every compiled function in the engine uses.

numba's disk cache is **off by default**. Platforms such as Overture's Spark jobs have no
writable place for it, and numba with ``cache=True`` and nowhere to write fails on import
(``cannot cache function ...: no locator available``) or, for a package imported from a zip,
on the first call. Without the cache each Python process compiles the functions on first use
(engine README, "Deploying on Spark workers").

Set ``CROSSWALK_ENGINE_NUMBA_CACHE=1`` to cache compiled code on disk, for local development
and CI. Even then a missing or read-only cache folder is never an error: the engine warns once
and compiles in memory. Caching changes no result.
"""

import os
import tempfile
import warnings
from collections.abc import Callable
from functools import cache
from typing import Any

from numba import njit as _numba_njit

CACHE_ENV = "CROSSWALK_ENGINE_NUMBA_CACHE"


def cache_requested() -> bool:
    """Whether ``CROSSWALK_ENGINE_NUMBA_CACHE`` asks for the disk cache (``1``, ``true``, ``yes``)."""
    return os.environ.get(CACHE_ENV, "").strip().lower() in {"1", "true", "yes"}


def njit(function: Callable | None = None, **options: Any) -> Any:
    """``numba.njit`` with the disk cache set by ``CROSSWALK_ENGINE_NUMBA_CACHE``.

    Use it bare (``@njit``) or with numba options (``@njit(fastmath=False)``); ``cache``
    isn't one of them.
    """
    if "cache" in options:
        raise TypeError(
            "the engine sets numba's cache itself (CROSSWALK_ENGINE_NUMBA_CACHE)"
        )

    def decorate(func: Callable) -> Any:
        use_cache = cache_requested() and _cache_usable(func.__code__.co_filename)
        return _numba_njit(cache=use_cache, **options)(func)

    return decorate if function is None else decorate(function)


@cache
def _cache_usable(module_file: str) -> bool:
    """Whether numba can write a cache for this module; warns once per module if not.

    numba writes to ``NUMBA_CACHE_DIR``, else next to the code, else to the user's cache
    folder. For a module imported from a zip it uses only the user's cache folder.
    """
    from numba.core import config
    from numba.misc.appdirs import AppDirs

    if config.CACHE_LOCATOR_CLASSES:  # the deployment chose its own locators
        return True
    user_dir = AppDirs(appname="numba", appauthor=False).user_cache_dir
    if os.path.exists(module_file):
        in_tree = os.path.join(os.path.dirname(module_file), "__pycache__")
        places = [p for p in (config.CACHE_DIR, in_tree, user_dir) if p]
    else:  # imported from a zip: numba ignores NUMBA_CACHE_DIR
        places = [user_dir]
    if any(_writable(place) for place in places):
        return True
    warnings.warn(
        f"{CACHE_ENV} is set but numba can write none of {places}: compiling "
        f"{os.path.basename(module_file)} in memory instead",
        RuntimeWarning,
        stacklevel=3,
    )
    return False


def _writable(folder: str) -> bool:
    """Whether a file can be created in ``folder`` (created if missing), as numba checks it."""
    try:
        os.makedirs(folder, exist_ok=True)
        tempfile.TemporaryFile(dir=folder).close()
    except OSError:
        return False
    return True
