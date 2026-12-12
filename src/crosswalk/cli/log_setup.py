"""Log level for the ``crosswalk`` command line.

loguru logs everything from DEBUG up by default. The CLI shows INFO and above,
and ``--verbose`` brings DEBUG back. ``LOGURU_LEVEL`` still sets the default
level when it's set.
"""

import contextlib
import os
import sys

from loguru import logger

# loguru's own stderr handler, which it adds at import.
_LOGURU_DEFAULT_HANDLER_ID = 0
_cli_handler_id: int | None = None


def configure_logging(verbose: bool = False) -> str:
    """Send log records to stderr at INFO (or DEBUG when ``verbose``).

    Replaces loguru's default stderr handler and any handler an earlier call
    added. Handlers added by other code (the factory's per-dataset log files,
    test sinks) are left alone.

    Returns:
        The level now in use.
    """
    global _cli_handler_id

    level = "DEBUG" if verbose else os.environ.get("LOGURU_LEVEL", "INFO")
    for handler_id in (_LOGURU_DEFAULT_HANDLER_ID, _cli_handler_id):
        if handler_id is None:
            continue
        with contextlib.suppress(ValueError):  # already removed
            logger.remove(handler_id)
    _cli_handler_id = logger.add(_write_stderr, level=level, colorize=_stderr_is_tty())
    return level


def _stderr():
    # The process's own stderr, as loguru's default handler uses: not a stream a
    # test runner swaps in for one command and closes after it (click's
    # CliRunner does that to sys.stderr).
    return sys.__stderr__ or sys.stderr


def _write_stderr(message: str) -> None:
    _stderr().write(message)


def _stderr_is_tty() -> bool:
    try:
        return _stderr().isatty()
    except (AttributeError, ValueError):
        return False
