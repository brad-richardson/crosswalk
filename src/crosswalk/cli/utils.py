"""Shared utilities for CLI commands."""

from rich.console import Console

# Shared console instance
console = Console()


def exit_if_excluded(datasets, *, include_holdout: bool = False, why: str = "") -> None:
    """Exit 1 if any of ``datasets`` is one this command may not read.

    The reserved datasets always, the current holdout unless ``include_holdout``
    (``crosswalk.evaluation.holdout.refuse_excluded``). ``why`` ends the message.
    """
    import typer

    from ..evaluation.holdout import refuse_excluded

    try:
        refuse_excluded(list(datasets), include_holdout=include_holdout)
    except ValueError as exc:
        console.print(f"[red]{exc}{' ' + why if why else ''}[/red]")
        raise typer.Exit(1) from exc


def holdout_warning_or_exit() -> str:
    """The ``--include-holdout`` warning; exit 1 when there is no current holdout.

    ``crosswalk.evaluation.holdout.holdout_warning`` refuses the flag while
    ``HOLDOUT_REGIONS`` is empty (since 2026-12-11), so the flag never looks as if it
    brought back the datasets reserved for the next holdout.
    """
    import typer

    from ..evaluation.holdout import holdout_warning

    try:
        return holdout_warning()
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(1) from exc
