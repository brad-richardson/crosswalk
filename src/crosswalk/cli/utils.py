"""Shared utilities for CLI commands."""

from rich.console import Console

# Shared console instance
console = Console()


def exit_if_excluded(datasets, *, include_holdout: bool = False, why: str = "") -> None:
    """Exit 1 if any of ``datasets`` is one this command may not read.

    The reserved datasets always, the feature-study holdout unless ``include_holdout``
    (``crosswalk.evaluation.holdout.refuse_excluded``). ``why`` ends the message.
    """
    import typer

    from ..evaluation.holdout import refuse_excluded

    try:
        refuse_excluded(list(datasets), include_holdout=include_holdout)
    except ValueError as exc:
        console.print(f"[red]{exc}{' ' + why if why else ''}[/red]")
        raise typer.Exit(1) from exc
