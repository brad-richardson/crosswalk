"""CLI package for the road network conflation pipeline."""

from dotenv import load_dotenv

load_dotenv()

import typer

from .agent import agent_app
from .analyze import analyze_app
from .blocking_recall import register_blocking_recall_commands
from .classify import class_app
from .data import data_app
from .factory import factory_app
from .log_setup import configure_logging
from .main import register_commands
from .snapshot import snapshot_app

# Create the main app
app = typer.Typer(
    name="crosswalk",
    help="Road network conflation pipeline - link local roads to Overture GERS",
    no_args_is_help=True,
)


@app.callback()
def _main(
    verbose: bool = typer.Option(
        False,
        "--verbose",
        help="Show DEBUG log messages (the default is INFO and above).",
    ),
) -> None:
    """Road network conflation pipeline - link local roads to Overture GERS."""
    configure_logging(verbose=verbose)


# Register top-level commands (match, train, eval, backfill, ui, version)
register_commands(app)
register_blocking_recall_commands(app)

# Add command groups
app.add_typer(data_app, name="data")
app.add_typer(analyze_app, name="analyze")
app.add_typer(class_app, name="class")
app.add_typer(agent_app, name="agent")
app.add_typer(factory_app, name="factory")
app.add_typer(snapshot_app, name="snapshot")


__all__ = ["app"]
