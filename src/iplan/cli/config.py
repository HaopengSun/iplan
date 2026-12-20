"""`iplan config show`: print the merged settings."""

import typer
import yaml

from iplan.cli.common import console, state

app = typer.Typer(no_args_is_help=True)


@app.command()
def show(ctx: typer.Context) -> None:
    """Print the settings a run will use, after merging defaults and config files."""
    s = state(ctx).settings
    data = s.model_dump(mode="json")
    data["resolved"] = {
        "cache_dir": str(s.cache_dir),
        "store_path": str(s.store_path),
        "logs_dir": str(s.logs_dir),
    }
    console.print(yaml.safe_dump(data, sort_keys=False, allow_unicode=True), end="")
