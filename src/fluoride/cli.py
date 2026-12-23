"""The ``fluoride`` command."""

import argparse
import logging
import os
import subprocess
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

from fluoride.artifacts import ArtifactStore
from fluoride.config import (
    FIGURE_GROUPS,
    OPTIMIZATION_METHODS,
    ProjectConfig,
)
from fluoride.exceptions import FluorideError, MissingArtifactError

DEFAULT_CONFIG = Path("config/default.yaml")
COMMANDS = {
    "clean": "clean the raw workbooks",
    "maps": "build the precipitation and Calcisols maps",
    "features": "add map values and targets",
    "train": "choose parameters and train the models",
    "evaluate": "score the models on the test rows",
    "plot": "draw the figures",
    "run": "all of the above, in order",
    "ui": "show the recorded runs in the browser",
}


OVERRIDES_HELP = (
    "Any setting of the config file can be changed for one run by adding "
    "section.key=value, for example: split.seed=7"
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fluoride", description="High fluoride in Indian groundwater."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in COMMANDS.items():
        command = commands.add_parser(
            name,
            help=description,
            description=description,
            epilog=OVERRIDES_HELP,
        )
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("-v", "--verbose", action="store_true")
        if name in ("train", "evaluate", "run"):
            command.add_argument("--model", help="work on this model only")
        if name in ("train", "evaluate", "plot", "run"):
            command.add_argument(
                "--ensemble", action=argparse.BooleanOptionalAction, default=None
            )
        if name in ("train", "run"):
            command.add_argument("--optimize", choices=OPTIMIZATION_METHODS)
        if name == "ui":
            command.add_argument("--port", type=int, default=5000)
        if name == "plot":
            command.add_argument("--group", choices=FIGURE_GROUPS)
    return parser


def _parse(argv: Sequence[str] | None) -> tuple[argparse.Namespace, list[str]]:
    """Split the command line into arguments and configuration overrides."""
    parser = _parser()
    args, rest = parser.parse_known_args(argv)
    unknown = [item for item in rest if item.startswith("-") or "=" not in item]
    if unknown:
        parser.error(f"unrecognized arguments: {' '.join(unknown)}")
    if getattr(args, "optimize", None) is not None:
        rest.append(f"optimization.method={args.optimize}")
    if getattr(args, "ensemble", None) is not None:
        rest.append(f"ensemble.enabled={str(args.ensemble).lower()}")
    return args, rest


def _show_runs(config: ProjectConfig, port: int) -> None:
    """Serve MLflow's web page to this computer until Ctrl+C."""
    from fluoride.tracking import NO_TELEMETRY, database_path, database_uri

    folder = config.tracking.folder
    if not database_path(folder).exists():
        raise MissingArtifactError(
            f"No runs are recorded in {folder}; run 'fluoride train' first"
        )
    print(f"Open http://127.0.0.1:{port} in your browser. Stop with Ctrl+C.")
    command = [sys.executable, "-m", "mlflow", "ui", "--host", "127.0.0.1"]
    command += ["--port", str(port), "--backend-store-uri", database_uri(folder)]
    try:
        code = subprocess.call(command, cwd=folder, env=os.environ | NO_TELEMETRY)
    except KeyboardInterrupt:
        return
    if code:
        raise FluorideError(
            f"The web page stopped; if port {port} is in use, try --port {port + 1}"
        )


def _run(args: argparse.Namespace, overrides: list[str]) -> None:
    config = ProjectConfig.load(args.config, overrides)
    if args.command == "ui":
        _show_runs(config, args.port)
        return
    # Imported here so that --help answers without loading the heavy libraries.
    from fluoride import pipeline
    from fluoride.models.builder import check_models

    check_models(config)
    store = ArtifactStore(config.paths.artifacts)
    only = getattr(args, "model", None)
    stages = {
        "clean": lambda: pipeline.CleanStage(config, store),
        "maps": lambda: pipeline.MapStage(config, store),
        "features": lambda: pipeline.FeatureStage(config, store),
        "train": lambda: pipeline.TrainStage(config, store, only),
        "evaluate": lambda: pipeline.EvaluateStage(config, store, only),
        "plot": lambda: pipeline.PlotStage(
            config, store, getattr(args, "group", None), only
        ),
    }
    names = list(stages) if args.command == "run" else [args.command]
    for name in names:
        stages[name]().run()


def main(argv: Sequence[str] | None = None) -> int:
    """Run one command.

    Returns:
        0 on success, 1 after printing an expected error as a single line.
    """
    args, overrides = _parse(argv)
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.WARNING,
        format="%(asctime)s %(message)s",
        datefmt="%H:%M:%S",
    )
    # AdaBoost as used in the report; scikit-learn is pinned to a version with it.
    warnings.filterwarnings("ignore", "The SAMME.R algorithm", FutureWarning)
    if not args.verbose:
        logging.getLogger("fluoride").setLevel(logging.INFO)
    try:
        _run(args, overrides)
    except FluorideError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    except PermissionError as error:
        print(
            f"error: cannot write {error.filename}; close it and try again",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
