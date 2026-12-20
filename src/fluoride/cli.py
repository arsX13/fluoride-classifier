"""The ``fluoride`` command."""

import argparse
import logging
import os
import sys
import warnings
from collections.abc import Sequence
from pathlib import Path

from fluoride.artifacts import ArtifactStore
from fluoride.config import (
    FIGURE_GROUPS,
    MODEL_PARAMS,
    OPTIMIZATION_METHODS,
    ProjectConfig,
)
from fluoride.exceptions import FluorideError

DEFAULT_CONFIG = Path("config/default.yaml")
COMMANDS = {
    "clean": "clean the raw workbooks",
    "maps": "build the precipitation and Calcisols maps",
    "features": "add map values and targets",
    "train": "choose parameters and train the models",
    "evaluate": "score the models on the test rows",
    "plot": "draw the figures",
    "run": "all of the above, in order",
}


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="fluoride", description="High fluoride in Indian groundwater."
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, description in COMMANDS.items():
        command = commands.add_parser(name, help=description, description=description)
        command.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        command.add_argument("-v", "--verbose", action="store_true")
        if name in ("train", "evaluate", "run"):
            command.add_argument("--model", choices=sorted(MODEL_PARAMS))
        if name in ("train", "evaluate", "plot", "run"):
            command.add_argument(
                "--ensemble", action=argparse.BooleanOptionalAction, default=None
            )
        if name in ("train", "run"):
            command.add_argument("--optimize", choices=OPTIMIZATION_METHODS)
        if name == "plot":
            command.add_argument("--group", choices=FIGURE_GROUPS)
    return parser


def _run(args: argparse.Namespace) -> None:
    # Imported here so that --help answers without loading the heavy libraries.
    from fluoride import pipeline

    config = ProjectConfig.load(args.config).with_overrides(
        method=getattr(args, "optimize", None),
        ensemble=getattr(args, "ensemble", None),
    )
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
    args = _parser().parse_args(argv)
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
        _run(args)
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
