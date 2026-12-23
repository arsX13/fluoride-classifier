# Hydra Models and MLflow Tracking: Design

Date: 2026-12-23. Status: approved 2026-12-23. Extends the 2026-12-20 design.

## Intent

Choose and configure models in YAML alone, and keep a browsable record of runs.

## Configuration (Hydra)

- `ProjectConfig.load(path, overrides)` composes the file with Hydra's Compose
  API, so `${split.seed}`, `defaults:` lists and `key=value` overrides work. The
  strict key and value checks stay, and relative paths still start at the file.
- The `fluoride` commands stay. Overrides follow them:
  `fluoride train split.seed=7`. The existing flags are turned into overrides.
- `models.<name>.estimator` replaces `params`: a `_target_` and its arguments,
  nested where objects are nested. `instantiate` builds it. `factory.py` and the
  class per model go away; `PipelineClassifier` takes a ready estimator.
- Search names are scikit-learn names: `estimator__max_depth` for AdaBoost.
- Every enabled model is built once at the start of every command, so a wrong
  class or argument stops the program before any long work.
- Not used: `@hydra.main` (it would replace the commands and create an output
  folder per run) and Hydra's Optuna sweeper (the search runs inside training).

## Tracking (MLflow)

- `tracking:` section: `enabled`, `experiment`, `folder`. The folder holds
  `mlflow.db` (SQLite) and `files/`, next to `artifacts/`.
- `train` starts one main run with a child run per model and the ensemble.
  Their ids are kept in `results/mlflow_runs.json`, so `evaluate` and `plot`
  add to the same runs. After `train --model x`, the other models keep the
  child runs in which they were trained.
- Main run: configuration, comparison table, general figures. Child run:
  parameters, every search trial, training history, saved model, test scores,
  the model's figures.
- `artifacts/` stays the source of truth. Any MLflow error is logged once,
  recording stops, and the command goes on.
- `fluoride ui` opens the local web page. It listens on this computer only, and
  MLflow's usage reporting is switched off.

## Approaches considered

| Choice | Picked | Instead of |
|---|---|---|
| Command line | Keep the commands, add overrides | `@hydra.main` |
| Runs | One main run, child per model | One flat run per model |
| Storage | SQLite file | Folder of files; separate server |
| Role | Record only | Replacing `artifacts/` |
