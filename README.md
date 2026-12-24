# Fluoride classifier

Predicts whether a groundwater sample in India is above **1.5 mg/L fluoride**
(the WHO guideline) from seven inputs: pH, electrical conductivity, nitrate,
bicarbonate, calcium, last year's precipitation and the probability of
Calcisols soil. It trains a Random Forest, AdaBoost and a neural network, and
can combine them into an ensemble.

By Arseni Riabkov.

![Wells with high fluoride in India, above the WHO guideline and above the Indian standard](docs/images/high_fluoride_map.png)

## Results

Trained on 75,815 samples from 2001 to 2018 and tested on another 32,493. Only 8% of
all samples are above the limit, so the models are tuned to miss as few of them as
possible (recall), at the cost of false alarms (precision).

| Model | Recall | Precision | Accuracy | AUC |
|---|---|---|---|---|
| Random Forest | 0.738 | 0.242 | 0.796 | 0.844 |
| AdaBoost | 0.735 | 0.241 | 0.796 | 0.843 |
| Neural network | 0.746 | 0.249 | 0.801 | 0.856 |
| Ensemble | 0.748 | 0.249 | 0.802 | 0.854 |

![Recall, accuracy, AUC and combined score of each model](docs/images/model_comparison.png)

The ensemble finds about three of every four high-fluoride samples, and about one in
four of its warnings is right. That makes it useful for choosing which wells to test
first, not for declaring water safe. Most wells in the test set also have samples in
the training set, so expect lower scores for new wells; see
[Known limitations](#known-limitations).

These are the settings of the original report, without a parameter search. An
[improved network](#a-better-neural-network) reaches a recall of 0.780.

**Data:** groundwater samples of India's Central Ground Water Board, precipitation from
[WorldClim](https://www.worldclim.org) and soil maps from
[SoilGrids](https://soilgrids.org) (ISRIC). The groundwater workbooks are not part of
this repository, and the program needs them to run.

## Setup

Python 3.11. From this folder:

```powershell
conda create -y -n fluoride --override-channels -c conda-forge python=3.11 pip
```

```powershell
conda activate fluoride
```

```powershell
pip install -e ".[dev]"
```

The raw data is read from `../Python Code and Data/` and is never changed.

## Commands

Run them from this folder.

| Command | What it does | Writes to `artifacts/` |
|---|---|---|
| `fluoride clean` | Cleans the two raw workbooks | `data/clean.parquet`, `data/cleaning_report.csv` |
| `fluoride maps` | Builds yearly precipitation maps and the Calcisols map | `maps/`, `downloads/` |
| `fluoride features` | Adds map values and targets | `data/features.parquet`, `data/feature_report.csv` |
| `fluoride train` | Searches parameters, trains, builds the ensemble | `models/`, `results/*_trials.csv` |
| `fluoride evaluate` | Scores the models on the test rows | `results/*.json`, `results/comparison.csv` |
| `fluoride plot` | Draws the figures | `figures/` |
| `fluoride run` | All of the above | |
| `fluoride ui` | Shows the recorded runs in the browser | |

The first `fluoride maps` downloads about 4.6 GB from WorldClim and reads the
India part of the SoilGrids map. Both are kept, so it happens once.

Options:

- `--optimize optuna|random|none` (train, run): how parameters are chosen.
- `--no-ensemble` / `--ensemble` (train, evaluate, plot, run).
- `--model NAME` (train, evaluate, run): only this model of the config file.
- `--group exploration|maps|models|trials|comparison` (plot).
- `--config PATH`: another configuration file. `-v`: more detail.
- `section.key=value`: any setting of the config file, for this run only, such as
  `fluoride train split.seed=7 models.adaboost.trials=10`.

A quick first run with the report's parameters and no search:

```powershell
fluoride run --optimize none
```

## Choosing the optimization method

- `optuna` (default): learns from earlier trials what to try next. Every trial
  is saved as soon as it finishes.
- `random`: random search with the same ranges and score. Its trials are saved
  only when the whole search ends.
- `none`: no search; uses `models.<name>.estimator` as it is.

Both searches rank parameters by cross-validation on the training rows only:

    score = (1.6 x recall + 1.0 x accuracy + 1.0 x AUC) / 3.6

A full search takes hours, mostly for the neural network and AdaBoost. Lower
`models.<name>.trials` for a shorter one.

## Configuration

Everything that changes a run is in `config/default.yaml`, with comments:

| Section | Contents |
|---|---|
| `paths` | Input files, output folder, map sources |
| `cleaning` | Value limits, "not detected" words, excluded site types |
| `features` | Input columns, fluoride thresholds, first year |
| `split` | Test share, random seed, PCA components |
| `models` | Per model: on/off, folds, trials, input scaling, estimator, search ranges |
| `optimization` | Method and score weights |
| `ensemble` | On/off, `soft_voting` or `stacking`, weights |
| `figures` | Which figure groups to draw |
| `tracking` | MLflow recording: on/off, experiment name, folder |

A misspelled section or key, an out-of-range setting, or a model that cannot be
built stops the program before it starts, naming the setting. The values of model
parameters (such as `criterion: ginny`) are checked only when that model is trained.

The file is read with [Hydra](https://hydra.cc), so a second file can hold only what
differs. For example, `config/quick.yaml`, used with `--config config/quick.yaml`:

```yaml
defaults: [default, _self_]
optimization: {method: none}
```

### A better neural network

`config/improved_network.yaml` switches on two options for the neural network:

- `scaling: quantile` evens out skewed measurements. Any model can use it; without
  this setting, a model uses `standard`.
- `learning_rate_schedule: cosine` starts with a higher learning rate that falls to 0,
  so 100 epochs are enough instead of 300.

Trained without a search, the network's combined test score rises from 0.792 to 0.805
(recall 0.746 to 0.780, accuracy 0.801 to 0.787, AUC 0.856 to 0.861). The options are
off in `config/default.yaml`, which keeps the report's settings. Use the same config
for every step:

```
fluoride train --config config/improved_network.yaml
fluoride evaluate --config config/improved_network.yaml
```

### Adding or swapping a model

`_target_` names the class to create; the other keys are its arguments. Any
scikit-learn classifier with `predict_proba` works, without writing Python. Add this
under `models:`, and give it a weight under `ensemble.weights` or switch the
ensemble off:

```yaml
  extra_trees:
    enabled: true
    cv_folds: 5
    trials: 30
    search_jobs: 4
    estimator:
      _target_: sklearn.ensemble.ExtraTreesClassifier
      n_estimators: 256
      class_weight: balanced
      random_state: ${split.seed}
    search_space:
      min_samples_leaf: {type: int, low: 16, high: 512, log: true}
```

`_target_` can name any Python class or function, so only use config files you trust.

After changing data, cleaning, features, the split, a model's `_target_` or
`scaling`, or the ensemble settings, run `fluoride train` again; `evaluate` and `plot` refuse outdated models. Maps are
rebuilt when their source changes.

To use your own yearly precipitation maps instead of downloading, set
`paths.rainfall_dir` to a folder of files named `<year>...tif`, one or more per
year from 2000 to 2018.

## Browsing the runs

Every `fluoride train` is recorded with [MLflow](https://mlflow.org) in `tracking/`.
`fluoride evaluate` and `fluoride plot` add to the same run. To look at them:

```powershell
fluoride ui
```

Then open the link it prints, which leads to the list of runs. If you start from
MLflow's own home page instead, choose "Model training" at the top left. The page is
visible only on this computer, and MLflow's usage reporting is switched off.

Each training is one main run with a run inside it for every model and the ensemble:

- Main run: the configuration, row counts, comparison table and general figures.
- Model runs: parameters, test scores, search trials (`trial_*`), training history
  (`epoch_*`), the saved model and its figures.

`tracking/` is only a record: the program itself works with `artifacts/`, and goes on
if recording fails. Each training adds copies of its models, so delete the folder when
you no longer need the old runs. Use `tracking.enabled=false` to record nothing.

## Figures

- `exploration/`: correlations, parameters against fluoride, box plots, pair
  plot, PCA variance.
- `maps/`: high-fluoride samples by year, 1.5 against 1.0 mg/L, over
  precipitation and over Calcisols.
- `models/`: ROC, confusion matrix, learning curve, training history and
  per-state scores for each model.
- `trials/`: every searched parameter against recall, accuracy, AUC and the
  combined score.
- `comparison/`: the best model of each type, with the ensemble beside them.

## Differences from the original report

`results/comparison.csv` puts the new scores beside the report's. **They are not
directly comparable, because the data changed:**

- Numbers stored as text are now read (about 4,000 rows were lost before).
- "Nil" now counts as not detected.
- 707 latitudes in Kerala and Tamil Nadu that Excel had turned into times are
  recovered.
- Precipitation and Calcisols come from the current public editions, which are
  close to but not identical with the files used before.

On the report's own final table, the new code reproduces the Random Forest and
AdaBoost accuracy and recall within 0.01 (`pytest -m slow`).

## Known limitations

- The train/test split is random by sample, so most wells in the test set also
  have samples in the training set. Scores for wells never seen before would
  likely be lower.
- "Not detected" ("ND" and similar) is counted as 0 in every measurement, as in the
  report. About 70% of the rows after 2000 have one outside fluoride, and some of
  them probably mean "not measured".
- The final network holds out 10% of the training rows to draw its training
  curve; the tree models use all of them.
- `fluoride plot` retrains every model several times for the learning curves,
  which is slow for the network. Use `--group` to draw only what you need.
- Per-state figures use all rows, including the ones used for training.
- AdaBoost uses the `SAMME.R` variant of the report, which needs scikit-learn
  older than 1.6.

## Development

```powershell
pytest -m "not slow"
```

```powershell
pytest -m slow
```

```powershell
ruff check .
```

```powershell
mypy src
```
