# Fluoride classifier

Predicts whether a groundwater sample in India is above **1.5 mg/L fluoride**
(the WHO guideline) from seven inputs: pH, electrical conductivity, nitrate,
bicarbonate, calcium, last year's precipitation and the probability of
Calcisols soil. It trains a Random Forest, AdaBoost and a neural network, and
can combine them into an ensemble.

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

The first `fluoride maps` downloads about 4.6 GB from WorldClim and reads the
India part of the SoilGrids map. Both are kept, so it happens once.

Options:

- `--optimize optuna|random|none` (train, run): how parameters are chosen.
- `--no-ensemble` / `--ensemble` (train, evaluate, plot, run).
- `--model random_forest|adaboost|neural_network` (train, evaluate, run).
- `--group exploration|maps|models|trials|comparison` (plot).
- `--config PATH`: another configuration file. `-v`: more detail.

A quick first run with the report's parameters and no search:

```powershell
fluoride run --optimize none
```

## Choosing the optimization method

- `optuna` (default): learns from earlier trials what to try next. Every trial
  is saved as soon as it finishes.
- `random`: random search with the same ranges and score. Its trials are saved
  only when the whole search ends.
- `none`: no search; uses `models.<name>.params`.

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
| `models` | Per model: on/off, folds, trials, parameters, search ranges |
| `optimization` | Method and score weights |
| `ensemble` | On/off, `soft_voting` or `stacking`, weights |
| `figures` | Which figure groups to draw |

A misspelled section or key, or an out-of-range setting, stops the program before
it starts, naming it. Model parameter values themselves are checked only when
that model is trained.

After changing data, cleaning, features, the split or the ensemble settings, run
`fluoride train` again; `evaluate` and `plot` refuse outdated models. Maps are
rebuilt when their source changes.

To use your own yearly precipitation maps instead of downloading, set
`paths.rainfall_dir` to a folder of files named `<year>...tif`, one or more per
year from 2000 to 2018.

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
- "Not detected" fluoride is counted as 0.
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
