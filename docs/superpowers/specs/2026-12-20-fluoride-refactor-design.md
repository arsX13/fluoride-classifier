# Fluoride Classifier: Refactor Design

Date: 2026-12-20. Status: approved 2026-12-20.

Decisions marked **[you]** were made by the project owner. Those marked
**[proposed]** are mine and open to correction.

## 1. Intent

Rebuild the final-project code (predicting whether Indian groundwater exceeds
1.5 mg/L fluoride) as a clean, object-oriented, PEP 8 package that runs from raw
data to figures, and fix the bugs that affect the data. I take the purpose to be
work that can be shown, rerun and extended.

**Goals**

- One installable package; each stage runs by its own command **[you]**.
- Object-oriented design throughout **[you]**.
- Data bugs fixed; models retrained; before/after comparison **[you]**.
- Every scientific value and run choice in one config file **[you]**.
- An ensemble of the three models, switchable on and off **[you]**.
- A choice of optimization method: random search or Optuna **[you]**.
- Figures for parameter effects and model comparison **[you]**.

**Non-goals**

- Model types beyond the three and their ensemble, or time-series models.
- A different train/test method. About 93% of old test rows came from wells also
  present in training. This is reported as a known limitation, not changed.
- Regression (predicting the fluoride amount).

**This fails if** the old code or results are modified, if rows disappear without
being counted, or if new scores are presented as comparable to the report's
without saying the dataset changed.

## 2. Constraints

- `Python Code and Data/` is read-only input. New code and outputs live in
  `fluoride-classifier/`, its own git repository **[proposed]**.
- Python 3.11, scikit-learn 1.5.2, TensorFlow 2.18.1 (Keras 3) **[proposed]**.
  scikit-learn must stay below 1.6: the AdaBoost variant in the report
  (`SAMME.R`) no longer exists after that. On the old data, its replacement
  misses 766 high-fluoride samples instead of 659.
- `dataprep` and `scikeras` are dropped; small classes replace them. Optuna is
  added.
- Style: PEP 8, 88 columns, Ruff (rules E, F, I, B, UP) and mypy, type hints,
  Google docstrings, specific exceptions, `logging` instead of `print`, no
  mutable defaults, no work at import time. Source: PEP 8 and the AppJet guide.
  The Medium article refused automated access and is not reflected here.

## 3. Approaches considered

| Approach | Trade-off |
|---|---|
| **A. Staged package (chosen) [you]** | Testable parts, rerun any stage; no cell-by-cell style |
| B. Package plus notebooks | Closest to Spyder; notebooks run out of order |
| C. Kedro or DVC | Best tracking; heavy for one dataset and three models |

## 4. Architecture

```text
fluoride-classifier/
  pyproject.toml   README.md   config/default.yaml
  src/fluoride/
    config.py       ProjectConfig and its frozen dataclass sections
    exceptions.py   FluorideError and subclasses
    data/           loader, coordinates, measurements, cleaning, features, splitting
    geo/            raster, rainfall, calcisols, boundaries
    models/         base, random_forest, adaboost, keras_classifier, neural_network,
                    ensemble, factory
    optimization/   objective, search_space, base, random_search, optuna_search
    evaluation/     evaluator, state_scorer, comparison
    plots/          base, exploration, maps, model_results
    pipeline.py     Stage and its subclasses
    cli.py
  tests/
  artifacts/        generated and git-ignored
```

### 4.1 Classes

| Class | Responsibility |
|---|---|
| `ProjectConfig` | Loads and validates YAML; resolves paths against the config file |
| `GroundwaterLoader` | Reads both Excel files and unifies column names |
| `CoordinateParser`, `MeasurementParser` | Turn one raw cell into a number or missing |
| `CleaningStep` (abstract) | `apply(frame) -> frame`; one subclass per rule |
| `DataCleaner` | Runs an ordered list of steps; returns data and a `CleaningReport` |
| `RasterMap` | One GeoTIFF: clip to a boundary, sample at points |
| `RainfallMaps`, `CalcisolsMap` | Build the yearly and soil maps from their sources |
| `IndiaBoundaries` | Country and state shapes; assigns points to states |
| `FeatureBuilder` | Adds target, rainfall and Calcisols columns |
| `DatasetSplitter` | Produces a `DataSplit` (train and test arrays, test index) |
| `FluorideClassifier` (abstract) | Shared `fit`, `predict`, `predict_proba`, `save`, `load` |
| `RandomForestModel`, `AdaBoostModel`, `NeuralNetworkModel` | Supply only their estimator |
| `KerasMlpClassifier` | Makes the Keras network behave as a scikit-learn estimator |
| `ModelFactory` | Maps `random_forest`, `adaboost`, `neural_network` to classes |
| `EnsembleModel` (abstract) | A `FluorideClassifier` built from the three models |
| `SoftVotingEnsemble`, `StackingEnsemble` | The two ways of combining them |
| `CompositeScore` | The weighted recall, accuracy and AUC score |
| `SearchSpace` | Parameter ranges from the config, shared by both methods |
| `Optimizer` (abstract) | `optimize(model, X, y) -> OptimizationResult` |
| `FixedParameters`, `RandomSearchOptimizer`, `OptunaOptimizer` | The three choices |
| `ModelEvaluator` | Produces an `EvaluationResult` (scores, confusion matrix) |
| `StateScorer` | Accuracy and recall per state |
| `BaselineComparison` | Writes the before/after table |
| `Plotter` (abstract) | Shared styling and saving; subclasses for each figure group |
| `Stage` (abstract) | `run()`; `CleanStage`, `MapStage`, `FeatureStage`, `TrainStage`, `EvaluateStage`, `PlotStage` |

Inheritance is used only where several classes share one interface: cleaning
steps, models, optimizers, plotters and stages. Everything else is composition, with
collaborators passed to the constructor so tests can substitute them. Stateless
one-line helpers may stay functions.

Each classifier wraps a scikit-learn `Pipeline` of `StandardScaler`, `PCA(7)` and
the estimator. A saved model therefore carries its own scaling. This also removes
the old `infra='tensor flow'` string checks.

### 4.2 Stages

| Command | Reads | Writes to `artifacts/` |
|---|---|---|
| `fluoride clean` | raw Excel | `data/clean.parquet`, `data/cleaning_report.csv` |
| `fluoride maps` | rainfall and Calcisols sources | `maps/*.tif` |
| `fluoride features` | clean data, maps | `data/features.parquet` |
| `fluoride train [--model NAME] [--optimize METHOD] [--ensemble]` | features | `models/NAME/model.joblib`, `results/NAME_trials.csv` |
| `fluoride evaluate [--model NAME]` | features, models | `results/*.json`, `results/comparison.csv` |
| `fluoride plot [--group NAME]` | features, models, results | `figures/*.png` |

`METHOD` is `none`, `random` or `optuna`; `--no-ensemble` turns the ensemble off.
Flags override the config file, and `--config PATH` selects another one.

`fluoride run` executes all stages. A stage whose input is missing raises
`MissingArtifactError` naming the command that creates it.

## 5. Data rules

Applied in this order. Counts were measured on the actual files and serve as
acceptance tests.

| Step | Rule | Rows left |
|---|---|---|
| Load | 66,065 + 85,197 rows; rename `LATITUD`, `LOGITUD` | 151,262 |
| Coordinates | Parse; keep latitude 6–38 and longitude 68–98 | 150,972 |
| pH | 0 < pH ≤ 14 | 139,255 |
| Site type | Remove `MONITORING` | 137,016 |
| Fluoride | 0 ≤ fluoride ≤ 40 | 135,802 |
| Missing | Remove rows with any empty remaining column | 113,884 |
| Year | Features need the previous year's rain, so 2000 is removed | 108,378 |

The old pipeline ended at 91,949 rows. Seven `SiO2`–`LR. No` columns are dropped
at loading, as the report states.

**Measurements**

- Text that is a valid number becomes that number (old code lost it).
- After trimming and ignoring case, `ND`, `BDL`, `nil`, `trace`, `traces`, `tr`,
  `<0.05` and `<0.02` become 0. "Nil" is new; the last two match the old code.
- Any other text, including other `<` and `>` values, is missing.
- Not-detected fluoride is kept as 0 **[you]**: 10,976 rows of the 113,884.

**Coordinates**

- Accept decimals and degree-minute-second text with any separator.
- Minutes above 60, or seconds above 60, make the value missing.
- A latitude between 144 and 912 is an Excel time error exactly 24 times too
  large; divide by 24. This recovers 707 Kerala and Tamil Nadu rows and agrees
  with the saved cleaned data.
- Round to 4 decimals, as before.

With these rules, all but one of the old modelling rows are reproduced. That row
has longitude `7315:10.8::`, which had been corrected by hand.

**Target:** 1 when fluoride > 1.5, otherwise 0. A second column uses > 1.0 for the
map comparing the WHO and Indian limits.

**Features:** `PH`, `EC`, `NITRATE`, `BICARBONATE`, `CA`,
`AVG_PRECIPITATION_LAST_YEAR`, `CALCISOLS_PROBABILITY`.

## 6. Maps

**Rainfall.** The supplied `Historical data 2000-2018_Old` folder holds only
2000–2018 overall averages, so it supports the overview maps but not the model
feature, which needs one map per year. Two possible sources:

1. Your old yearly averages, if you find the folder
   `world percipitation yearly average`.
2. **Chosen [you]:** WorldClim monthly maps (CRU-TS 4.09, 2.5 minutes): `prec_2000-2009.zip` and
   `prec_2010-2019.zip`, 2.32 GB each. Only India is kept after clipping.

The yearly value is the plain mean of 12 months. For 2004, the public maps
correlate 0.997 with the saved values, with a median difference of 1.8 mm. The
match is not exact, so all rows use the same edition rather than mixing old and
new values. Points on an empty coastal cell use the nearest valid cell within two
cells; otherwise the row is dropped and counted.

**Calcisols.** ISRIC SoilGrids `latest/data/wrb/Calcisols.vrt`. It matched the
saved value at 149 of 150 sampled wells. Only the India window is downloaded.
No-data (255) is treated like an empty rainfall cell.

**Coordinate system.** Everything uses WGS 84 (EPSG:4326). The old code labelled
the points EPSG:4243, an 1830s-ellipsoid system that the data does not use.

## 7. Models, optimization and ensemble

### 7.1 Base models

The default method is `optuna` **[you]**. With `none`, each model trains once with
the report's chosen settings.

| Model | Settings |
|---|---|
| Random Forest | 128 trees, min 256 samples per leaf, gini |
| AdaBoost | 512 trees of depth 4, learning rate 0.01, `SAMME.R` |
| Neural network | 3 layers of 32, 64, 96 units, batch norm, dropout 0.1, Adam 0.0001, batch 512, 300 epochs |

- Seed 42, 70/30 split.
- Layer size is `int(neurons * (i + 1) * growth)`, with 128 neurons and growth 0.25.
- Class weights are balanced and computed from training rows only. The old code
  used all rows.
- The network's learning curve uses 10% of the training rows. The old code used
  the test set **[proposed]**.
- The old gradient-boosting and ensemble functions never worked and are not
  reused. A new model needs one new subclass and one factory entry.

### 7.2 Combined score

    score = (1.6 * recall + 1.0 * accuracy + 1.0 * auc) / 3.6

The three weights are config values; 1.6 for recall **[you]**. This one score
picks the best parameters in both search methods and ranks the models.

### 7.3 Optimization

Grid search is removed **[you]**. The choice is `random` (scikit-learn
`RandomizedSearchCV`), `optuna`, or `none` **[you]**.

- Both methods search the same ranges and use the same score, so their results
  can be compared.
- Scores are cross-validation means on training rows only. The test set is used
  once, for the final report.
- Stratified folds: 5 for the tree models, 3 for the network, as before.
- Default trials per model: 30, and 20 for the network **[proposed]**.
- Every trial's parameters and scores are saved to `results/NAME_trials.csv`.

Default ranges, taken from the report's grids **[proposed]**:

| Model | Ranges |
|---|---|
| Random Forest | trees 128-1024, min samples per leaf 64-1024, gini or entropy |
| AdaBoost | trees 64-1024, learning rate 0.001-0.5 (log), depth 1-16 |
| Neural network | neurons 64/128/256, layers 1-8, growth 0.1/0.25, dropout 0.1-0.4, learning rate 0.00001-0.001 (log), batch 512/1024/2048/4096, epochs 100-500 |

### 7.4 Ensemble

It uses the best version of each of the three models, and `ensemble.enabled`
switches it on or off. It is on by default **[proposed]**.

| `ensemble.method` | How it combines |
|---|---|
| `soft_voting` (default) **[you]** | Weighted mean of the three probabilities; weights 1:1:1 |
| `stacking` **[you]** | Logistic regression on the three probabilities, learned from out-of-fold predictions on training rows |

Predictions use a 0.5 threshold, like the base models. The ensemble uses whichever of the three
models are enabled; fewer than two is a config error. Stacking uses 5 folds. The
comparison figure shows the models that were trained.

## 8. Evaluation

Accuracy, precision, recall, F1, ROC AUC, combined score and confusion matrix at
threshold 0.5. The ensemble is evaluated like any other model.
The baseline below was recomputed from your saved models on the old test set:

| Model | Accuracy | Precision | Recall | AUC | FP / FN |
|---|---|---|---|---|---|
| Random Forest | 0.795 | 0.260 | 0.733 | 0.839 | 5011 / 641 |
| AdaBoost | 0.800 | 0.264 | 0.726 | 0.841 | 4860 / 659 |
| Neural network | 0.785 | 0.257 | 0.773 | 0.853 | 5381 / 544 |

`comparison.csv` puts new scores beside these and states that the rows differ.

A regression test trains the two tree models on the old saved CSV and expects
accuracy and recall within 0.01 of this table. It shows that score changes come
from the data, not from the refactor.

Per-state scores use all rows, as in the report's Figure 21, and the figure says
so. A state without high-fluoride samples has no recall value instead of 0.

## 9. Figures

- **Exploration:** top-10 correlations, all parameters, box plots by parameter,
  year and state, pair plot, PCA variance.
- **Maps:** high fluoride by year, 1.5 against 1.0 mg/L, fluoride over rainfall,
  fluoride over Calcisols.
- **Models:** ROC, confusion matrix, learning curve, training history, per-state
  accuracy and recall for all three models.
- **Parameter effects:** one figure per model, one panel per searched parameter,
  showing recall, accuracy, AUC and combined score of every trial. It needs
  `random` or `optuna`; with `none` it is skipped with a message.
- **Model comparison:** one grouped bar chart of test-set recall, accuracy, AUC
  and combined score for the best Random Forest, AdaBoost and neural network,
  ordered by combined score.
- **Ensemble:** when enabled, a second panel beside the comparison, on the same
  axis, with the same four scores for the ensemble.

Figures are drawn without a window and saved as files.

## 10. Configuration

`config/default.yaml` is the only place to change a run. Its sections are
`paths`, `cleaning`, `features`, `split`, `models` (each with `enabled`, `params`
and `search_space`), `optimization` (method, trials, folds, score weights),
`ensemble` (enabled, method, weights) and `figures` (groups to draw).

Each option is commented. A misspelled key or an invalid value stops the run with
a message naming it, before any work starts.

## 11. Errors and tests

`FluorideError` is the base for `ConfigError`, `DataFormatError`,
`MissingArtifactError`, `RasterError` and `DownloadError`. The command line shows
these as one-line messages; unexpected errors keep their traceback.

Tests use small synthetic tables and rasters and need no network. The row counts
in section 5 and the regression test in section 8 run on the real files and are
marked `slow`.

## 12. Left to the builder

Module-internal helpers, figure layout details, log wording, and exact test data.
