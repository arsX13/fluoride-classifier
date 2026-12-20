# Fluoride Classifier Refactor Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Rebuild the fluoride final project as an object-oriented, configurable, staged Python package with fixed data cleaning, an ensemble, and Optuna or random-search optimization.

**Architecture:** A `src/fluoride` package of small classes with constructor injection. Six `Stage` subclasses read and write files under `artifacts/`, driven by one YAML config and a CLI.

**Tech Stack:** Python 3.11, pandas, scikit-learn 1.5.2, TensorFlow/Keras 3, Optuna, rasterio, geopandas, matplotlib, seaborn, pytest, Ruff, mypy.

**Spec:** `docs/superpowers/specs/2026-12-20-fluoride-refactor-design.md`. Read it with this plan.

## Global Constraints

- All paths below are relative to the project root, `fluoride-classifier/`.
- `../Python Code and Data/` is read-only. Never write, move or delete anything in it.
- Exact pins: `numpy==1.26.4 pandas==2.2.3 scikit-learn==1.5.2 scipy==1.14.1 tensorflow==2.18.1 keras==3.16.0 optuna==5.1.0 geopandas==1.1.4 rasterio==1.4.4 pyarrow==26.0.1 python-calamine==0.11.0 pyyaml==6.0.5 matplotlib==3.11.2 seaborn==0.13.2 joblib==1.6.0`; dev: `pytest==9.2.0 ruff==0.17.8 mypy==2.5.0`. No `dataprep`, no `scikeras`.
- PEP 8, line length 88, Ruff rules `E,F,I,B,UP`, type hints on all functions, Google docstrings on public classes and methods.
- `logging`, never `print` (except CLI error output). No mutable defaults, no work at import time, no `os.chdir`.
- Matplotlib backend is `Agg`; no `plt.show()`; every figure is closed after saving.
- Seed 42 everywhere. Target threshold `FLUORIDE > 1.5`.
- Library APIs: check current docs (Context7) before first use of Optuna, Keras 3, rasterio.
- Before each commit: `pytest -m "not slow"`, `ruff check .`, `ruff format --check .`, `mypy src` all pass.
- Commit messages end with `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`.

## Review Focus

1. A raw Excel file is absent or open in Excel: one-line error naming the path, not a traceback (Task 4).
2. A raw file lacks an expected column: error listing the missing columns, never a silent all-empty column (Task 4).
3. A 2.3 GB rainfall download stops halfway: the partial file is never used as complete (Task 5).
4. The config's feature list changes after training: `evaluate` refuses the old model instead of scoring wrong columns (Task 7).
5. A long search is interrupted: finished trials are already on disk (Task 9).

## File map

| Path (under `src/fluoride/`) | Contents |
|---|---|
| `exceptions.py`, `config.py`, `artifacts.py` | Errors, config dataclasses, output file locations |
| `data/{coordinates,measurements,loader,cleaning,features,splitting}.py` | Raw data to model-ready arrays |
| `geo/{raster,rainfall,calcisols,boundaries,download}.py` | Maps and shapes |
| `models/{base,random_forest,adaboost,keras_classifier,neural_network,ensemble,factory}.py` | Classifiers |
| `optimization/{objective,search_space,base,random_search,optuna_search}.py` | Parameter search |
| `evaluation/{evaluator,state_scorer,comparison}.py` | Scores |
| `plots/{base,exploration,maps,model_results,trials,comparison}.py` | Figures |
| `pipeline.py`, `cli.py` | Stages and command line |

---

### Task 1: Project scaffold and environment

**Files:** Create `pyproject.toml`, `.gitignore`, `src/fluoride/__init__.py`, `src/fluoride/exceptions.py`, `tests/test_exceptions.py`, and an empty `__init__.py` in each subpackage of the file map.

**Interfaces — Produces:** `FluorideError(Exception)`; subclasses `ConfigError`, `DataFormatError`, `MissingArtifactError`, `RasterError`, `DownloadError`. Console script `fluoride = "fluoride.cli:main"`.

- [ ] **Step 1:** `git init`; write `pyproject.toml` (src layout, the pins above, `dev` extra, `[tool.ruff] line-length = 88`, pytest marker `slow`, mypy `disallow_untyped_defs = true`, `ignore_missing_imports = true`); `.gitignore` lists `artifacts/`, `__pycache__/`, `*.egg-info/`.
- [ ] **Step 2:** `conda create -y -n fluoride python=3.11`, then `conda run -n fluoride pip install -e ".[dev]"`. Expected: installs without resolver errors. All later commands run in this environment.
- [ ] **Step 3: Failing test**

```python
@pytest.mark.parametrize("cls", [ConfigError, DataFormatError, MissingArtifactError,
                                 RasterError, DownloadError])
def test_errors_share_a_base(cls):
    assert issubclass(cls, FluorideError)
```

- [ ] **Step 4:** Implement, run `pytest -q` (PASS), commit `chore: scaffold fluoride package`.

### Task 2: Configuration

**Files:** Create `config/default.yaml`, `src/fluoride/config.py`, `src/fluoride/artifacts.py`, `tests/test_config.py`.

**Interfaces — Produces:**
- `ProjectConfig.load(path: Path) -> ProjectConfig`; frozen dataclass attributes `paths, cleaning, features, split, models, optimization, ensemble, figures`, named as the YAML keys. `models: dict[str, ModelConfig]` with `enabled, params, search_space, search_jobs, cv_folds, trials`.
- `ProjectConfig.with_overrides(method: str | None = None, ensemble: bool | None = None) -> ProjectConfig`
- `ArtifactStore(root: Path)` with `clean_data`, `cleaning_report`, `features`, `map(name: str)`, `downloads`, `model(name)`, `trials(name)`, `result(name)`, `comparison`, `figure(group, name)` returning `Path` (parents created); `require(path: Path, command: str) -> Path` raising `MissingArtifactError("... run 'fluoride <command>' first")`.

- [ ] **Step 1:** Write `config/default.yaml` with this content, each section preceded by a comment explaining its options:

```yaml
paths:
  raw_files:
    - "../../Python Code and Data/Data/GWQ_2000-2009 coord corrected.xlsx"
    - "../../Python Code and Data/Data/GWQ_2010-2018 coord corrected.xlsx"
  country_shape: "../../Python Code and Data/Data/IndiaShapeFiles/India_Country_Boundary.shp"
  state_shape: "../../Python Code and Data/Data/IndiaShapeFiles/India_State_Boundary.shp"
  legacy_csv: "../../Python Code and Data/Data/DataCleaning/Data_After_Adding_Categorical_and_Map_Data .csv"
  artifacts: "../artifacts"
  rainfall_url: "https://geodata.ucdavis.edu/climate/worldclim/2_1/hist/cts4.09/wc2.1_cruts4.09_2.5m_prec_{decade}.zip"
  rainfall_dir: null   # folder of yearly maps named <year>_*.tif, instead of downloading
  calcisols_url: "https://files.isric.org/soilgrids/latest/data/wrb/Calcisols.vrt"
cleaning:
  drop_columns: [SiO2, PO4, TDS, Turbidity, "%Na", Arsenic, "LR. No"]
  rename_columns: {LATITUD: LATITUDE, LOGITUD: LONGITUDE}
  zero_tokens: [nd, bdl, nil, trace, traces, tr, "<0.05", "<0.02"]
  latitude_range: [6, 38]
  longitude_range: [68, 98]
  ph_max: 14
  fluoride_range: [0, 40]
  excluded_site_types: [MONITORING]
features:
  columns: [PH, EC, NITRATE, BICARBONATE, CA, AVG_PRECIPITATION_LAST_YEAR, CALCISOLS_PROBABILITY]
  target_threshold: 1.5
  secondary_threshold: 1.0
  first_year: 2001
  nearest_cells: 2
split: {test_size: 0.3, seed: 42, pca_components: 7}
models:
  random_forest:
    enabled: true
    cv_folds: 5
    trials: 30
    search_jobs: 4
    params: {n_estimators: 128, min_samples_leaf: 256, criterion: gini}
    search_space:
      n_estimators: {type: int, low: 128, high: 1024, log: true}
      min_samples_leaf: {type: int, low: 64, high: 1024, log: true}
      criterion: {type: categorical, choices: [gini, entropy]}
  adaboost:
    enabled: true
    cv_folds: 5
    trials: 30
    search_jobs: 5
    params: {n_estimators: 512, max_depth: 4, learning_rate: 0.01, algorithm: SAMME.R}
    search_space:
      n_estimators: {type: int, low: 64, high: 1024, log: true}
      learning_rate: {type: float, low: 0.001, high: 0.5, log: true}
      max_depth: {type: int, low: 1, high: 16}
  neural_network:
    enabled: true
    cv_folds: 3
    trials: 20
    search_jobs: 1
    params: {neurons: 128, layers: 3, growth: 0.25, dropout: 0.1, learning_rate: 0.0001,
             batch_size: 512, epochs: 300, history_fraction: 0.1}
    search_space:
      neurons: {type: categorical, choices: [64, 128, 256]}
      layers: {type: int, low: 1, high: 8}
      growth: {type: categorical, choices: [0.1, 0.25]}
      dropout: {type: float, low: 0.1, high: 0.4}
      learning_rate: {type: float, low: 0.00001, high: 0.001, log: true}
      batch_size: {type: categorical, choices: [512, 1024, 2048, 4096]}
      epochs: {type: int, low: 100, high: 500}
optimization:
  method: optuna          # optuna | random | none
  weights: {recall: 1.6, accuracy: 1.0, auc: 1.0}
ensemble:
  enabled: true
  method: soft_voting     # soft_voting | stacking
  weights: {random_forest: 1, adaboost: 1, neural_network: 1}
  stacking_folds: 5
figures:
  groups: [exploration, maps, models, trials, comparison]
```

Relative paths resolve against the config file's folder, so `../../` reaches the repository's parent from `config/`.

- [ ] **Step 2: Failing tests** (`cfg_dict` fixture = parsed default YAML; `load(d)` writes it to `tmp_path` and loads):

```python
def test_default_loads():
    cfg = ProjectConfig.load(Path("config/default.yaml"))
    assert cfg.optimization.method == "optuna"
    assert cfg.optimization.weights.recall == 1.6
    assert cfg.paths.raw_files[0].name == "GWQ_2000-2009 coord corrected.xlsx"
    assert cfg.paths.raw_files[0].exists()

@pytest.mark.parametrize("mutate, word", [
    (lambda d: d["optimization"].update(metod="x"), "metod"),
    (lambda d: d["optimization"].update(method="grid"), "grid"),
    (lambda d: d["split"].update(test_size=1.5), "test_size"),
    (lambda d: d["features"].update(columns=[]), "columns"),
    (lambda d: d["models"]["adaboost"].update(trials=0), "trials"),
    (lambda d: d["models"]["random_forest"]["search_space"]["n_estimators"].update(low=9999), "low"),
    (lambda d: (d["models"]["adaboost"].update(enabled=False),
                d["models"]["neural_network"].update(enabled=False)), "ensemble"),
])
def test_bad_config_names_the_problem(load, cfg_dict, mutate, word):
    mutate(cfg_dict)
    with pytest.raises(ConfigError, match=word):
        load(cfg_dict)

def test_overrides(load, cfg_dict):
    cfg = load(cfg_dict).with_overrides(method="random", ensemble=False)
    assert (cfg.optimization.method, cfg.ensemble.enabled) == ("random", False)

def test_require_names_the_command(tmp_path):
    with pytest.raises(MissingArtifactError, match="fluoride clean"):
        ArtifactStore(tmp_path).require(tmp_path / "x", "clean")
```

- [ ] **Step 3:** Implement. One strict helper builds each dataclass and rejects unknown or missing keys.
- [ ] **Step 4:** Tests PASS; commit `feat: add strict project config`.

### Task 3: Cell parsers

**Files:** Create `data/coordinates.py`, `data/measurements.py`, `tests/data/test_parsers.py`.

**Interfaces — Produces:** `CoordinateParser(low: float, high: float, fix_time_format: bool = False).parse(value: object) -> float` (NaN when invalid, rounded to 4 decimals); `MeasurementParser(zero_tokens: Sequence[str]).parse(value: object) -> float`.

- [ ] **Step 1: Failing tests** (`LAT = CoordinateParser(6, 38, True)`, `LON = CoordinateParser(68, 98)`):

```python
@pytest.mark.parametrize("parser, raw, expected", [
    (LAT, 13.230833333, 13.2308),
    (LAT, "12°30'14\" N", 12.5039),
    (LAT, "26˚ 30' 36''", 26.51),
    (LAT, "22:41:30.0::", 22.6917),
    (LAT, "22:41’60.0", 22.7),
    (LAT, " 23.5°", 23.5),
    (LAT, 227.80008, 9.4917),     # Excel time value, 24x too large
    (LON, "73:35’60.0", 73.6),
])
def test_coordinate(parser, raw, expected):
    assert parser.parse(raw) == pytest.approx(expected, abs=1e-4)

@pytest.mark.parametrize("parser, raw", [
    (LON, 7414), (LON, "7315:10.8::"), (LON, "91°52'72\""), (LON, None),
    (LAT, 45.0), (LAT, "n/a"), (LON, 227.8),
])
def test_bad_coordinate(parser, raw):
    assert math.isnan(parser.parse(raw))

@pytest.mark.parametrize("raw, expected", [
    ("ND", 0.0), ("ND ", 0.0), ("BDl", 0.0), ("Nil", 0.0), ("traces", 0.0),
    ("<0.05", 0.0), ("0.1", 0.1), (" 12 ", 12.0), (7, 7.0),
])
def test_measurement(raw, expected):
    assert MEAS.parse(raw) == expected

@pytest.mark.parametrize("raw", [" ", "-", "<0.2", ">0.20", "leakage", "45..3", None])
def test_missing_measurement(raw):
    assert math.isnan(MEAS.parse(raw))
```

- [ ] **Step 2:** Run, expect import failure. **Step 3:** Implement. Coordinates: extract `\d+(\.\d+)?` groups; accept 1–3; minute/second parts may equal 60 but not exceed it; combine as `d + m/60 + s/3600`; if `fix_time_format` and `144 <= v <= 912`, divide by 24; then apply range.
- [ ] **Step 4:** PASS; commit `feat: add coordinate and measurement parsers`.

### Task 4: Loading and cleaning

**Files:** Create `data/loader.py`, `data/cleaning.py`, `tests/data/test_loader.py`, `tests/data/test_cleaning.py`, `tests/test_real_data.py`.

**Interfaces — Consumes:** Task 2 config, Task 3 parsers.
**Produces:**
- `GroundwaterLoader(files: Sequence[Path], renames: dict[str, str], drop: Sequence[str]).load() -> pd.DataFrame` (engine `calamine`; renames applied per file before concatenating).
- `CleaningStep` (ABC): `name: str`, `apply(frame) -> frame`. Subclasses `ParseCoordinates`, `ParseMeasurements` (columns `PH` through `RSC`), `FilterPh`, `FilterSiteType`, `FilterFluoride`, `DropMissing`.
- `CleaningReport(rows: list[tuple[str, int]])` with `to_frame()`.
- `DataCleaner(steps: Sequence[CleaningStep]).clean(frame) -> tuple[pd.DataFrame, CleaningReport]`; `DataCleaner.from_config(cfg: CleaningConfig) -> DataCleaner`.

Required columns: `SITE_ID, SITE_TYPE, STATE_NAME, year, LATITUDE, LONGITUDE, PH, EC, TH, TOT_ALKALINITY, CA, MG, NA, K, FE, CARBONATE, BICARBONATE, CHLORIDE, SULPHATE, NITRATE, FLUORIDE, SAR, RSC`.

- [ ] **Step 1: Failing tests.** Loader, using small xlsx files in `tmp_path`:

```python
def test_load_unifies_columns(two_files):          # second file uses LATITUD/LOGITUD
    frame = loader(two_files).load()
    assert len(frame) == 2 and frame.LATITUDE.notna().all() and "SiO2" not in frame

def test_missing_file_names_path(tmp_path):
    with pytest.raises(DataFormatError, match="nope.xlsx"):
        loader([tmp_path / "nope.xlsx"]).load()

def test_locked_file_names_path(two_files, monkeypatch):
    def locked(*a, **k): raise PermissionError("locked")
    monkeypatch.setattr(pd, "read_excel", locked)
    with pytest.raises(DataFormatError, match="close it"):
        loader(two_files).load()

def test_missing_column_is_listed(file_without_ph):
    with pytest.raises(DataFormatError, match="PH"):
        loader([file_without_ph]).load()
```

Cleaner, with a synthetic frame of one good row plus one bad row per rule:

```python
def test_each_rule_removes_its_row(dirty_frame, cleaning_cfg):
    clean, report = DataCleaner.from_config(cleaning_cfg).clean(dirty_frame)
    assert [n for _, n in report.rows] == [6, 5, 5, 4, 3, 2, 1]
    assert clean.FLUORIDE.dtype == float

def test_not_detected_fluoride_is_kept(dirty_frame_with_nd, cleaning_cfg):
    clean, _ = DataCleaner.from_config(cleaning_cfg).clean(dirty_frame_with_nd)
    assert clean.FLUORIDE.tolist() == [0.0]
```

The report's steps are, in order: `load, coordinates, measurements, ph, site_type, fluoride, missing`.

Real data, marked `slow`:

```python
def test_real_row_counts():
    clean, report = run_real_cleaning()
    counts = dict(report.rows)
    assert counts["load"] == 151262
    assert counts["coordinates"] == 150972
    assert counts["ph"] == 139255
    assert counts["site_type"] == 137016
    assert counts["fluoride"] == 135802
    assert counts["missing"] == 113884
    assert (clean.year > 2000).sum() == 108378
    assert (clean.FLUORIDE == 0).sum() == 10976
```

- [ ] **Step 2:** Run, expect failures. **Step 3:** Implement. **Step 4:** `pytest tests/data -q` and `pytest tests/test_real_data.py -m slow -q` PASS. If a real count differs, find the rule that differs; do not edit the expected number.
- [ ] **Step 5:** Commit `feat: add data loading and cleaning`.

### Task 5: Rainfall and Calcisols maps

**Files:** Create `geo/raster.py`, `geo/download.py`, `geo/rainfall.py`, `geo/calcisols.py`, `tests/geo/test_maps.py`.

**Interfaces — Produces:**
- `INDIA_BOUNDS = (68.0, 6.0, 98.0, 38.0)`
- `RasterMap(data: np.ndarray, transform: Affine)` (float, NaN = no data); `RasterMap.read(source: str | Path, bounds=None)`; `.write(path)`; `.sample(lon: np.ndarray, lat: np.ndarray, nearest_cells: int = 0) -> np.ndarray`; `RasterMap.mean(maps) -> RasterMap`.
- `Downloader().fetch(url: str, target: Path) -> Path`
- `RainfallMaps(url_template, rainfall_dir: Path | None, store, downloader).build(years: range) -> dict[int, Path]`
- `CalcisolsMap(url: str, store).build() -> Path`

- [ ] **Step 1: Failing tests** on synthetic 1-degree grids written to `tmp_path`:

```python
def test_sample_and_nearest():
    m = RasterMap(np.array([[1.0, np.nan], [3.0, 4.0]]), from_origin(70, 22, 1, 1))
    lon, lat = np.array([70.5, 71.6, 90.0]), np.array([21.5, 21.2, 21.5])
    assert np.isnan(m.sample(lon, lat)[1])
    assert m.sample(lon, lat, nearest_cells=1)[1] == 4.0   # nearest valid centre
    assert np.isnan(m.sample(lon, lat, nearest_cells=1)[2])  # outside the map

def test_mean_of_months(maps_2_and_4):
    assert RasterMap.mean(maps_2_and_4).data[0, 0] == 3.0

def test_rainfall_year_is_mean_of_12(tmp_path, fake_zip_url):
    paths = rainfall(fake_zip_url).build(range(2004, 2005))
    assert RasterMap.read(paths[2004]).data[0, 0] == pytest.approx(6.5)  # months 1..12

def test_partial_download_is_not_used(tmp_path, short_response):
    target = tmp_path / "a.zip"
    with pytest.raises(DownloadError):
        Downloader().fetch("http://x/a.zip", target)   # Content-Length 100, sends 40
    assert not target.exists()

def test_calcisols_255_is_missing(calcisols_tif):
    assert np.isnan(RasterMap.read(calcisols_tif).data[0, 0])
```

- [ ] **Step 2:** Run, expect failures. **Step 3:** Implement. Download with `urllib.request` to `target + ".part"`, compare size with `Content-Length`, then rename; reuse an existing complete target. Monthly members end `_{year}-{month:02d}.tif` in the decade zip (`2000-2009`, `2010-2019`); read them with `zipfile` and `rasterio.MemoryFile`, windowed to `INDIA_BOUNDS`. With `rainfall_dir` set, read `<year>*.tif` from it and download nothing. Calcisols reads the window from `/vsicurl/<url>` and writes `maps/calcisols.tif`. Existing outputs are reused.
- [ ] **Step 4:** PASS; commit `feat: add rainfall and calcisols maps`.

### Task 6: Boundaries, features and splitting

**Files:** Create `geo/boundaries.py`, `data/features.py`, `data/splitting.py`, `tests/data/test_features.py`, `tests/geo/test_boundaries.py`.

**Interfaces — Consumes:** Task 5 `RasterMap`.
**Produces:**
- `IndiaBoundaries(country: Path, states: Path)` with `country: GeoDataFrame`, `states: GeoDataFrame` (EPSG:4326, dissolved by `State_Name`), `inside(frame) -> pd.DataFrame`, `assign_states(frame) -> pd.Series` (NaN outside).
- `FeatureBuilder(cfg: FeaturesConfig, rainfall: dict[int, Path], calcisols: Path).build(clean) -> tuple[pd.DataFrame, dict[str, int]]`: keeps `year >= first_year`; adds `AVG_PRECIPITATION_LAST_YEAR` (map of `year - 1`), `CALCISOLS_PROBABILITY`, `FLUORIDE_OVER_LIMIT`, `FLUORIDE_OVER_LIMIT_1`; the dict counts rows dropped per reason.
- `DataSplit(X_train, X_test, y_train, y_test: np.ndarray, test_index: pd.Index, feature_names: tuple[str, ...])`
- `DatasetSplitter(columns, test_size, seed).split(frame) -> DataSplit`

- [ ] **Step 1: Failing tests:**

```python
def test_features_use_previous_year(builder, clean_two_years):
    frame, dropped = builder.build(clean_two_years)    # 2000 row and 2002 row
    assert frame.AVG_PRECIPITATION_LAST_YEAR.tolist() == [RAIN_2001]
    assert dropped == {"before_first_year": 1, "no_rainfall": 0, "no_calcisols": 0}

def test_target_is_strictly_above(builder, rows_at_1_5_and_1_51):
    frame, _ = builder.build(rows_at_1_5_and_1_51)
    assert frame.FLUORIDE_OVER_LIMIT.tolist() == [0, 1]

def test_split_is_reproducible(frame_100):
    a, b = SPLITTER.split(frame_100), SPLITTER.split(frame_100)
    assert len(a.X_test) == 30 and a.test_index.equals(b.test_index)

def test_assign_states(square_shapes):
    states = square_shapes.assign_states(pd.DataFrame(
        {"LONGITUDE": [70.5, 10.0], "LATITUDE": [20.5, 10.0]}))
    assert states.iloc[0] == "A" and pd.isna(states.iloc[1])
```

- [ ] **Step 2–4:** Run (fail), implement, run (PASS). Commit `feat: add features, splitting and boundaries`.

### Task 7: Classifier base, tree models and evaluation

**Files:** Create `models/base.py`, `random_forest.py`, `adaboost.py`, `factory.py`, `evaluation/evaluator.py`, `tests/models/test_tree_models.py`.

**Interfaces — Produces:**
- `FluorideClassifier(ABC)`: `__init__(params: Mapping[str, Any], pca_components: int, seed: int)`; abstract `name: str`, `build_estimator() -> BaseEstimator`, `param_path(param: str) -> str`; concrete `pipeline: Pipeline` (steps `scale`, `pca`, `model`), `fit(X, y, feature_names: Sequence[str])`, `predict(X) -> np.ndarray` (0/1 at 0.5), `predict_proba(X) -> np.ndarray` (1-D, class 1), `with_params(params) -> Self`, `save(path)`, `FluorideClassifier.load(path, expected_features)`.
- `RandomForestModel` (`class_weight="balanced"`, `n_jobs=-1`), `AdaBoostModel` (balanced depth-limited tree; passes `algorithm`; `param_path("max_depth") == "model__estimator__max_depth"`).
- `ModelFactory.create(name: str, params, pca_components: int, seed: int) -> FluorideClassifier`
- `EvaluationResult(name, accuracy, precision, recall, f1, auc: float, confusion: list[list[int]], score: float | None = None)` with `to_dict()`
- `ModelEvaluator(score: Callable[[float, float, float], float] | None = None).evaluate(model, X, y) -> EvaluationResult`

- [ ] **Step 1: Failing tests** (`toy` = 400 separable rows, 7 features, 10% positive):

```python
@pytest.mark.parametrize("name, params", [
    ("random_forest", {"n_estimators": 20, "min_samples_leaf": 2, "criterion": "gini"}),
    ("adaboost", {"n_estimators": 20, "max_depth": 2, "learning_rate": 0.1,
                  "algorithm": "SAMME.R"}),
])
def test_fit_save_load(tmp_path, toy, name, params):
    model = ModelFactory.create(name, params, 7, 42).fit(*toy, FEATURES)
    model.save(tmp_path / "m.joblib")
    loaded = FluorideClassifier.load(tmp_path / "m.joblib", FEATURES)
    assert np.allclose(loaded.predict_proba(toy[0]), model.predict_proba(toy[0]))

def test_load_refuses_other_features(saved_model):
    with pytest.raises(MissingArtifactError, match="train"):
        FluorideClassifier.load(saved_model, ["PH", "EC"])

def test_unknown_model():
    with pytest.raises(ConfigError, match="svm"):
        ModelFactory.create("svm", {}, 7, 42)

def test_evaluate_confusion(stub_model):        # predicts [0, 1, 1, 0]
    r = ModelEvaluator().evaluate(stub_model, X4, np.array([0, 1, 0, 1]))
    assert r.confusion == [[1, 1], [1, 1]] and r.recall == 0.5
```

- [ ] **Step 2–4:** Run (fail), implement, run (PASS). Commit `feat: add tree classifiers and evaluator`.

### Task 8: Neural network

**Files:** Create `models/keras_classifier.py`, `models/neural_network.py`, `tests/models/test_neural_network.py`; modify `models/factory.py`.

**Interfaces — Produces:**
- `KerasMlpClassifier(ClassifierMixin, BaseEstimator)` with constructor parameters `neurons=128, layers=3, growth=0.25, dropout=0.1, learning_rate=1e-4, batch_size=512, epochs=300, history_fraction=0.0, seed=42`; `fit`, `predict`, `predict_proba -> (n, 2)`, `classes_`, `model_`, `history_: dict[str, list[float]]`; `layer_sizes() -> list[int]`.
- `NeuralNetworkModel(FluorideClassifier)`, `name = "neural_network"`; `history` property.

Network: per layer `Dense(units, relu, GlorotNormal)`, `BatchNormalization`, `Dropout`; output `Dense(1, sigmoid, uniform)`; Adam; binary cross-entropy; balanced class weights from the `y` passed to `fit`. When `history_fraction > 0`, that stratified share is held out as `validation_data`, so `history_` has `val_loss` and `val_accuracy`.

- [ ] **Step 1: Failing tests:**

```python
def test_layer_sizes():
    assert KerasMlpClassifier().layer_sizes() == [32, 64, 96]

def test_learns_and_reports_history(toy):
    m = KerasMlpClassifier(neurons=32, layers=1, growth=1.0, epochs=30,
                           batch_size=64, learning_rate=0.01, history_fraction=0.1)
    m.fit(*toy)
    assert m.predict_proba(toy[0]).shape == (len(toy[0]), 2)
    assert balanced_accuracy_score(toy[1], m.predict(toy[0])) > 0.9
    assert len(m.history_["val_loss"]) == 30

def test_clone_and_save(tmp_path, toy):
    model = ModelFactory.create("neural_network", SMALL, 7, 42).fit(*toy, FEATURES)
    clone(model.pipeline)
    model.save(tmp_path / "n.joblib")
    loaded = FluorideClassifier.load(tmp_path / "n.joblib", FEATURES)
    assert np.allclose(loaded.predict_proba(toy[0]), model.predict_proba(toy[0]), atol=1e-6)
```

- [ ] **Step 2–4:** Run (fail), implement (import TensorFlow lazily inside methods; `keras.utils.set_random_seed(seed)` in `fit`), run (PASS). Commit `feat: add neural network classifier`.

### Task 9: Optimization

**Files:** Create `optimization/objective.py`, `search_space.py`, `base.py`, `random_search.py`, `optuna_search.py`, `tests/optimization/test_optimizers.py`.

**Interfaces — Consumes:** `FluorideClassifier.pipeline`, `.param_path`, `.with_params`.
**Produces:**
- `CompositeScore(recall=1.6, accuracy=1.0, auc=1.0)`; `__call__(recall, accuracy, auc) -> float`.
- `SearchSpace.from_config(spec: dict)`; `.suggest(trial) -> dict`; `.distributions() -> dict` (bare names; values accepted by `RandomizedSearchCV`).
- `OptimizationResult(best_params: dict, trials: pd.DataFrame)`; trial columns: one per parameter, then `recall, accuracy, auc, score`.
- `Optimizer(ABC).optimize(model, space, X, y, trials_path: Path) -> OptimizationResult`; subclasses `FixedParameters()`, `RandomSearchOptimizer(score, n_trials, folds, jobs, seed)`, `OptunaOptimizer(score, n_trials, folds, jobs, seed)`.
- `create_optimizer(method: str, score, model_cfg, seed) -> Optimizer`

`best_params` are the config `params` updated with the winning values (so `algorithm` and `history_fraction` survive). Search fits set `history_fraction=0`.

- [ ] **Step 1: Failing tests:**

```python
def test_score():
    assert CompositeScore()(0.5, 1.0, 1.0) == pytest.approx((0.8 + 2.0) / 3.6)

@pytest.mark.parametrize("method", ["random", "optuna"])
def test_search(tmp_path, toy, rf_model, space, method):
    res = create_optimizer(method, CompositeScore(), CFG_3_TRIALS, 42).optimize(
        rf_model, space, *toy, tmp_path / "t.csv")
    assert len(res.trials) == 3
    assert set(space.names) <= set(res.trials.columns)
    best = res.trials.loc[res.trials.score.idxmax()]
    assert res.best_params["n_estimators"] == best.n_estimators
    assert len(pd.read_csv(tmp_path / "t.csv")) == 3

def test_none_keeps_config_params(tmp_path, toy, rf_model, space):
    res = FixedParameters().optimize(rf_model, space, *toy, tmp_path / "t.csv")
    assert res.best_params == rf_model.params and res.trials.empty

def test_interrupted_optuna_keeps_finished_trials(tmp_path, toy, rf_model, space,
                                                  fail_on_third_fit):
    with pytest.raises(KeyboardInterrupt):
        optuna_opt.optimize(rf_model, space, *toy, tmp_path / "t.csv")
    assert len(pd.read_csv(tmp_path / "t.csv")) == 2

def test_search_never_sees_test_rows(spy_model, split):
    optuna_opt.optimize(spy_model, space, split.X_train, split.y_train, path)
    assert spy_model.max_rows_seen <= len(split.X_train)
```

- [ ] **Step 2: Run** (fail). **Step 3:** Implement. Both use `StratifiedKFold(folds, shuffle=True, random_state=seed)` and scoring `{"recall": "recall", "accuracy": "accuracy", "auc": "roc_auc"}`. Random: `RandomizedSearchCV(refit=<callable returning argmax composite of mean_test_*>)`; write trials CSV after the search, and state in the log that only Optuna saves per trial. Optuna: `create_study(direction="maximize", sampler=TPESampler(seed=seed))`, `cross_validate` in the objective, metrics in `trial.set_user_attr`, and a callback that rewrites the CSV after every trial. `LogInt` in `search_space.py` provides `rvs(random_state=None, size=None)` for log-scaled integers.
- [ ] **Step 4:** PASS; commit `feat: add random search and optuna optimization`.

### Task 10: Ensembles

**Files:** Create `models/ensemble.py`, `tests/models/test_ensemble.py`.

**Interfaces — Produces:** `EnsembleModel(FluorideClassifier, ABC)`, `name = "ensemble"`, `__init__(members: Sequence[FluorideClassifier], seed: int)`; `SoftVotingEnsemble(members, weights: Mapping[str, float], seed)`; `StackingEnsemble(members, folds: int, seed)`; `create_ensemble(cfg: EnsembleConfig, members, seed) -> EnsembleModel`. Same `fit/predict/predict_proba/save/load` as the base.

Soft voting's `fit` only records feature names; members arrive fitted. Stacking wraps sklearn `StackingClassifier` over the members' pipelines (unfitted clones), `LogisticRegression`, `StratifiedKFold(folds)`, `stack_method="predict_proba"`.

- [ ] **Step 1: Failing tests:**

```python
def test_soft_voting_is_weighted_mean(stubs):          # probabilities 0.2, 0.8
    e = SoftVotingEnsemble(stubs, {"a": 3, "b": 1}, 42)
    assert e.predict_proba(X1)[0] == pytest.approx(0.35)

def test_stacking_beats_chance_and_round_trips(tmp_path, toy, two_tree_models):
    e = StackingEnsemble(two_tree_models, 3, 42).fit(*toy, FEATURES)
    assert roc_auc_score(toy[1], e.predict_proba(toy[0])) > 0.9
    e.save(tmp_path / "e.joblib")
    FluorideClassifier.load(tmp_path / "e.joblib", FEATURES)

def test_one_member_is_rejected(stubs):
    with pytest.raises(ConfigError, match="two"):
        SoftVotingEnsemble(stubs[:1], {"a": 1}, 42)
```

- [ ] **Step 2–4:** Run (fail), implement, run (PASS). Commit `feat: add soft voting and stacking ensembles`.

### Task 11: State scores, baseline comparison, regression test

**Files:** Create `evaluation/state_scorer.py`, `evaluation/comparison.py`, `tests/evaluation/test_state_and_comparison.py`, `tests/test_regression.py`.

**Interfaces — Produces:**
- `StateScorer().score(states: pd.Series, y_true, y_pred) -> pd.DataFrame` indexed by state, columns `accuracy, recall, samples`.
- `LEGACY_BASELINE: dict[str, EvaluationResult]` (the spec section 8 table).
- `BaselineComparison(baseline=LEGACY_BASELINE).table(results: Sequence[EvaluationResult]) -> pd.DataFrame` with columns `model, run` (`report` or `new`), `accuracy, precision, recall, auc, false_positives, false_negatives, note`; `note = "different rows from the report"` on new rows.

- [ ] **Step 1: Failing tests:**

```python
def test_state_without_positives_has_no_recall():
    t = StateScorer().score(pd.Series(["A", "A", "B"]), [0, 0, 1], [0, 1, 1])
    assert t.loc["A", "accuracy"] == 0.5 and pd.isna(t.loc["A", "recall"])
    assert t.loc["B", "recall"] == 1.0

def test_comparison_has_both_runs(result_rf):
    t = BaselineComparison().table([result_rf])
    assert set(t[t.model == "random_forest"].run) == {"report", "new"}
```

Regression (`slow`): load `legacy_csv`, rename `AVG_PERCIPITATION_LAST_YEAR` to `AVG_PRECIPITATION_LAST_YEAR` and `CALCISOLS_CONCENTRATION` to `CALCISOLS_PROBABILITY`, split with `DatasetSplitter`, fit with config `params`:

```python
@pytest.mark.parametrize("name, accuracy, recall", [
    ("random_forest", 0.795, 0.733), ("adaboost", 0.800, 0.726)])
def test_matches_report(legacy_split, name, accuracy, recall):
    r = fit_and_evaluate(name, legacy_split)
    assert r.accuracy == pytest.approx(accuracy, abs=0.01)
    assert r.recall == pytest.approx(recall, abs=0.01)
```

- [ ] **Step 2–4:** Run (fail), implement, run both suites (PASS). Commit `feat: add state scores and baseline comparison`.

### Task 12: Exploration and map figures

**Files:** Create `plots/base.py`, `plots/exploration.py`, `plots/maps.py`, `tests/plots/test_data_plots.py`.

**Interfaces — Produces:**
- `Plotter(ABC)`: `__init__(store: ArtifactStore)`, `group: str`, abstract `plot(...) -> list[Path]`, `save(figure, name) -> Path` (dpi 300, closes the figure).
- `ExplorationPlotter.plot(features: pd.DataFrame, columns: Sequence[str])` writes `top_correlations, all_parameters, box_parameters, box_by_year, box_by_state, pair_plot, pca_variance`.
- `MapPlotter(store, boundaries, rainfall_average: Path, calcisols: Path).plot(features)` writes `high_fluoride_by_year, limit_1_5_vs_1, over_rainfall, over_calcisols`.

Axis limits are the old `column_limit_dict` in `../Python Code and Data/MainCode.py:217-221`, kept as a module constant. Port each figure's content from `MainCode.py:214-474`. Map figures use `boundaries.inside(features)`. The pair plot samples at most 5,000 rows.

- [ ] **Step 1: Failing test:**

```python
@pytest.mark.parametrize("make", [make_exploration, make_maps])
def test_writes_figures(tmp_path, synthetic_features, make):
    paths = make(tmp_path)
    assert {p.stem for p in paths} == make.expected
    assert all(p.stat().st_size > 1000 for p in paths) and not plt.get_fignums()
```

- [ ] **Step 2–4:** Run (fail), implement, run (PASS). Commit `feat: add exploration and map figures`.

### Task 13: Model, parameter and comparison figures

**Files:** Create `plots/model_results.py`, `plots/trials.py`, `plots/comparison.py`, `tests/plots/test_model_plots.py`.

**Interfaces — Produces:**
- `ModelResultPlotter.plot(model: FluorideClassifier, split: DataSplit, state_scores: pd.DataFrame, boundaries)` writes `<name>_roc, <name>_confusion, <name>_learning_curve`, `<name>_history` (only with history), `<name>_states`.
- `TrialPlotter.plot(name: str, trials: pd.DataFrame) -> list[Path]`: writes `<name>_parameters`, one panel per parameter with four series (`recall, accuracy, auc, score`); log x-axis where the values span more than a factor of 50; empty trials → `[]` and an info log.
- `ComparisonPlotter.plot(results: Sequence[EvaluationResult], ensemble: EvaluationResult | None) -> list[Path]`: writes `model_comparison`; grouped bars `Recall, Accuracy, AUC, Combined`, models ordered by `score` descending; second panel with shared y-axis only when `ensemble` is given.
- `ComparisonPlotter.figure(results, ensemble) -> matplotlib.figure.Figure` (used by `plot` and tests).

- [ ] **Step 1: Failing tests:**

```python
def test_comparison_panels():
    one = ComparisonPlotter(store).figure(THREE_RESULTS, None)
    two = ComparisonPlotter(store).figure(THREE_RESULTS, ENSEMBLE)
    assert (len(one.axes), len(two.axes)) == (1, 2)
    assert two.axes[0].get_ylim() == two.axes[1].get_ylim()
    labels = [t.get_text() for t in one.axes[0].get_xticklabels()]
    assert labels == sorted_by_score_names

def test_trial_panels(store):
    paths = TrialPlotter(store).plot("random_forest", TRIALS_2_PARAMS)
    assert [p.stem for p in paths] == ["random_forest_parameters"]

def test_no_trials_no_figure(store, caplog):
    assert TrialPlotter(store).plot("adaboost", pd.DataFrame()) == []
    assert "search" in caplog.text
```

- [ ] **Step 2–4:** Run (fail), implement, run (PASS). Commit `feat: add model, parameter and comparison figures`.

### Task 14: Stages and command line

**Files:** Create `pipeline.py`, `cli.py`, `tests/test_pipeline.py`, `tests/test_cli.py`.

**Interfaces — Produces:**
- `Stage(ABC)`: `__init__(config: ProjectConfig, store: ArtifactStore)`, `run() -> None`; `CleanStage`, `MapStage`, `FeatureStage`, `TrainStage(..., only: str | None)`, `EvaluateStage(..., only: str | None)`, `PlotStage(..., group: str | None)`.
- `cli.main(argv: Sequence[str] | None = None) -> int`

Stage details:
- `MapStage` builds yearly rainfall for 2000-2018, their mean as `maps/rainfall_average.tif`, and `maps/calcisols.tif`. `FeatureStage` uses 2000-2017.
- `PlotStage` draws the groups in `figures.groups` (or `--group`). `models` covers the three base models; learning curves use 5 training sizes and 3 folds (slow for the network, so log before starting). It computes state scores with `IndiaBoundaries.assign_states` and `StateScorer` over all rows, and marks those figures "all rows, including training".
- `plot` also takes `--ensemble/--no-ensemble`.

Commands: `clean, maps, features, train, evaluate, plot, run`. Common flags `--config PATH` (default `config/default.yaml`), `-v`. `train`: `--model`, `--optimize {optuna,random,none}`, `--ensemble/--no-ensemble`. `evaluate`: `--model`, `--ensemble/--no-ensemble`. `plot`: `--group`. `run` takes all the train flags.

`TrainStage` per enabled model: optimize on the training split, fit with `best_params` (network history on), save. Then, if the ensemble is enabled and `only` is None, build it from the saved members and save it. `EvaluateStage` writes `results/<name>.json` for each model, `ensemble` included when enabled, and `results/comparison.csv`.

- [ ] **Step 1: Failing tests** (`tiny_config`: synthetic xlsx, synthetic `rainfall_dir` and calcisols GeoTIFF as a local path, 2 trials, tiny models):

```python
def test_full_run(tiny_config):
    assert main(["run", "--config", str(tiny_config)]) == 0
    art = tiny_config.parent / "artifacts"
    assert (art / "models/ensemble/model.joblib").exists()
    assert (art / "results/comparison.csv").exists()
    assert (art / "figures/comparison/model_comparison.png").exists()
    assert (art / "figures/trials/random_forest_parameters.png").exists()

def test_none_and_no_ensemble(tiny_config_after_features):
    assert main(["train", "--optimize", "none", "--no-ensemble",
                 "--config", str(tiny_config_after_features)]) == 0
    art = tiny_config_after_features.parent / "artifacts"
    assert not (art / "models/ensemble/model.joblib").exists()

def test_missing_stage_is_one_line(tiny_config, capsys):
    assert main(["train", "--config", str(tiny_config)]) == 1
    err = capsys.readouterr().err
    assert "fluoride features" in err and "Traceback" not in err
```

- [ ] **Step 2–4:** Run (fail), implement (`main` catches only `FluorideError`), run (PASS). Commit `feat: add pipeline stages and CLI`.

### Task 15: Real run and documentation

**Files:** Create `README.md`.

- [ ] **Step 1:** `fluoride clean` — `cleaning_report.csv` shows the Task 4 counts.
- [ ] **Step 2:** `fluoride maps` — downloads about 4.6 GB (approved by the owner). Check 2004: sample `maps/precipitation_2004.tif` at the legacy CSV's 2005 rows; expect correlation above 0.99. Check Calcisols on 150 rows; expect at least 98% exact.
- [ ] **Step 3:** `fluoride features` — report rows kept and dropped per reason. Expect about 108,000 rows; investigate if more than 1% are dropped for missing map values.
- [ ] **Step 4:** `fluoride run --optimize none` — all figures and `comparison.csv` appear. Open each figure and fix unreadable ones.
- [ ] **Step 5:** `fluoride train` (Optuna, the default) runs for hours. Ask the owner before starting it; then `fluoride evaluate` and `fluoride plot`.
- [ ] **Step 6:** Write `README.md`: setup, commands, every config section, where outputs go, the three optimization methods, and known limitations (same wells in train and test; rows differ from the report; rainfall edition differs; random search saves trials only at the end). Commit `docs: add README`.
