# November 15 learner benchmark

**CatBoost with request mix scored 0.1041 MAE, 77.6% Precision@5 and 0.543 median weekly Spearman.** The 2026 evaluation covers 990 package-weeks across 30 tools and 33 forecast origins. We had examined 2026 outcomes before this experiment, so these results are exploratory.

## Reproduce Table 5 offline

From the repository root, use Python 3.11 or later. The first command uses the standard library only. The optional second command requires NumPy.

```sh
python3 study/complex_modeling/reproduce.py
python3 study/complex_modeling/reproduce.py --intervals
```

The script checks the original SHA-256 manifests, aligns tools, dates and labels across runs, recovers both 2025 model selections, then recomputes 2026 errors, rankings and held-out scores from the individual predictions. The optional check replays 10,000 paired circular block samples at each of the 8- and 13-week lengths. Neither command fits models, queries providers or requires a cluster.

| Learner | History (17) | Request mix (35) | Mix + context (69) |
| --- | ---: | ---: | ---: |
| LightGBM | 0.1115 | 0.1078 | 0.1099 |
| CatBoost | 0.1120 | **0.1041** | 0.1073 |
| ExtraTrees | 0.1149 | 0.1129 | 0.1108 |
| RandomForest | 0.1138 | 0.1107 | 0.1110 |
| RBF-SVR | 0.1140 | 0.1147 | 0.1293 |
| Small MLP | 0.1130 | 0.1116 | 0.1120 |
| Huber | 0.1138 | 0.1093 | 0.1089 |
| ElasticNet | 0.1155 | 0.1194 | 0.1198 |
| Median ensemble | 0.1118 | 0.1060 | 0.1075 |
| HistGB reference | — | 0.1074 | — |

Values are mean absolute errors in log-growth units. One rounding difference appears in the report. The [saved MLP history MAE](results/metrics.csv) is 0.1130499446, which rounds directly to 0.1130 at four decimals. Table 5 prints 0.1131. The MLP reached its iteration limit in 37 fits. Those bounded fits are included.

## Refit from the supplied feature panel

Create a separate environment with Python 3.11 or 3.12. The example uses a POSIX shell. The three refit commands are independent. Pick a new destination for each run to preserve the original results.

```sh
python3 -m venv /tmp/radar-models
. /tmp/radar-models/bin/activate
B=study/complex_modeling
python -m pip install -r "$B/requirements.txt"
python "$B/tests_complex_protocol.py"
OUT=$(mktemp -d)
python "$B/refit.py" winner    "$OUT/catboost"   # 20 monthly fits
python "$B/refit.py" benchmark "$OUT/benchmark"  # 480 fits, Table 5
python "$B/refit.py" heldout   "$OUT/heldout"    # 240 fits, six groups
```

The wrapper copies the original runners and frozen settings to the requested output directory. It compares newly fitted predictions with their saved counterparts and reports the largest absolute difference. The benchmark writes `results/metrics.csv` inside its output directory. The transfer run writes `generalization-v1/results/metrics.csv`.

The [original run](preflight.json) used Linux ARM, Python 3.11 and one CPU thread per fit. The original controller requires 15 GiB free and monitors memory via Linux `/proc`. Its memory monitor is Linux-specific. LightGBM requires an OpenMP runtime. On macOS the wrapper uses the scikit-learn wheel's bundled library when available. The historical wheel reports are provenance for the original selection, not installation instructions for a different platform. Numerical variation across platforms is possible.

## How to interpret the results

- **Inputs.** The [6,000-row numeric panel](prior/primary/feature_panel.parquet), [20 folds](prior/primary/folds.json), [prior protocol](prior/primary/protocol.json) and [earlier predictions](prior/primary/predictions.csv) come from the November 3 data snapshot and the prior November 15 feature study. The HistGB reference and three controls reuse those exact earlier predictions. The reproducible starting point here is the frozen weekly panel.
- **Timing.** For feature week starting on Monday `t`, inputs close at day 9. The outcome is the change in log1p median download requests from the past eight weeks to weeks two through nine. Labels mature at day 72. Within each fold, training, imputation and scaling use only labels available by the fit cutoff.
- **Selection.** The [protocol](protocol_frozen.json) fixes eight learners, three nested feature sets and 20 monthly folds. Three row-wise median ensembles need no extra fits. Only 1,260 rows from 42 origins with labels mature by January 1, 2026 enter selection. The [unrestricted comparison](results/selection_matured_2025.csv) favored CatBoost with context. The [serving-eligible comparison](results/public_selection_matured_2025.csv) excluded exploratory context features and chose CatBoost with request mix. This is an experimental forecast recipe. The benchmark does not replace the production model.
- **Transfer.** The [group protocol](generalization-v1/generalization_protocol_v1.json) excludes five tools at a time from fitting and preprocessing. [CatBoost scored 0.1094 and HistGB 0.1161](generalization-v1/results/metrics.csv), with CatBoost ahead in [five of six groups](generalization-v1/results/all_group_errors.csv). Held-out tools still supply their own past features. The original 2025 selection used the whole cohort, so this tests transfer after selection.
- **Uncertainty.** The [request-mix comparison](diagnostics/public_candidate_paired_intervals.csv) gives an 8-week block interval of 0.0019 to 0.0048 for the MAE advantage over HistGB. The Precision@5 difference interval includes zero. See also the [feature comparisons](results/paired_8_13_week_intervals.csv), [held-out intervals](generalization-v1/results/paired_8_13_week_intervals.csv) and [method sources](sources.md).

The prediction tables in both result folders are included as Parquet and losslessly compressed CSV. The original manifests refer to uncompressed CSV bytes. The verifier decompresses them in memory.
