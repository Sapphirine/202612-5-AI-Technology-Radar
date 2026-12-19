# Does older request history help?

The experiment behind “Older history” in Section VI of the final report added a score learned from earlier request records to the CatBoost request-mix model. The score improved the 2025 selection result, but **raised 2026 mean absolute error from 0.1041 to 0.1060**. We retained the original model.

| CatBoost inputs | 2025 selection MAE | Exploratory 2026 MAE | Sustained growth in the weekly top five |
| --- | ---: | ---: | ---: |
| Request mix | 0.086048 | 0.104091 | 128/165 |
| Request mix + all eligible older history | 0.085326 | 0.106636 | 123/165 |
| Request mix + 2019 onward, selected in 2025 | 0.084473 | 0.106007 | 125/165 |
| Request mix + shuffled older labels | 0.086127 | 0.106405 | 124/165 |

## Reproduce from the project root

Use the [benchmark environment](../complex_modeling/README.md). Both commands work offline. The quick check reads the saved forecasts and does no training.

```sh
python study/older_history/verify.py
```

To fit all 203 models, supply a **new** output directory. To run only the 83 fits behind the table above, add `--transfer-only`.

```sh
python study/older_history/refit.py data/older-history-rerun
```

The rerun writes compressed prediction tables and prints scores and differences from the archived transfer results. The original files remain unchanged. Floating-point differences between platforms can affect tree splits. Use the archived predictions to check the exact reported numbers.

## Data and method

- The [weekly ClickPy panel](inputs/logged_feature_panel.csv.gz) summarizes logged Python package requests. [Identity bounds](inputs/identity_and_missingness.csv) exclude older records unless dated distribution metadata linked the package to its current repository. Only CatBoost, DVC, Gensim, MLflow, Optuna, scikit-learn and spaCy passed the pre-2023 check. Missing days stay unknown. Each eligible week requires seven observed days.
- The archive starts in 2016, which explains the `2016` suffix in the files. The first qualifying feature week was November 12, 2018. There were 616 complete rows with outcomes known by January 1, 2023. Restricting origins to 2019 onward left 608. Three auxiliary models used the [17 history features](../complex_modeling/protocol_frozen.json) with these two start dates and a third fit with the full sample’s labels shuffled using seed 6893.
- Each auxiliary model generated one extra feature from the standard panel’s history. The four main recipes used the same [artifact-request panel and monthly folds](../complex_modeling/prior/primary/) as the benchmark. Each fit used only labels available by its cutoff. The logged-request labels stayed separate from the artifact-request target. Three auxiliary fits plus 20 monthly fits for each of four recipes total 83.
- [Selection](results/selection_matured_2025.csv) used 1,260 forecasts across 42 weeks with outcomes available by January 1, 2026. The [evaluation](results/metrics.csv) used 990 forecasts across 33 previously examined 2026 weeks. [The transfer predictions](results/transfer_predictions.csv.gz) include all 2,550 tool-week pairs per recipe, including 300 late-2025 rows excluded from selection.
- Gain equals baseline MAE minus transfer MAE. Resampling paired weekly errors 10,000 times in circular eight-week blocks gave a conditional 95% interval of **[−0.003031, −0.000585]** for the selected transfer model. [Paired intervals](results/paired_intervals.csv) also cover 13-week blocks and the shuffled-label comparison. The latter interval includes zero. A single shuffle cannot establish a formal null distribution.

## Separate source check

The remaining 120 fits used only the logged-request target. We compared CatBoost and histogram gradient boosting over three training windows, each with 20 monthly fits. The [stored predictions](results/within_provider_predictions.csv.gz) retain all evaluation weeks. The [pre-change comparison](results/metrics_strict_prebreak2026.csv) uses only the 24 weeks whose outcome windows ended before the August 24, 2026 measurement change. These scores describe a different target and should be compared only within this source.
