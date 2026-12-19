# Research lab runtime

On c0, Research evidence and Methods lab read `~/6893/data/research_lab/latest`. Its separate manifest binds the 30-tool catalog, attention timeline, observed states, fixed model comparisons, declaration study and optional captured-request preview. The public website and offline demo read the verified copy under `research/` in their website release. A failed lab refresh leaves the primary forecast unchanged.

## Evidence and methods

The source catalog separates method/topic attention, software references and reported use. It keeps version-specific links, excerpts, dates and AI/rule review status. Twenty reserved relationship-review cases are excluded from the catalog. Those cases still require independent human review. They do not form a forecasting holdout.

Observed-demand states use 16 complete weekly request counts. The attention gap uses prior-only standardized 13-week software attention and request levels. Flat or incomplete histories stay Unknown. Research and demand sources have different dates, which are displayed explicitly. A positive gap has no validated interpretation as hype.

The Methods lab retains all fixed learners and source views. Scientific and serving-eligible selection both use matured 2025 labels. The serving pool excludes unvalidated research context. The 2026 period had already been examined and remains exploratory. Reproducible model code is in [study/complex_modeling](../study/complex_modeling/README.md).

## Refresh and recovery

The hourly worker at minute 37 checks source, code and static-artifact fingerprints. It makes no provider calls. Unchanged valid inputs skip fitting and preserve actual source and forecast dates. Observed demand can refresh from a new validated primary, while the curated research corpus, gap and benchmark keep their original source dates.

```sh
cd ~/6893
.venv-duckdb/bin/python -m radar.lab_refresh
.venv-duckdb/bin/python -m radar.lab_refresh --execute
.venv-duckdb/bin/python -m radar.lab_refresh --status
```

The default command is a read-only plan. Execution builds a fresh bounded attempt. The optional preview reconstructs demand, all lags and targets from one captured rich-request vintage and fits the two frozen HistGB references plus selected CatBoost mix. It enforces one thread, a 1 GiB RSS guard, 180 seconds and 15 GiB free space. It checks package/factory/protocol/source hashes. Early counts can differ from later primary totals and remain provisional. The dashboard labels that preview separately from the validated primary forecast.

A failed preview retains the previous valid forecast bytes and generation date when available. It uses 15-minute exponential retry backoff capped at six hours. Source or code changes retry immediately. A rejected publication leaves `latest` unchanged and preserves `previous` for recovery. Generated attempts and runs have bounded retention. Original source archives and study snapshots are separate.

The five JSON files under `data/research_lab/static` hold the evidence catalog, attention timeline, observed-demand records, benchmark and dependency study. New review or benchmark data require a new validated version.

Rebuilding the optional captured-request preview requires the original c0 capture receipts, reference panels and isolated model runtime under `data/exploration`, including the retained wheel-installation reports. The class checkout includes the frozen factory, recipe and protocol in [study/complex_modeling](../study/complex_modeling/). The [offline demo](../dashboard/README.md) displays saved results without installing any training packages.

## Verification

```sh
PYTHONPATH="$PWD:$PWD/radar" RADAR_TEST_PROJECT="$PWD" \
  .venv-duckdb/bin/python -m unittest \
  radar.tests_lab_access radar.tests_lab_refresh \
  radar.tests_native_preview radar.tests_native_preview_public \
  radar.tests_native_receipts dashboard.tests_research_views
```

The tests exercise source identity, time/NULL semantics, exact factory parameters, reserved review cases, tamper rejection, last-good preservation and retry recovery. Native tests fit no estimator. The isolated-runtime test only runs when `PUBLIC_TEST_RELEASE` points to a retained c0 model release with its `runtime/` directory. Dashboard controls never run collection or training. Logs use `logs/radar-research-lab.log` and the existing bounded Radar log rotation.
