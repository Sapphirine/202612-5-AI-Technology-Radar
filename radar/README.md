# Publication, monitoring and recovery

The [dashboard](../dashboard/README.md) reads a compact release. The modules here prepare that release on c0. To view the results locally, use the dashboard's offline demo. Running the publication jobs requires the retained data and study environment on c0.

## What runs where

| Host | Work |
| --- | --- |
| c0 | Collects source data, runs DuckDB and the main Spark workload, fits the models and publishes validated results. |
| c1 | Runs the smaller Spark worker for the weekly verification. |
| c2 | Receives verified releases and serves the public site through Nginx and Streamlit. |

The source collectors have their own schedule. On c0, [install_runtime.py](install_runtime.py) manages three cron entries. It preserves the existing collectors.

| Schedule | Script | Work |
| --- | --- | --- |
| Minutes 22 and 52 | [run-radar.sh](run-radar.sh) | Check for completed source changes, update the weekly study and data spine when needed, and publish an integrated release. |
| Every five minutes | [monitor-radar.sh](monitor-radar.sh) | Update the health record, check the current publication and recover a valid previous release if needed. |
| Minute 37 | [run-research-lab.sh](run-research-lab.sh) | Check the separate [research evidence and model comparisons](research_lab.md) and refresh changed inputs. |

A separate [systemd timer](../web_deploy/README.md) delivers compact results to c2 every five minutes. A delivery can update monitoring without changing the forecast.

## How a release becomes visible

1. [pipeline.py](pipeline.py) pins the validated primary study and data spine to specific manifests. It checks file hashes and cohort identity. The upstream study requires quality, model and Spark checks.
2. [modeling.py](modeling.py) prepares model outputs. If request composition is unavailable, the coordinator can retain a verified primary baseline with an explicit fallback label. The separate [CatBoost benchmark](../study/complex_modeling/README.md) is reported under Methods lab.
3. [data_access.py](data_access.py) validates the staged files before the coordinator switches `data/radar/latest` atomically. The prior valid run stays available through `data/radar/previous`. An interrupted or rejected candidate cannot replace the active publication.
4. [health.py](health.py) records the last attempt and last success independently in `data/radar/health.json`. The dashboard can therefore show a failed update alongside a previously verified forecast. [forecast_freshness.py](forecast_freshness.py) separates the latest daily coverage from the weekly forecast schedule.

## Operator commands

Run these only on a configured c0 checkout with its retained `data/study`, `data/full_scope` and model inputs. The cron wrappers use `~/6893/.venv-duckdb`. The plan reads the pinned files without launching a job.

```sh
cd ~/6893
.venv-duckdb/bin/python -m radar.pipeline
```

For an immediate publication attempt, run `radar/run-radar.sh`. To refresh health and check automatic recovery, run `radar/monitor-radar.sh`. Check `logs/radar-pipeline.log`, `logs/radar-monitor.log` and `data/radar/health.json` before a manual rollback.

To recover a specific retained run, substitute its directory name from `data/radar/runs` for `RUN_ID`. This command validates the target before switching the pointer and performs no collection or fitting.

```sh
.venv-duckdb/bin/python -m radar.pipeline --rollback RUN_ID
```

The optional [recovery drill](verify_runtime.py) uses copied data and checks a local Streamlit health endpoint at `127.0.0.1:8501`. It requires a temporary private dashboard on the drill host. The public website remains on c2.
