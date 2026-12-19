# AI Technology Radar dashboard

Open the [public dashboard](https://6893.imfinethanku.me/) or run the saved release below. The website serves verified results from c2. Controls only read those results. They never trigger collection, cloud queries or model training.

## Run the offline demo

From the repository root, use a Python 3.12 virtual environment.

```sh
python -m pip install -r web_deploy/requirements-web.txt
RADAR_OFFLINE_DEMO=1 python -m streamlit run dashboard/app.py \
  --server.address=127.0.0.1 --server.port=8501 --browser.gatherUsageStats=false
```

Open [localhost](http://127.0.0.1:8501/). The demo uses [demo/website](../demo/website/), with no cluster or credentials. Leave `RADAR_WEB_ROOT` unset to use the included files. The export date is shown on every page. The demo disables automatic refresh and shows forecast timing and monitoring as recorded at export. Its delayed forecast and degraded status describe that saved run.

To check all seven pages without starting a server, run `python -m dashboard.check_demo` from the repository root.

## What to look for

| Page | What you can check |
| --- | --- |
| Radar | Open **Ranking options** to switch between a forecast and a historical backtest, change the feature week, compare models or select the top 5, 10, 20 or all tools. |
| Tool explorer | Follow one package's downloads, releases, request composition and historical predictions against observed outcomes. |
| Research evidence | Inspect paper excerpts and review status alongside observed demand. The attention gap is exploratory and has no validated hype threshold. |
| Methods lab | Compare eight learners, feature groups, held-out tools and dependency results. The captured-request preview has its own timing and quality checks. |
| Evaluation | Compare published dashboard models by error, rank correlation and Precision@5. Check the selection period and release ablations. |
| Data spine | Inspect source coverage, missing observations and model eligibility. A completed retrieval alone cannot establish that all events were captured. |
| Monitoring | Inspect the pipeline status, last successful publication and freshness of individual sources. |

The [November 15 benchmark](../study/complex_modeling/README.md) in **Methods lab** is the source of the report's CatBoost result of **0.104 log-growth MAE** and **77.6% Precision@5**. The rankings and **Evaluation** use the model identified in each serving release. The team had already examined 2026 outcomes, so these comparisons are exploratory.

## Reading the forecast

The model predicts `ln(1 + F) − ln(1 + B)`, where B is the median weekly download count over the preceding eight weeks and F is the median over the target eight weeks. The ranking shows percentage changes when it can compute them from a positive baseline and predicted median. The error metric stays in log-growth units. Precision@5 is the average share of each week's top five predictions that met the sustained-growth rule. At least six of the eight future weeks must exceed 110% of the previous median.

The feature week starts on Monday. Its data become eligible nine days later, after a two-day reporting lag. The target begins 14 days after that Monday and ends 70 days after it, with the end date excluded. A complete label becomes eligible on day 72. The dashboard dates daily activity, weekly inputs and forecasts separately. Downloads count requests and can include automation.

## How the live site updates

Nginx on c2 terminates HTTPS and forwards traffic to a loopback-only Streamlit process. The [deployment guide](../web_deploy/README.md) describes the service, transfer and rollback. The public service uses `RADAR_PUBLIC_SITE=1`, `RADAR_WEB_ROOT=/var/lib/6893-web/current` and `RADAR_WEB_STATUS_PATH=/var/lib/6893-web/sync_status.json`. It leaves `RADAR_OFFLINE_DEMO` unset.

c0 pushes compact results every five minutes. Open views check for verified changes every 30 seconds. A page pins one release for each render to keep tables and metrics consistent. If a new transfer fails, the last verified release stays available. Public mode hides private paths, costs and worker diagnostics.

For private diagnosis on c0, leave both web and demo modes unset. The application reads `RADAR_BUNDLE_DIR`, `RADAR_STUDY_DIR`, `RADAR_RESEARCH_DIR` and `RADAR_HEALTH_PATH`. Their defaults are `radar/latest`, `study/latest`, `research_lab/latest` and `radar/health.json` under `~/6893/data`. If the integrated release is unavailable, this local mode can show the primary study with the narrower **Tool details** and **Data evidence** views. Passing `-- --data-dir /absolute/path/to/study/latest` after the Streamlit options selects the primary study explicitly.

See the [publication workflow](../radar/README.md), [research lab](../radar/research_lab.md) and [source-quality policy](../study_guide.md#source-quality-and-allowed-inputs) for the checks behind these views.
