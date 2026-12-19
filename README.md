# AI Technology Radar

**Columbia EECS 6893 · Fall 2026 · Team 5**

Sanika Gumaste, Jingwen Chen and Zheli Chen

[Live dashboard](https://6893.imfinethanku.me/) · [Video walkthrough](https://youtu.be/NLIRGelosUo) · [Final report](deliverables/AI_Technology_Radar.pdf) · [Slides (PDF)](deliverables/AI_Technology_Radar_Final_Presentation.pdf) · [Slides (PowerPoint)](deliverables/AI_Technology_Radar_Final_Presentation.ppt)

Which AI Python libraries will see sustained download growth over the next eight weeks? We tracked **30 libraries** and tested whether research attention, development activity and dependencies improve forecasts beyond a package's own download history.

## What we found

**The mix of download requests helped most.** Adding information about how packages were downloaded, such as the installer, Python version and operating system, reduced CatBoost's mean absolute error from **0.1120 to 0.1041**. Of the five tools it ranked highest each week, **128 of 165** went on to show sustained growth (77.6%). Additional research and development signals gave no consistent improvement.

| Comparison | 2026 mean absolute error in log growth |
| --- | ---: |
| CatBoost with download history | 0.1120 |
| CatBoost with request mix | **0.1041** |
| CatBoost with request mix and additional context | 0.1073 |
| CatBoost with request mix and the selected older-history score | 0.1060 |
| Histogram gradient boosting with request mix | 0.1074 |

We selected models using outcomes available by January 2026. The comparison covers 990 forecasts over 33 weeks in 2026. We had already examined that period, so these results are exploratory. In a [separate test on held-out libraries](study/complex_modeling/generalization-v1/results/metrics.csv), CatBoost scored 0.1094 against 0.1161 for histogram gradient boosting.

We measure the change in log median weekly requests over an eight-week forecast window compared with the previous eight weeks. Growth is sustained when at least six forecast weeks exceed 110% of the earlier median. Download counts measure requests and can include automation.

## Reproduce the results

From the repository root, **recompute Table 5** and the held-out scores from saved predictions with Python 3.11 or later. This uses only the standard library.

```sh
python3 study/complex_modeling/reproduce.py
```

For the older-history analysis, model refits and dashboard, use Python 3.12 on macOS or Linux. The included data works offline after installation.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python study/older_history/verify.py
RADAR_OFFLINE_DEMO=1 python -m streamlit run dashboard/app.py --server.address=127.0.0.1
```

- [November 15 study](study/complex_modeling/README.md) includes the frozen panel, all eight learners, 480 monthly fits and 240 held-out fits. It also explains the rounding difference in the small MLP row of Table 5.
- [Older-history study](study/older_history/README.md) includes the eligible pre-2023 records, transfer experiment and refit commands.
- [Dashboard guide](dashboard/README.md) covers Radar, Tool explorer, Research evidence, Methods lab, Evaluation, Data spine and Monitoring. **Methods lab** shows the CatBoost study. **Radar** shows the model in the published release, which is histogram gradient boosting in the [saved demo](demo/README.md).
- Run `./check_offline.sh` for the tests, study checks, transfer and all seven pages. Run `python -m unittest discover -s pipeline -p 'tests_budget_evidence.py'` for just the [38 budget checks](pipeline/tests_budget_evidence.py).

## Data and system

The [weekly dataset](full_scope_data.md) joins PyPI, GitHub, arXiv and dependency data for the [30 tools](config/tools.study.json). The November benchmark covers **6,000 tool-weeks** from January 2023 to November 2026. The source collection includes 368 million daily request records grouped by download attributes and 74 million dependency declarations. Incomplete GH Archive counts stay out of the primary models. The repository includes compact research inputs and a filtered website export. Raw archives and the operational DuckDB database stay on c0.

| Oracle Cloud VM | Role |
| --- | --- |
| **c0** · 2 OCPUs, 12 GB | Collects data every 15 minutes, runs DuckDB, hosts the Spark master and main worker, fits models and validates releases. |
| **c1** · 1 GB | Shares the [weekly Spark aggregation](study/distributed_weekly.md) with c0 and checks it against the reference data. |
| **c2** · 1 GB | Serves the public Streamlit dashboard over HTTPS through Nginx. |

Every five minutes, c0 sends compact results to c2. The receiver checks file hashes and content before switching releases. A failed update leaves the last verified forecast online. Monitoring shows the last attempt, last successful publication and source freshness separately.

[Collection and budget](backfill_guide.md) · [Study design](study_guide.md) · [Publication and recovery](radar/README.md) · [Website sync](web_deploy/README.md) · [Cluster access](connection_guide.md)
