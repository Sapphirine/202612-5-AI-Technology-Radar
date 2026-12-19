# Offline dashboard release

[website/](website/) contains the dashboard data exported from c2 on **December 19, 2026 at 04:03 UTC**. The export includes the latest verified forecast from December 11 for 30 tools, daily activity through December 17 and the monitoring record from December 19. The December 18 update failed, so Monitoring shows **degraded** and Radar still displays the December 11 forecast. This describes the saved release. See the [public dashboard](https://6893.imfinethanku.me/) for current status.

The demo excludes credentials, raw source archives and internal job details. Its [manifest](website/mirror_manifest.json) lists the sizes and SHA-256 checksums of the 40 dashboard files. The demo manifests record the original manifest hashes and use new checksums for the filtered export.

## Check the transfer and dashboard

From the repository root, use Python 3.12 on macOS or Linux with at least 1.25 GiB free on the temporary filesystem. The receiver applies the same free-space guard as c2.

```sh
python -m pip install -r web_deploy/requirements-web.txt
python -m demo.verify
python -m dashboard.check_demo
```

The first check sends the saved release through the [production archive writer and receiver](../web_deploy/snapshot_sync.py) in a temporary directory. It changes one byte in a separate copy and checks that the receiver rejects the transfer and keeps serving the verified release. The second check opens all seven pages using Streamlit's test runner. Both checks run locally without SSH, cloud credentials or retraining.

Follow the [dashboard guide](../dashboard/README.md) for interactive use. The [November 15 study](../study/complex_modeling/README.md) includes the frozen inputs and predictions for the report's model comparison.
