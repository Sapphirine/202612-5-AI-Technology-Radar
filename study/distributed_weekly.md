# Production weekly aggregation verification

Every new primary snapshot must pass `distributed_weekly_c0_c1_v2` before `study/latest` moves. The recurring Radar coordinator checks for eligible new inputs at minutes 22 and 52 of each hour. Its primary-refresh branch calls `study/publish_study.py`, which prepares the compact inputs and invokes `/usr/local/bin/6893-spark-verify`.

The driver reads the validated normalized Parquet and weekly reference on c0. It sends two deterministic, nonempty shards through the existing authenticated and encrypted Spark connection. Each one-core, 512 MiB executor performs a real partial weekly aggregation. A two-task barrier gives one shard to c0 and one to c1. The driver merges exact date sets and partial sums, preserving independent NULL coverage for downloads, diagnostic GitHub events and releases. No shared filesystem or cloud-storage credentials are needed.

Publication requires both private worker addresses (`10.0.0.132` and `10.0.0.228`), positive actual rows on both hosts, exact shard/input/code hashes, valid task identities, zero weekly value or NULL mismatches, and confirmed Spark shutdown. c2 (`10.0.0.90`) is excluded, and its Spark worker is disabled because it hosts the website. An absent required worker, changed input, failed task or failed cleanup withholds publication. Existing source-quality checks and model policies remain required.

The wrapper holds the shared cluster submission lock. It temporarily gives c0 one execution slot so the barrier uses both hosts, then restores its normal two-core allocation on success or failure. The explicit c0-heavy `/usr/local/bin/6893-spark-submit` remains available and shares the same lock. Authentication and private c0/c1 ports are unchanged.

Inspect a published report without modifying the snapshot:

```bash
python3 -m json.tool ~/6893/data/study/latest/spark_validation.json
```

For an isolated manual verification, first copy the two inputs into a new directory. Never prepare into `study/latest` or overwrite its report.

```bash
run=$(mktemp -d ~/6893/data/.spark-verify-XXXXXX)
cp ~/6893/data/study/latest/daily_normalized.parquet "$run/"
cp ~/6893/data/study/latest/weekly_reference.csv "$run/"
~/6893/.venv-duckdb/bin/python ~/6893/study/distributed_weekly_check.py --prepare --data-dir "$run"
6893-spark-verify ~/6893/study/distributed_weekly_check.py --data-dir "$run"
```

The November 15 two-host migration validated 42,330 real daily records with zero mismatches. This establishes correct distributed aggregation on c0 and c1. It is not a speedup benchmark or a guarantee of peak memory for larger jobs. Heavy rich-data transformations remain on c0. Website replication and serving on c2 are independent of Spark execution.

## Earlier three-host deployment

The November 13 profile `distributed_weekly_v1` used 42,330 real daily records and compared 6,030 weekly rows with zero mismatches. Each of the three hosts aggregated 14,110 input rows. The production application was `app-20261114014407-0008`. Both micro VMs had about 410 MiB available RAM at task completion. Those historical reports remain unchanged.

Earlier deployment and recovery evidence is archived at `~/6893/data/radar/validation/distributed-weekly-20261113/`. The intentional failed application restored the normal worker allocation and retained both latest snapshot hashes. A subsequent three-host verification passed at that time. New publications use the two-host profile above. The migration does not change source-quality policy, model selection, forecasts or scientific evaluation artifacts.
