# Cluster access

## AI Technology Radar dashboard

Open [6893.imfinethanku.me](https://6893.imfinethanku.me/) in a browser. No cluster login is needed. The [dashboard guide](dashboard/README.md) also explains how to run all seven pages from the included data.

## Operator access

The three Oracle VMs have separate roles. The commands below assume an authorized account and local SSH aliases named `c0`, `c1` and `c2`. Set the aliases to the hosts and identities provided by the project administrator. Keep private keys and configuration outside Git.

| Host | Role | Check from your computer |
| --- | --- | --- |
| c0 | Spark master, driver and main worker, DuckDB, model training and publication | `ssh c0 'systemctl status 6893-spark-master 6893-spark-worker 6893-web-publish.timer --no-pager'` |
| c1 | Second Spark worker for weekly aggregation | `ssh c1 'systemctl status 6893-spark-worker --no-pager'` |
| c2 | HTTPS website and read-only dashboard | `ssh c2 'systemctl status 6893-web nginx --no-pager'` |

To inspect the local Streamlit service on c2 separately from the public HTTPS route, run `ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18502:127.0.0.1:8501 c2` and open [localhost:18502](http://127.0.0.1:18502/). Public mode stays enabled. See [website sync and rollback](web_deploy/README.md) and [publication and monitoring](radar/README.md).

## Spark on c0 and c1

The study checks weekly totals with one executor each on c0 and c1. See [distributed weekly verification](study/distributed_weekly.md) for the inputs, memory limits and publication checks. The [regular submission wrapper](study/6893-spark-submit.sh) uses the larger c0 profile. Both wrappers share a lock to serialize jobs.

To upload and run an existing script from your computer, use the installed wrapper on c0.

```sh
scp my_job.py c0:6893/my_job.py
ssh c0 '6893-spark-submit ~/6893/my_job.py'
```

Spark runs on a private network. To inspect the master, main worker and running application, leave this tunnel open in a separate terminal.

```sh
ssh -N -o ExitOnForwardFailure=yes \
  -L 127.0.0.1:8080:127.0.0.1:8080 \
  -L 127.0.0.1:8081:127.0.0.1:8081 \
  -L 127.0.0.1:4040:127.0.0.1:4040 c0
```

Open the [master](http://127.0.0.1:8080/), [main worker](http://127.0.0.1:8081/) or [application](http://127.0.0.1:4040/). The application UI exists only while a job is active. Stop the tunnel with Ctrl+C.

## DuckDB on c0

The persistent database lives at `~/6893/data/radar.duckdb`. The [duckdb folder](duckdb/) holds the installer, query helper and temporary fixture tests. On c0, the following commands read the database without modifying it.

```sh
6893-duckdb "SHOW TABLES;"
6893-duckdb "SELECT current_setting('memory_limit'), current_setting('threads');"
```

The collector uses the `pilot` and `backfill` schemas. Coordinate database writes with ingestion. Each VM has its own disk. The website reads compact verified results sent by c0. It needs neither direct DuckDB access nor cloud-provider credentials.

[Data inventory](full_scope_data.md) · [Collection schedules](backfill_guide.md) · [Study workflow](study_guide.md)
