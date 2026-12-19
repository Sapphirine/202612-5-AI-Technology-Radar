#!/bin/bash
# Bounded production verification: real aggregation on c0 and c1.
set -euo pipefail
source /etc/6893-spark/spark-env.sh
exec 9>/var/lib/6893-spark/submit.lock
flock -n 9 || { printf '%s\n' 'Another Spark submission owns the cluster.' >&2; exit 2; }

python3 - <<'PY'
import json,urllib.request
data=json.load(urllib.request.urlopen('http://127.0.0.1:8080/json/',timeout=5))
if data.get('activeapps'):raise SystemExit('Active Spark application; no worker profile will be changed.')
expected={'10.0.0.132','10.0.0.228'}
workers={w['host']:w for w in data.get('workers',[]) if w.get('state')=='ALIVE'}
if set(workers)!=expected:raise SystemExit('Production verification requires exactly c0 and c1 ALIVE. c2 is the web node.')
if any(workers[h].get('memoryfree',0)<512 or workers[h].get('coresfree',0)<1 for h in expected):
    raise SystemExit('A required worker lacks its bounded executor slot.')
PY

override=/run/systemd/system/6893-spark-worker.service.d/6893-production-verify.conf
changed=0
restore() {
    result=$?
    trap - EXIT
    if [[ "$changed" == 1 ]]; then
        if ! { sudo -n rm -f "$override" && sudo -n systemctl daemon-reload && sudo -n systemctl restart 6893-spark-worker.service; }; then
            printf '%s\n' 'Failed to restore the normal c0 worker profile.' >&2
            result=1
        fi
    fi
    exit "$result"
}
trap restore EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
sudo -n install -d -m 755 /run/systemd/system/6893-spark-worker.service.d
# Known temporary profiles may survive SIGKILL; /run also clears on reboot.
sudo -n rm -f /run/systemd/system/6893-spark-worker.service.d/6893-demo-cores.conf
changed=1
sudo -n tee "$override" >/dev/null <<'UNIT'
[Service]
ExecStart=
ExecStart=/opt/6893/spark/sbin/start-worker.sh --host 10.0.0.132 --port 7078 --webui-port 8081 --cores 1 --memory 6g spark://10.0.0.132:7077
UNIT
sudo -n systemctl daemon-reload
sudo -n systemctl restart 6893-spark-worker.service
python3 - <<'PY'
import json,time,urllib.request
expected={'10.0.0.132','10.0.0.228'}
deadline=time.monotonic()+60
while time.monotonic()<deadline:
    data=json.load(urllib.request.urlopen('http://127.0.0.1:8080/json/',timeout=5))
    alive={w['host']:w for w in data.get('workers',[]) if w.get('state')=='ALIVE'}
    if set(alive)==expected and all(alive[h].get('cores')==1 and alive[h].get('memoryfree',0)>=512 for h in expected):break
    time.sleep(1)
else:raise SystemExit('Timed out waiting for both one-core production slots.')
PY

timeout --signal=TERM --kill-after=15s 300s /opt/6893/spark/bin/spark-submit \
    --master spark://10.0.0.132:7077 --deploy-mode client --driver-memory 1g \
    --executor-memory 512m --executor-cores 1 --total-executor-cores 2 \
    --conf 'spark.executor.extraJavaOptions=-XX:+UseSerialGC -XX:ActiveProcessorCount=1 -XX:ReservedCodeCacheSize=64m' \
    --conf spark.scheduler.minRegisteredResourcesRatio=1.0 \
    --conf spark.scheduler.maxRegisteredResourcesWaitingTime=60s \
    --conf spark.barrier.sync.timeout=60 \
    --conf spark.scheduler.barrier.maxConcurrentTasksCheck.interval=5s \
    --conf spark.scheduler.barrier.maxConcurrentTasksCheck.maxFailures=6 \
    --conf spark.task.maxFailures=1 --conf spark.stage.maxConsecutiveAttempts=1 \
    --conf spark.network.timeout=90s --conf spark.executor.heartbeatInterval=10s \
    --py-files "$HOME/6893/study/distributed_weekly_core.py" "$@"
