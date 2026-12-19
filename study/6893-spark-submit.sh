#!/bin/bash
# Preserve the normal c0 heavy profile, serialized with production verification.
set -euo pipefail
source /etc/6893-spark/spark-env.sh
exec 9>/var/lib/6893-spark/submit.lock
flock -n 9 || { printf '%s\n' 'Another Spark submission owns the cluster.' >&2; exit 2; }
override=/run/systemd/system/6893-spark-worker.service.d/6893-production-verify.conf
if [[ -e "$override" ]]; then
    python3 - <<'PY'
import json,urllib.request
data=json.load(urllib.request.urlopen('http://127.0.0.1:8080/json/',timeout=5))
if data.get('activeapps'):raise SystemExit('Cannot restore a leftover worker profile while another application is active.')
PY
    sudo -n rm -f "$override"
    sudo -n systemctl daemon-reload
    sudo -n systemctl restart 6893-spark-worker.service
fi
exec /opt/6893/spark/bin/spark-submit --master spark://10.0.0.132:7077 --deploy-mode client --driver-memory 2g "$@"
