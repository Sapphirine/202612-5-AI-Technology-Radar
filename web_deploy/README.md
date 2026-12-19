# Dedicated c2 website

c2 hosts the public AI Technology Radar website at [6893.imfinethanku.me](https://6893.imfinethanku.me). c0 keeps collection, storage, training and publication, and c0/c1 perform the required Spark weekly check. Every open view checks for changed verified content every 30 seconds. c0 delivers compact results every five minutes. These delivery intervals do not change model recipes, scientific results or forecast targets.

To exercise the archive, validation and failure handling locally, follow the [offline transfer test](../demo/README.md).

## Placement

| Host | Service or path | Purpose |
| --- | --- | --- |
| c0 | `6893-web-publish.timer` | Dispatch a compact result transfer every five minutes |
| c0 | `6893-web-publish.service` | Export and push one bounded, validated publication |
| c0 | `/var/lib/6893-web-publisher` | Restricted transfer key, pinned host key and publisher receipt |
| c2 | `nginx` | HTTPS termination, HTTP redirect and WebSocket forwarding |
| c2 | `certbot.timer` | Automatic certificate renewal and checked Nginx reload |
| c2 | `6893-web` | Streamlit on `127.0.0.1:8501`, running as `radar-web` |
| c2 | `/opt/6893-web/app` | Installed read-only application code |
| c2 | `/opt/6893-web/venv` | Serving dependencies, with no model-training stack |
| c2 | `/var/lib/6893-web/current` | Atomic pointer to the validated website release |
| c2 | `/var/lib/6893-web/previous` | Retained rollback pointer |
| c2 | `/var/lib/6893-web/sync_status.json` | Last transfer outcome and successful receive time |

The c2 Spark worker is disabled. The old c0 `6893-radar` dashboard unit is disabled and retained as a temporary fallback. The public browser entry point is HTTPS on c2. Streamlit itself remains loopback-only. The [connection guide](../connection_guide.md#ai-technology-radar-dashboard) also provides an optional SSH tunnel.

## HTTPS, DNS and network placement

The DNS A record for `6893.imfinethanku.me` points to c2. Nginx accepts ports 80 and 443, serves the ACME HTTP challenge path and redirects other HTTP requests to HTTPS. It forwards the app and WebSocket sessions to `127.0.0.1:8501`, preserving the public host and HTTPS scheme.

Oracle NSG `6893-c2-public-web` is attached only to c2's VNIC. Its stateful rules allow TCP destination ports 80 and 443 from `0.0.0.0/0`. The shared Security List and c0/c1 networking remain unchanged. Spark and the operational database stay private.

| Configuration | Repository source | Installed path |
| --- | --- | --- |
| Nginx site | [nginx/6893-radar.conf](nginx/6893-radar.conf) | `/etc/nginx/sites-available/6893-radar`, linked from `sites-enabled/6893-radar` |
| WebSocket map and connection zone | [nginx/00-6893-radar-common.conf](nginx/00-6893-radar-common.conf) | `/etc/nginx/conf.d/00-6893-radar-common.conf` |
| Initial HTTP-only bootstrap | [nginx/6893-radar-http.conf](nginx/6893-radar-http.conf) | Used only before the HTTPS certificate is available |
| Certificate and private key | Runtime files outside Git | `/etc/letsencrypt/live/6893.imfinethanku.me/` |
| Public Streamlit service override | [systemd/public-site.conf](systemd/public-site.conf) | `/etc/systemd/system/6893-web.service.d/public-site.conf` |
| Certificate deploy hook | [renew-nginx.sh](renew-nginx.sh) | `/etc/letsencrypt/renewal-hooks/deploy/6893-reload-nginx` |

Nginx uses one worker and caps active WebSocket sessions at eight to bound load on the 1 GB VM. This cap is not an eight-user capacity benchmark. Keep TLS keys outside the repository and mirror payloads.

### Certificate renewal

`certbot.timer` runs automatic renewal. The deploy hook runs `nginx -t` before reloading Nginx after a certificate is renewed. Port 80 remains available for ACME validation.

On c2, inspect the certificate and renewal service without printing key contents:

```sh
systemctl status certbot.timer nginx --no-pager
sudo certbot certificates
sudo nginx -t
```

Use the staging renewal check after certificate or DNS configuration changes:

```sh
sudo certbot renew --dry-run
```

From a local computer, check the public route independently:

```sh
curl -I http://6893.imfinethanku.me
curl --fail https://6893.imfinethanku.me/_stcore/health
```

The first request should redirect to HTTPS. The health response checks the web process, while a real browser check is needed to verify the WebSocket app.

## Public interface and private operations

The c2 public service sets `RADAR_PUBLIC_SITE=1`, uses the domain as its Streamlit browser address, and keeps CORS and XSRF protection enabled. Internal exception traces and developer toolbar actions are hidden. Filesystem paths, raw errors, budgets and operator recovery panels are omitted from public views. Model/source warnings, missing-data states, scientific checks and publication dates remain visible.

The optional c2 SSH tunnel reaches the same process and keeps public mode enabled. Use the SSH status and log commands below for private operations. To inspect full operator panels in a private browser session, use the temporary c0 dashboard fallback. Do not disable public mode on the process served by Nginx.

## Transfer and serving rules

`snapshot_sync.py` copies only explicit dashboard inputs: compact primary and study results, request-composition tables, research JSON, supplementary CSVs and saved health/state records. A received release contains `radar/`, `study/`, `research/`, `supplementary/`, `health.json` and `mirror_manifest.json`, with an optional research `state.json` and `daily_activity.json`. The daily artifact is built from the hash-bound primary daily data and cohort. The receiver validates its schema, source/cohort bindings, exact tool/date grid, NULL semantics and deterministic content fingerprint before accepting it. Missing optional inputs remain explicitly unavailable.

The transfer is limited to 128 MiB of file payload, 64 MiB per file and 96 files. The receiver checks paths, exact file sizes and hashes, nested manifests and semantic validation before advancing `current`. It retains three release directories. Raw archives, DuckDB files, fitted model binaries and provider credentials are excluded. The dedicated c0 transfer key is restricted to the receiver command and grants no interactive shell or forwarding. The publisher and web server need no personal Google credentials.

`RADAR_WEB_ROOT` pins all data used in one rerun to one verified received release. Every open view checks for changed verified content every 30 seconds, and a changed content fingerprint triggers a full rerun. The daily content hash excludes generation time, so a five-minute re-export heartbeat does not pretend that source data changed. Monitoring separately rereads the latest verified health record. `RADAR_WEB_STATUS_PATH` points to `sync_status.json`. The sidebar warns after a failed transfer or more than 15 minutes without a successful sync. Public labels distinguish data availability, forecast issue time and website synchronization. Transfer time does not replace source, health or forecast time. A source can be stale even when website synchronization succeeds.

This is an automatically updating dashboard over validated batch inputs. Collectors check ready jobs every 15 minutes, and providers have separate batch availability, refresh schedules and quotas. New raw data appears only after validation, publication and the next successful website transfer. Browser controls do not ask providers for current events. A daily contextual chart can be newer than the complete weekly inputs used by the forecast. The c0 coordinator checks completed primary-source fingerprints twice hourly and rebuilds validated daily data when source evidence changes, even if the eligible forecast week has not changed. The five-minute mirror delivers those validated results without waiting for the next weekly origin.

The service uses `MemoryHigh=650M`, `MemoryMax=700M`, a 256 MiB swap cap and one thread per numerical runtime. Web mode shares one immutable validated bundle through `cache_resource(max_entries=1)`. Display helpers copy selected outputs, and Tool explorer filters one tool before normalizing the wide source panel. Other caches remain bounded, and disconnected sessions expire after 30 seconds. Browser requests read saved results and do not query providers or fit models.

## Inspect normal operation

On c0:

```sh
systemctl status 6893-web-publish.timer --no-pager
systemctl list-timers 6893-web-publish.timer --no-pager
cat /var/lib/6893-web-publisher/publisher_status.json
sudo journalctl -u 6893-web-publish.service -n 60 --no-pager
```

On c2:

```sh
systemctl status 6893-web nginx certbot.timer --no-pager
sudo -u radar-web cat /var/lib/6893-web/sync_status.json
sudo -u radar-web readlink -f /var/lib/6893-web/current
curl --fail http://127.0.0.1:8501/_stcore/health
sudo journalctl -u 6893-web -n 60 --no-pager
sudo tail -n 60 /var/log/nginx/6893-radar-error.log
```

A healthy HTTP response proves the web process is responding. Check the dashboard's source dates, sync time and Monitoring view separately to assess data freshness.

## Trigger a transfer

On c0, invoke the installed publisher service:

```sh
sudo systemctl start 6893-web-publish.service
cat /var/lib/6893-web-publisher/publisher_status.json
```

This follows the same bounded exporter, restricted SSH receiver and acknowledgement checks as the timer. A failed attempt preserves c2's current verified copy. The receiver's failure record retains its last successful receive time when available. A successful transfer does not run collectors, cloud queries or model fitting.

## Roll back the website copy

To hold a rollback while investigating a source or transfer problem, first pause only the website publisher on c0:

```sh
sudo systemctl stop 6893-web-publish.timer
```

On c2, validate and switch to the retained previous release:

```sh
sudo -u radar-web /opt/6893-web/venv/bin/python \
  /opt/6893-web/app/web_deploy/snapshot_sync.py \
  --project /opt/6893-web/app rollback --root /var/lib/6893-web
sudo -u radar-web cat /var/lib/6893-web/sync_status.json
```

The browser detects the changed verified result copy on its next 30-second check. A manual refresh also reloads it. This changes only the website copy. c0's primary study, model cache, source data and published serving pointer remain unchanged. Resume delivery on c0 after the problem is resolved:

```sh
sudo systemctl start 6893-web-publish.timer
```

The next successful transfer can advance the website again. The timer is separate from collection, training and the primary publication scheduler.

## Temporary c0 dashboard fallback

If the c2 web service needs repair, temporarily start the retained backup unit on c0:

```sh
sudo systemctl start 6893-radar
```

From a local terminal with the [c0 SSH alias](../connection_guide.md), use a separate tunnel and open [localhost:18501](http://localhost:18501):

```sh
ssh -N -o ExitOnForwardFailure=yes -L 127.0.0.1:18501:127.0.0.1:8501 c0
```

Choose another local port if 18501 is occupied. The backup reads c0's published results and does not change models or start training. When c2 is restored, stop the temporary c0 dashboard and return to the public website:

```sh
sudo systemctl stop 6893-radar
```

Keep the c0 dashboard unit disabled. The HTTPS site on c2 remains the normal website endpoint. The fallback service reads the same c0 publication pipeline in private operator mode and does not put its panels behind the public proxy.
