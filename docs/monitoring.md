# Monitoring

Tujya is monitored at two levels:

| Level | Question it answers | Where |
|---|---|---|
| **Model** | Do the photos people scan still look like the photos the models were tested on? | drift monitor of the API ([backend/app/drift.py](../backend/app/drift.py)): KS test and PSI per statistic, `GET /monitoring/drift`, Monitoring page, Prefect drift flow, Prometheus gauges and alert |
| **System** | Is the service up, fast, and what does it cost in CPU and memory? How long do the models take, how confident are they? | Prometheus metrics of the API (`GET /metrics`, [backend/app/metrics.py](../backend/app/metrics.py)), Prometheus at http://localhost:9090, Grafana at http://localhost:3000 |

Each prediction also writes structured JSON logs with a correlation id
([backend/app/logs.py](../backend/app/logs.py)), described [below](#structured-logs).

```mermaid
flowchart LR
  user["Browser / client"] --> be["backend :8000<br/>scan, predict, chat"]
  be -- "8 numbers per photo" --> dm["drift monitor<br/>window of 200 photos"]
  be --> logs["JSON logs on stdout<br/>(docker compose logs)"]
  be --> act[("activity_events<br/>(PostgreSQL, audit)")]
  dm --> api["GET /monitoring/drift<br/>Monitoring page, Prefect"]
  dm --> met["GET /metrics"]
  be --> met
  prom["prometheus :9090<br/>scrape every 15 s<br/>alert rules"] -- "private network" --> met
  prom -. "also scrapes" .-> other["qdrant, grafana,<br/>registry, itself"]
  graf["grafana :3000<br/>dashboard Tujya"] --> prom
```

## Model monitoring: data drift

The API keeps the eight statistics of the last 200 scanned photos (brightness, contrast,
sharpness, megapixels, aspect ratio, pills found, mean detector confidence, mean classifier
confidence), never the photo itself. Each statistic of the window is compared with 600
reference photos of the validation split (DVC stage `drift_reference`):

- the two-sample **Kolmogorov-Smirnov test** says whether the difference is real: p-value under
  `drift.ks_alpha` = 0.01;
- the **Population Stability Index** says whether it is large: `drift.psi_warning` = 0.1,
  `drift.psi_drift` = 0.25 ([params.yaml](../params.yaml)).

A statistic **drifts** when both hold (PSI >= `psi_drift` and KS p < `ks_alpha`); PSI alone
is noisy on 200 photos ([orchestration.md](orchestration.md#the-flows)). The same rule is used
by `GET /monitoring/drift`, the Monitoring page of the app, the Prefect `drift_check_flow` and
the Prometheus alert `DataDriftDetected`, so they never disagree. The method, its scenarios and
their results: [module1/README.md](module1/README.md#8-data-drift-monitoring) and
[module1/results.md](module1/results.md#data-drift-monitor).

For Prometheus, the API turns the drift report into gauges at each scrape: one PSI and one KS
p-value per statistic (label `statistic`), the three thresholds, the window size and the
status. A gauge is absent while the window has fewer than 30 photos (no test is run).

## System monitoring: Prometheus and Grafana

`GET /metrics` of the API answers in the Prometheus text format, **without sign-in**: it is only
reachable from the private Docker network (`http://backend:8000/metrics`, where Prometheus
scrapes it) and from this machine (`http://127.0.0.1:8000/metrics`; every published port is bound
to `127.0.0.1`). The web site on port 8080 does not forward it (nginx only forwards `/api`,
`/docs`, `/health`, `/model/metadata` and `/monitoring/drift`).

| Service | Image | Address | Data |
|---|---|---|---|
| `prometheus` | `prom/prometheus:v3.17.0` | http://localhost:9090 | `prometheus` volume, 15 days (`PROMETHEUS_RETENTION`) |
| `grafana` | `grafana/grafana:13.4.0` | http://localhost:3000 | `grafana` volume |

Everything is versioned, nothing is configured by hand in a UI:

| File | Role |
|---|---|
| [infra/prometheus/prometheus.yml](../infra/prometheus/prometheus.yml) | scrape every 15 s: `backend:8000/metrics`, Prometheus, Grafana, Qdrant, the registry |
| [infra/prometheus/rules/tujya.yml](../infra/prometheus/rules/tujya.yml) | alert rules |
| [infra/prometheus/tests/tujya_test.yml](../infra/prometheus/tests/tujya_test.yml) | unit tests of the rules (`promtool test rules`) |
| [infra/grafana/provisioning/](../infra/grafana/provisioning/) | the Prometheus datasource and the dashboard provider |
| [infra/grafana/dashboards/tujya.json](../infra/grafana/dashboards/tujya.json) | the "Tujya" dashboard (home page of Grafana) |

Grafana gives **anonymous access with the Viewer role**, for the demo: its port is bound to
`127.0.0.1`, so only this machine reaches it. The `admin` account (password
`GRAFANA_ADMIN_PASSWORD`, development default `admin`) is only needed to explore; the
provisioned dashboard cannot be overwritten from the UI (change the JSON file instead). The prod
overlay turns anonymous access off and requires the password ([delivery.md](delivery.md)).

```bash
docker compose up -d prometheus grafana       # with the rest of the stack: docker compose up -d
```

### Metrics exposed

System and API:

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `tujya_http_requests_total` | counter | `route`, `code` | requests answered, per route template and HTTP status |
| `tujya_http_request_duration_seconds` | histogram | `route` | time to answer, whole body (a streamed chat answer to its end) |
| `tujya_http_requests_in_progress` | gauge | | requests being answered |
| `process_cpu_seconds_total`, `process_resident_memory_bytes`, `process_virtual_memory_bytes`, `process_open_fds`, `process_max_fds`, `process_start_time_seconds` | from the client | | the API process (Linux `/proc`: in the container) |
| `python_gc_*`, `python_info` | from the client | | garbage collector, Python version |
| `tujya_build_info` | gauge | `version` | version of the API |

Model:

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `tujya_inference_seconds` | histogram | `task`, `model`, `version` | model time of one photo: `detect`, `classify` (all the pills of the photo), `ocr` |
| `tujya_prediction_confidence` | histogram | `task`, `model`, `version` | top-1 probability of the classifier, one observation per pill |
| `tujya_scans_total` | counter | `route` | photos run through the models (`/api/scan`, `/predict`, `/predict/visualize`) |
| `tujya_scan_confirmations_total` | counter | `route` | scans of the app (`/api/scan`) with a pill under the confirmation threshold (0.85): the app asks the user to pick from the top 5 (`/predict` asks nothing) |
| `tujya_scan_refusals_total` | counter | `route` | photos refused as neither a pill nor a medicine box (off topic) |
| `tujya_chat_answers_total` | counter | `model`, `version` | chat answers (LLM, prompt version) |
| `tujya_chat_safety_refusals_total` | counter | `model`, `version` | answers refused by the safety step (dose question, no source) |
| `tujya_model_info` | gauge | `task`, `model`, `version` | models loaded (MLflow Registry name and version), after the first scan |
| `tujya_drift_psi`, `tujya_drift_ks_pvalue` | gauge | `statistic` | PSI and KS p-value of each photo statistic |
| `tujya_drift_psi_drift_threshold`, `tujya_drift_psi_warning_threshold`, `tujya_drift_ks_alpha` | gauge | | thresholds of params.yaml, as loaded with the reference |
| `tujya_drift_status` | gauge | | -1 no reference, 0 too few photos, 1 ok, 2 warning, 3 drift |
| `tujya_drift_window_photos`, `tujya_drift_photos_seen` | gauge | | photos in the window, photos added since the start |

The counters whose labels are known at start-up (the three scan routes, the LLM and its prompt
version) start at 0: a series that first appears at 1 is invisible to `increase()`, and the
first event after a restart would be missed by the dashboard.

**Privacy.** No health data in a metric, a label or a log line: never the predicted class, a
medicine or ingredient name, the photo or its file name, the question asked or the answer.
Labels are limited to `route` (the route **template**, such as `/api/pills`, never the URL and
its query string), `code`, `task`, `model`, `version`, and `statistic` on the drift gauges, whose
eight values are fixed by `FEATURES` in [drift.py](../backend/app/drift.py). A path that no route
answers is counted under `route="unmatched"`. The rule is written in
[metrics.py](../backend/app/metrics.py) and [logs.py](../backend/app/logs.py) and tested
explicitly ([backend/tests/test_observability.py](../backend/tests/test_observability.py),
[tests/agent/test_chat_observability.py](../tests/agent/test_chat_observability.py)): after
scans of known pills and a search for a medicine, none of their names appears in `/metrics` or
in the logs.

### Alerts

Shown in the **Alerts** tab of Prometheus (http://localhost:9090/alerts) and counted on the
dashboard. There is no Alertmanager: nobody is paged.

| Alert | Condition | For | Severity |
|---|---|---|---|
| `DataDriftDetected` | `tujya_drift_psi >= tujya_drift_psi_drift_threshold` **and** `tujya_drift_ks_pvalue < tujya_drift_ks_alpha`, same `statistic` | 5 min | warning |
| `BackendDown` | `up{job="backend"} == 0` (the scrape fails) | 1 min | critical |

The drift rule never hard-codes 0.25 or 0.01: the API exports the thresholds of params.yaml (as
loaded with the drift reference), and `tests/test_monitoring_stack.py` checks that they are the
values of params.yaml. The alert carries the label `statistic`, so it says which one drifts.

The rules have unit tests that `tests/test_monitoring_stack.py` runs (Docker needed):
brightness drifting stays *pending* at 4 minutes and fires at 6; a large PSI with a KS p-value
of 0.5 never fires; a drift that ends after 3 minutes never fires; the backend down fires after
1 minute.

```bash
docker run --rm -v "$PWD/infra/prometheus:/etc/prometheus:ro" --entrypoint promtool \
  prom/prometheus:v3.17.0 test rules /etc/prometheus/tests/tujya_test.yml
```

**On the running stack**, the existing drift demo sends 200 darkened test photos to `/predict`
(only the in-memory window changes; served models and data are untouched):

```powershell
$env:PYTHONPATH = "backend;."
python -m src.data.drift_demo --api http://127.0.0.1:8000 --only dark   # window -> drift
# Prometheus: DataDriftDetected pending (yellow), firing (red) after 5 minutes
# then, as administrator: Monitoring page > Reset, or POST /monitoring/drift/reset
```

![Alerts of Prometheus, the drift alert firing](screenshots/47-prometheus-alerts.jpg)

### The Grafana dashboard

http://localhost:3000 opens the **Tujya** dashboard (refreshed every 15 s, last hour):

| Row | Panels |
|---|---|
| Service health | `up` of the API, Prometheus, Grafana, Qdrant and the registry; alerts firing; models served (Registry name and version) |
| API traffic and errors | requests per second per route (probes excluded), responses per status code, 5xx ratio |
| API latency | p50 and p95 per route, over 5 minutes |
| API process resources | CPU (cores used), resident memory, open files and requests in progress |
| Model inference | p50 / p95 inference time per task, model and version; photos scanned per minute |
| Confidence and confirmations | p10 / p50 of the top-1 confidence; share of scans asking for a confirmation and of photos refused; counts of scans, confirmations, chat answers and safety refusals |
| Data drift of the scanned photos | PSI per statistic with the `psi_drift` and `psi_warning` thresholds as dashed lines; KS p-value per statistic (log scale) with `ks_alpha`; drift status; photos in the window |

![The Tujya dashboard after scans, chat questions and the dark drift demo](screenshots/46-grafana-dashboard.jpg)

## Structured logs

The API writes **one JSON object per line on standard output** (no log file; Docker keeps them:
`docker compose logs backend`). Every line has `timestamp` (UTC), `level`, `logger`,
`message` and `request_id`. The id is the client's `X-Request-ID` when it is short and plain
(letters, digits, `.`, `_`, `-`, 64 characters at most), otherwise a new random one; it is sent
back in the `X-Request-ID` response header and is on every line of the request, so
`docker compose logs backend | Select-String <id>` gives the whole request.

- every request: one `request` line with `method`, `route` (template), `code`, `duration_ms`
  (it replaces uvicorn's access log, which has neither the template nor the id);
- every model run of a scan: one `prediction` line per model with `task`, `model`,
  `model_version` (MLflow Registry), `model_sha256` (first 12 characters of the served file's
  sha256, as in `models.json`), `inference_ms`, `pills` (found), `confidence` (rounded to 2
  decimals: mean detector confidence for `detect`, the lowest top-1 probability of the photo for
  `classify`), `needs_confirmation` (on `/api/scan`; `null` on `/predict`, which asks nothing);
- every chat answer: one `chat` line with the LLM, the prompt version, `total_ms`, the number of
  citations and whether the safety step refused it.

Same privacy rule as the metrics: never the class, a medicine, the photo, its file name or the
question. A real scan (log of the backend container):

```json
{"timestamp": "2026-12-16T09:50:12.444+00:00", "level": "INFO", "logger": "tujya.api", "message": "prediction", "request_id": "a57065ebb5c0499c9a69dd018a9b11c0", "event": "prediction", "route": "/api/scan", "task": "detect", "model": "tujya-pill-detector", "model_version": "9", "model_sha256": "395ee5759c68", "inference_ms": 185.4, "pills": 1, "confidence": 0.95, "needs_confirmation": null}
{"timestamp": "2026-12-16T09:50:12.445+00:00", "level": "INFO", "logger": "tujya.api", "message": "prediction", "request_id": "a57065ebb5c0499c9a69dd018a9b11c0", "event": "prediction", "route": "/api/scan", "task": "classify", "model": "tujya-pill-classifier", "model_version": "8", "model_sha256": "61d6bc0b246c", "inference_ms": 53.1, "pills": 1, "confidence": 0.91, "needs_confirmation": false}
{"timestamp": "2026-12-16T09:50:12.445+00:00", "level": "INFO", "logger": "tujya.api", "message": "prediction", "request_id": "a57065ebb5c0499c9a69dd018a9b11c0", "event": "prediction", "route": "/api/scan", "task": "ocr", "model": "rapidocr", "model_version": "3.10.0", "model_sha256": null, "inference_ms": 2056.1, "pills": 1, "confidence": null, "needs_confirmation": null}
{"timestamp": "2026-12-16T09:50:12.456+00:00", "level": "INFO", "logger": "tujya.api", "message": "request", "request_id": "a57065ebb5c0499c9a69dd018a9b11c0", "event": "request", "method": "POST", "route": "/api/scan", "code": 200, "duration_ms": 2717.8}
```

`TUJYA_LOG_FORMAT=text` gives readable lines instead (the dev overlay, with `TUJYA_LOG_LEVEL=DEBUG`).

**Who does what.** The four records do not replace one another:

| Record | Holds | Kept | Read by |
|---|---|---|---|
| JSON logs (stdout) | each request and model run: timings, model identity, request id | as long as Docker keeps the container's logs | the operator, to follow one request or a failure |
| `activity_events` table ([app/activity.py](../backend/app/activity.py)) | who did what and when (sign-in, scan, chat, report, admin action), no content | `activity_retention_days` (180) | the admin pages (Activity, usage): the audit trail |
| Prometheus | aggregate numbers over time | 15 days | Grafana, the alerts |
| MLflow | experiments, Registry versions and aliases, drift demo runs | permanent | model selection and promotion |

## Opening each interface, and what to show

| Interface | Address | What to show |
|---|---|---|
| Raw metrics | http://127.0.0.1:8000/metrics | `tujya_http_requests_total{route="/api/scan",code="200"}`, `tujya_inference_seconds_bucket`, `tujya_drift_psi{statistic="brightness"}`, `process_resident_memory_bytes`: numbers and model versions only |
| Prometheus targets | http://localhost:9090/targets | the five targets `UP` (backend, prometheus, grafana, qdrant, registry), last scrape a few seconds ago |
| Prometheus query | http://localhost:9090/query | `histogram_quantile(0.95, sum by (le, task) (rate(tujya_inference_seconds_bucket[5m])))`, `tujya_drift_psi` |
| Prometheus alerts | http://localhost:9090/alerts | the two rules; after the dark demo, `DataDriftDetected` pending then firing with `statistic="brightness"` |
| Grafana | http://localhost:3000 | the Tujya dashboard: traffic, p50 / p95, inference per model version, confirmation rate, PSI above its dashed threshold |
| Logs | `docker compose logs -f backend` | the `prediction` lines of a scan and their common `request_id`, also in the response header |
| Drift report | http://localhost:8080/monitoring (or `GET /monitoring/drift`) | the same PSI and KS values as the gauges |

The admin dashboard of the app links to Prometheus, Grafana, Prefect and the registry (section
*Tools*).

## Limits

- **One machine.** Prometheus, Grafana and the API run on the same PC: if the machine stops,
  so does the monitoring. A real deployment would monitor from outside (another host or a
  managed service) and scrape several API replicas.
- **No Alertmanager.** Alerts are visible in Prometheus and on the dashboard; nobody is
  notified (no e-mail, no chat message, no paging, no silencing or grouping).
- **Short retention.** 15 days of time series in a local volume (7 in staging, 30 in prod
  overlays), no long-term storage or downsampling, no backup.
- **Not every service has metrics.** PostgreSQL, MLflow, Ollama and Prefect expose no
  Prometheus endpoint here (no exporter added); their Docker healthchecks cover them, and the
  dashboard only shows `up` for the services that do. No host or container metrics (cAdvisor,
  node exporter): CPU and memory are those of the API process.
- **The drift window is in memory.** A restart of the backend empties it (the gauges go back
  to "too few photos"), and 200 photos are needed before a drift can be measured on a quiet day.
- **Process metrics need Linux.** They come from `/proc`: present in the container and in CI,
  absent when the API runs directly on Windows.
- **Logs stay with Docker.** No log shipping or search engine (Loki, ELK): `docker compose logs`
  only, and they disappear with the container.
