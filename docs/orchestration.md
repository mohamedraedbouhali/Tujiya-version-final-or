# Orchestration with Prefect

Prefect schedules and watches the pipeline; **DVC stays the source of truth**. The flows of
[src/orchestration/](../src/orchestration/) only call the existing commands (`dvc repro`,
`python -m src.models...`, the API): they re-implement nothing, and running a command by hand
gives the same result as running it from a flow.

## Why Prefect on top of DVC

| Need | DVC alone | With Prefect |
|---|---|---|
| Reproduce only what changed | yes: hashes of deps and params in `dvc.lock` | unchanged: each task calls `dvc repro` |
| Run on a schedule | no (a person types `dvc repro`) | daily drift check, weekly data pipeline |
| History of every run, its logs and duration | no | UI at http://localhost:4200 |
| Retry what may succeed later (busy lock, service restarting) | no | `retries`, `retry_delay_seconds`, backoff, `retry_condition_fn` |
| Stop a step that hangs | no | `timeout_seconds` (and the command is killed) |
| Resume a failed run where it stopped | stages already done are skipped, but each `dvc repro` still starts, takes the lock and hashes the image folders | Retry on the run: the steps already done come from the task cache |
| Alert on data drift | no | `drift_check_flow` fails with a clear message |

## The flows

```mermaid
flowchart TB
  subgraph D["data_pipeline_flow (weekly)"]
    direction LR
    p["dvc repro prepare"] --> s["dvc repro spark_index ... spark_rag"]
    s --> v2["dvc repro prepare_detect_v2 prepare_classify_v2"]
    v2 --> e["dvc repro export_onnx"] --> ev["dvc repro evaluate"]
    ev --> m["dvc metrics show<br/>(optional)"] -.-> sum["summary"]
  end
  subgraph K["drift_check_flow (daily)"]
    direction LR
    g["GET /monitoring/drift<br/>(retries + backoff)"] --> r{"PSI of the statistics<br/>with KS p < ks_alpha"}
    r -- "< psi_warning" --> ok["Completed: ok"]
    r -- ">= psi_warning" --> w["Completed: warning"]
    r -- ">= psi_drift" --> f["Failed: DriftDetected"]
    g -.-> art["drift table artifact<br/>(optional)"]
  end
  subgraph R["retraining_flow (started by a person)"]
    direction LR
    rd["drift check<br/>(optional)"] --> rp["dvc repro prepare_*_v2"]
    rp --> rk{"Kaggle export?"}
    rk -- "no" --> stop["Completed:<br/>'run on Kaggle first'"]
    rk -- "yes" --> ri["import_kaggle<br/>(register + promote_if_better)"]
    ri --> rc["compare (table, optional)"]
    ri --> dec{"promoted?"}
    dec -- "no gain" --> none["Completed:<br/>nothing promoted"]
    dec -- "new champion" --> pub["registry publish<br/>(ONNX -> models/)"]
  end
  f -. "a person decides" .-> R
```

| Flow | File | Calls |
|---|---|---|
| `data_pipeline_flow` | [data_pipeline.py](../src/orchestration/data_pipeline.py) | one task per group of DVC stages: `dvc repro <stages>`; then `dvc metrics show` |
| `drift_check_flow` | [drift_check.py](../src/orchestration/drift_check.py) | `GET /monitoring/drift` of the API ([backend/app/drift.py](../backend/app/drift.py)); PSI and KS per statistic, alert when a statistic has PSI >= `drift.psi_drift` and KS p-value < `drift.ks_alpha` of [params.yaml](../params.yaml) |
| `retraining_flow` | [retraining.py](../src/orchestration/retraining.py) | `dvc repro prepare_detect_v2 prepare_classify_v2`, `python -m src.models.<detection\|classification>.import_kaggle`, `... .compare`, `python -m src.models.registry publish` |
| `demo_retry_flow` | [demo_retry.py](../src/orchestration/demo_retry.py) | nothing real: planned failures, for the demonstration only (below) |

**Drift rule.** A statistic is in drift when its PSI reaches `psi_drift` *and* its KS p-value is
below `ks_alpha` ([drift_check.py `shifted`](../src/orchestration/drift_check.py#L93-L108)), the
API's own definition, so the flow and the Monitoring page never disagree. PSI alone is noisy on
a window of 200 photos: on 200 genuine camera photos of the test split, `megapixels` (a handful of
camera resolutions) had PSI 0.309 with a KS p-value of 0.013, which is chance, not drift.

`drift_check_flow` never starts a retraining: drift on scanned photos may come from a new
camera or a bad batch, which a person must look at first. Training needs a GPU and runs on
Kaggle (module 1), so `retraining_flow` imports the Kaggle exports found in
`data/kaggle_exports/<detector|classifier>/` (or given as a parameter); without one it ends
**Completed** with the commands to run on Kaggle, not Failed. The promotion rule is the one of
the Model Registry ([src/models/registry.py](../src/models/registry.py) `promote_if_better`):
a candidate becomes champion only if it beats the champion by `registry.<model>.min_gain` on
the same comparison split; without a new champion nothing is published.

## Schedules

| Deployment | Flow | Schedule | Why |
|---|---|---|---|
| `drift-check/daily-drift` | `drift_check_flow` | `0 6 * * *`, every day at 06:00 | the API keeps a sliding window of the last 200 scanned photos |
| `data-pipeline/weekly-data` | `data_pipeline_flow` | `0 2 * * 0`, Sunday at 02:00 | the longest flow, at night; DVC skips what did not change |
| `retraining/manual-retraining` | `retraining_flow` | none (Run from the UI) | after a drift alert or a new Kaggle run |
| `demo-retry-flow/demo-retry` | `demo_retry_flow` | none | demonstration |

The times use `TUJYA_SCHEDULE_TZ` (default `UTC`). Schedules and deployments are declared in
[serve.py](../src/orchestration/serve.py).

## Error handling and resume

Every mechanism is in the code with a short comment that says why:

| Mechanism | Where | Why |
|---|---|---|
| `retries` + `retry_delay_seconds` with `exponential_backoff` and jitter | API call: [drift_check.py `fetch_drift_report`](../src/orchestration/drift_check.py#L49-L58) (10 s, 20 s, 40 s); DVC groups: [data_pipeline.py `repro_group`](../src/orchestration/data_pipeline.py#L84-L93) (30 s, 60 s, 120 s); publication: [retraining.py `publish_onnx`](../src/orchestration/retraining.py#L139-L147) (15 s, 30 s) | a restarting API, a busy DVC lock or an unreachable Spark / MLflow server usually come back within a minute |
| `retry_condition_fn` (retry only transient errors) | [common.py `retry_only_transient`](../src/orchestration/common.py#L144-L148), the `transient` flag of [errors.py](../src/orchestration/errors.py#L13-L15), set by [common.py `classify_failure`](../src/orchestration/common.py#L77-L85) from the command's output | a bug or bad data fails the same way on every attempt: retrying only wastes the delays. A 4xx of the API is not retried either |
| No retry on purpose | [retraining.py `import_kaggle_run`](../src/orchestration/retraining.py#L100-L112) | an import creates MLflow runs and a registered version: it is not idempotent, a second attempt would duplicate them |
| `timeout_seconds` | each DVC group (2 to 4 h, [data_pipeline.py `GROUPS`](../src/orchestration/data_pipeline.py#L39-L56)), API call 60 s, import 1 h, comparison and publication 30 min | a hung step must not block the schedule. A sync task runs in a worker thread that Prefect cannot interrupt (it logs a warning saying so), and it never kills a child process: [common.py `run_command`](../src/orchestration/common.py#L88-L141) gives the same deadline to the command and kills it |
| Flow `on_failure` hook | [common.py `write_failure_summary`](../src/orchestration/common.py#L201-L217), on every flow | a readable summary (flow, run, attempt, parameters, error, how to resume) in the run's logs and in `logs/orchestration/` (git-ignored) |
| Resume: `cache_key_fn` + `cache_expiration` | [common.py `same_flow_run_key`](../src/orchestration/common.py#L154-L167), used by [`repro_group`](../src/orchestration/data_pipeline.py#L94-L99) | see below |
| Optional steps (`allow_failure`, `return_state=True`) | [data_pipeline.py](../src/orchestration/data_pipeline.py#L147-L156) (`dvc metrics show`), [drift_check.py](../src/orchestration/drift_check.py#L171-L175) (artifact), [retraining.py](../src/orchestration/retraining.py#L169-L175) (drift check) and [L196-L207](../src/orchestration/retraining.py#L196-L207) (comparison table) | a report or a table helps reading the run but is not its result: its failure is logged as a warning and the flow goes on |
| Business exceptions | [errors.py](../src/orchestration/errors.py): `DriftDetected`, `KaggleRunMissing`, `DvcLockBusy`, `ServiceUnreachable`, `ApiUnavailable`, `ApiRequestRejected`, `CommandFailed`, `CommandTimeout` | the UI and the failure summary say what happened and what to do, instead of a bare `RuntimeError`; `KaggleRunMissing` is caught by the flow, which ends Completed |

**Resume of a failed run.** DVC already avoids redoing work: a stage whose dependencies and
parameters have the hashes recorded in `dvc.lock` is skipped. What DVC cannot avoid is starting:
each `dvc repro` loads the pipeline, takes the repository lock and hashes the dependencies,
which takes minutes on the C3PI image folders. The task cache removes that cost on a resume:
the cache key is *(flow run id, task, inputs)*, so when a failed run is retried (automatically
with the flow's `retries`, or with **Retry** in the UI) the groups that already succeeded in
this run return their stored result without starting a process, and the run continues at the
group that failed. A new run has a new key, so DVC decides again from `dvc.lock`; the entries
expire after two days (`cache_expiration`).

### Demonstration flow

`demo_retry_flow` ([demo_retry.py](../src/orchestration/demo_retry.py)) **exists only to show
these mechanisms** with failures that are certain to happen; it does no real work.

- `flaky-service-call` fails its first `flaky_failures` attempts (a fake 503), then succeeds:
  the task's retries, 2 s, 4 s and 8 s apart;
- `expensive-step` is cached per flow run: on a retry of the run it shows as *Cached*;
- `fragile-step` fails while the attempt of the flow run is at most `failing_attempts`. The flow
  has `retries=1`: with `failing_attempts=1` the run fails once and succeeds on its automatic
  retry; with `failing_attempts=2` both attempts fail, the `on_failure` hook writes its
  summary, and **Retry** in the UI (attempt 3) completes the run, the expensive step coming
  from the cache.

![Runs of the flows](screenshots/42-prefect-runs.jpg)

![A run that failed, was retried, then succeeded](screenshots/43-prefect-retried-run.jpg)

![Deployments and their schedules](screenshots/44-prefect-deployments.jpg)

![The retries of flaky-service-call, 2 s then 4 s apart](screenshots/45-prefect-task-retries.jpg)

### Runs recorded for the demonstration

| Run | Flow | Result |
|---|---|---|
| `asparagus-firefly` | `data_pipeline_flow` | Completed in 4 min 27 s: every group ran `dvc repro`, DVC skipped every stage (nothing changed) |
| `mystic-kraken`, `curious-centipede` | `drift_check_flow` | Completed, `insufficient`: the window was empty after a restart of the API |
| `fearless-snake` | `drift_check_flow` | **Failed**, `DriftDetected`: 45 resized copies of the dataset scanned instead of camera photos (megapixels PSI 8.7, sharpness PSI 3.3); the hook wrote its summary |
| `reasonable-manul` | `drift_check_flow` | Completed, `ok`: 200 camera photos of the test split |
| `quartz-ringtail` | `demo_retry_flow` | Completed on attempt 2 (automatic retry of the flow) |
| `daring-fossa` | `demo_retry_flow` (`failing_attempts=2`) | Failed after 2 attempts, then Retry: Completed on attempt 3, `expensive-step` *Cached* |
| `quirky-fossa` | `retraining_flow` | Completed, "Waiting for a Kaggle run": no export, nothing imported, the Registry untouched |

## Run it

1. Start the Prefect server (UI + API, SQLite database in the `prefect` volume) with the rest
   of the stack, or alone:

   ```bash
   docker compose up -d prefect        # http://localhost:4200 (PREFECT_PORT in .env)
   ```

2. Serve the deployments from the host (this process is the worker: it runs the flows where
   `dvc`, the data and the venvs are, and keeps the schedules running while it is up):

   ```powershell
   $env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
   $env:TUJYA_DVC = "dvc"              # or e.g. "uvx --from dvc==3.67.1 dvc"
   python -m src.orchestration.serve
   ```

3. Start a run from the UI (**Deployments**, then **Run**) or from another terminal:

   ```bash
   prefect deployment run drift-check/daily-drift
   prefect deployment run demo-retry-flow/demo-retry --param failing_attempts=2
   ```

   A flow also runs once without deployment: `python -m src.orchestration.drift_check`.

| Variable | Default | Used by |
|---|---|---|
| `PREFECT_API_URL` | none (an ephemeral local server) | every flow: `http://127.0.0.1:4200/api` to record runs in the UI |
| `TUJYA_DVC` | `dvc` | command that starts DVC |
| `TUJYA_API_URL` | `http://127.0.0.1:8000` | drift check |
| `TUJYA_TRAIN_PYTHON` | the current Python | import, comparison, publication (e.g. `.venv-train\Scripts\python.exe`) |
| `TUJYA_SCHEDULE_TZ` | `UTC` | schedules |
| `TUJYA_ORCHESTRATION_LOG_DIR` | `logs/orchestration` | failure summaries |

The Spark stages need the cluster when they really run
(`docker compose --profile spark up -d spark-master spark-worker`); unchanged, DVC skips them
without contacting it. Tests: `python -m pytest tests/orchestration` (a temporary Prefect
server, every command and HTTP call replaced by fakes).

## Limits

- **Local and single machine.** The server, the worker (`serve`) and the flows run on one PC;
  the schedules only fire while `python -m src.orchestration.serve` is running. No work pool,
  no distributed workers, no high availability. The SQLite database suits one user; a team
  would move it to PostgreSQL.
- **Training is not orchestrated end to end.** It runs on Kaggle GPUs: `retraining_flow`
  prepares the datasets and imports what Kaggle produced, but a person still starts the Kaggle
  notebook and downloads its export.
- **No notification channel.** A drift alert is a Failed run in the UI with its message and a
  summary file; there is no e-mail or chat message.
- **The drift window is in the API's memory.** After a restart of the backend the window is
  empty, so the next check says `insufficient` until enough photos are scanned.
- **Two schedulers would collide.** DVC takes one repository lock: a manual `dvc repro` during a
  scheduled run makes the flow wait and retry (`DvcLockBusy`), up to three times.
