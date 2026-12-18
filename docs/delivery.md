# Delivery: images, registry, environments and rollback

How a version of Tujya is packaged, where its images are kept, how the same version runs in
dev, staging and prod, and how to go back to the previous one.

```mermaid
flowchart LR
  git["Git checkout<br/>tag v6.3.0-monitoring"] --> push["python tools/push_images.py<br/>build + tag + push"]
  push --> reg[("registry :5001<br/>tujya-backend, tujya-frontend<br/>:v6.3.0-monitoring, :latest")]
  dev["dev overlay<br/>builds locally"] -.-> git
  reg -- "TUJYA_VERSION" --> stg["staging overlay"]
  reg -- "same tag, promoted" --> prd["prod overlay"]
  mlf["MLflow Model Registry<br/>alias served"] -- "registry publish" --> models[("models/<br/>ONNX + models.json")]
  models --> stg
  models --> prd
```

Two things are versioned separately, so there are two rollbacks: the **application** (code in
the Docker images, tagged with the Git version) and the **models** (ONNX files published from
the MLflow Model Registry into `models/`, mounted read-only into the backend).

## Local Docker registry

Service `registry` of [docker-compose.yml](../docker-compose.yml): image `registry:2.8.3`,
http://localhost:5001 (bound to `127.0.0.1`), images in the `registry` volume. It has no web
page; its API lists what was pushed:

```bash
docker compose up -d registry
curl http://127.0.0.1:5001/v2/_catalog                     # {"repositories":["tujya-backend","tujya-frontend"]}
curl http://127.0.0.1:5001/v2/tujya-backend/tags/list      # every version pushed, and latest
```

[tools/push_images.py](../tools/push_images.py) builds, tags and pushes both app images (only
the Python standard library; tests in
[tools/tests/test_push_images.py](../tools/tests/test_push_images.py)):

```bash
python tools/push_images.py --dry-run     # the docker commands, nothing run
python tools/push_images.py               # build, tag and push backend and frontend
python tools/push_images.py --only backend
```

Each image gets the Git version of the checkout (`git describe --tags --always`:
`v6.3.0-monitoring` on the release tag, `v6.3.0-monitoring-2-gabc1234` two commits later) **and**
`latest`, plus the OCI labels `org.opencontainers.image.version` and `.revision` (the commit).
A tree with uncommitted changes is refused, because its tag would not describe the image
(`--allow-dirty` tags it `<version>-dirty`). Docker allows plain HTTP for a registry on
`localhost`, so no TLS is needed on this machine.

**Honest limit: the CI does not push.** GitHub Actions runs on GitHub's machines, which cannot
reach a registry bound to `127.0.0.1` on this PC. The CI
([docker-build.yml](../.github/workflows/docker-build.yml)) therefore keeps building and
smoke-testing the images without pushing them (`push: false`, read-only permissions). For a
real production, the images would be pushed by the CI to a hosted registry such as GitHub
Container Registry (`ghcr.io/<owner>/tujya-backend:<version>`), and the hosts would pull from
there; the overlays only need `TUJYA_REGISTRY=ghcr.io/<owner>`.

## Environments

Three overlay files are laid over the base [docker-compose.yml](../docker-compose.yml) with
`-f` ([infra/compose/](../infra/compose/)):

| | dev | staging | prod |
|---|---|---|---|
| File | [docker-compose.dev.yml](../infra/compose/docker-compose.dev.yml) | [docker-compose.staging.yml](../infra/compose/docker-compose.staging.yml) | [docker-compose.prod.yml](../infra/compose/docker-compose.prod.yml) |
| App images | built from the checkout (`pull_policy: build`) | `localhost:5001/tujya-*:${TUJYA_VERSION}` from the registry, never built (`build: !reset`) | the same tag, promoted from staging |
| `TUJYA_VERSION` | not used | required (no default) | required (no default) |
| Logs of the API | text, `DEBUG` | JSON, `INFO` | JSON, `INFO` |
| Restart policy | `unless-stopped` (base) | `always` | `always` |
| Debug tools | Adminer, Swagger | Adminer only with `--profile debug` | Adminer only with `--profile debug` |
| Demo account | yes | yes (tested by hand) | no (`TUJYA_SEED_DEMO_USER=false`) |
| Passwords | development defaults | development defaults | `TUJYA_ADMIN_PASSWORD` and `GRAFANA_ADMIN_PASSWORD` required |
| Grafana | anonymous viewer | anonymous viewer | sign-in only |
| Prometheus retention | 15 days | 7 days | 30 days |

Commands (PowerShell; in bash, `TUJYA_VERSION=... docker compose ...`):

```powershell
# dev: the stack of this machine, built from the checkout, readable logs
docker compose -f docker-compose.yml -f infra/compose/docker-compose.dev.yml up -d --build

# staging: the images of one version, from the registry
python tools/push_images.py                              # once per version, clean checkout
$env:TUJYA_VERSION = "v6.3.0-monitoring"
docker compose -f docker-compose.yml -f infra/compose/docker-compose.staging.yml up -d

# prod: the version validated in staging, with the required passwords
$env:TUJYA_VERSION = "v6.3.0-monitoring"
$env:TUJYA_ADMIN_PASSWORD = "<strong password>"
$env:GRAFANA_ADMIN_PASSWORD = "<strong password>"
docker compose -f docker-compose.yml -f infra/compose/docker-compose.prod.yml up -d

# check the merged file without starting anything (never prints .env: it reads .env.example)
docker compose --env-file .env.example -f docker-compose.yml -f infra/compose/docker-compose.prod.yml config --quiet
```

**Validated with `docker compose ... config` only.** These overlays keep the project name
(`COMPOSE_PROJECT_NAME`) of the base file. Starting a second, separate stack (another project
name) would create **empty volumes** (PostgreSQL, Qdrant, Ollama models, MLflow artifacts):
everything would have to be loaded and indexed again, and its ports would clash with the
running stack. So on this machine the overlays were checked with `docker compose config`
(merged result, image tags, required variables) and never started next to the running stack;
[tests/test_monitoring_stack.py](../tests/test_monitoring_stack.py) checks the merged result
of each one. On real staging and prod hosts, each environment has its own volumes, filled once
like a first installation (`dvc pull`, `python -m src.models.registry publish`, the RAG index:
[README.md](../README.md#installation-one-command)).

## Rollback

### (a) Rollback of a model

The served models are chosen by the alias `served` in the MLflow Model Registry
(http://localhost:5000, models `tujya-pill-detector` and `tujya-pill-classifier`), published as
ONNX files into `models/` with their `models.json` (version, aliases, sha256), and loaded by the
backend on its first scan. Example: the detector v9 misbehaves, go back to v8.

1. See the versions and the aliases (training venv `.venv-train`, as for the first publish):

   ```powershell
   $env:MLFLOW_TRACKING_URI = "http://127.0.0.1:5000"
   python -c "from mlflow import MlflowClient; m = MlflowClient().get_registered_model('tujya-pill-detector'); print(m.aliases)"
   # {'champion': '9', 'served': '9'}
   ```

2. Move `served` to the previous version (or in the MLflow UI: Models > tujya-pill-detector >
   Version 8 > Aliases > add `served`):

   ```powershell
   python -c "from mlflow import MlflowClient; MlflowClient().set_registered_model_alias('tujya-pill-detector', 'served', '8')"
   ```

3. Publish the versions that hold `served`:

   ```powershell
   python -m src.models.registry publish --alias served --exact
   ```

   `--alias served --exact` publishes exactly the version holding `served`. Without it,
   `publish` serves the `champion`, or its FP16 / INT8 variant when `served` is one of them
   ([src/models/registry.py](../src/models/registry.py) `served_version`): an older `served`
   version that is not a variant of the champion would be ignored.

4. Restart the backend, which loads the new files on its next scan:

   ```powershell
   docker compose restart backend
   ```

5. Check what is served now:

   ```powershell
   curl.exe -s http://127.0.0.1:8000/health          # models[]: task, version, aliases, sha256
   curl.exe -s http://127.0.0.1:8000/model/metadata  # detector.version, detector.sha256, metrics
   (Get-FileHash models/detector.onnx -Algorithm SHA256).Hash.ToLower()   # the same sha256
   ```

   After the first scan, Grafana (*Models served*) shows `tujya-pill-detector` version 8, and
   every `prediction` log line has `"model_version": "8"` and the first 12 characters of the
   new sha256 ([monitoring.md](monitoring.md#structured-logs)).

To go forward again: give `served` back to the champion (step 2 with `'9'`), publish, restart.
The files of `models/` are DVC outputs: after a rollback `dvc status` reports them as changed
until the champion is published again (or until `dvc commit`, if the rollback is meant to last).

### (b) Rollback of the application

The registry keeps every pushed version of both images. List them, then restart on the
previous tag; the volumes (accounts, medicine tables, RAG index, models) are not touched.

```powershell
curl.exe -s http://127.0.0.1:5001/v2/tujya-backend/tags/list
# {"name":"tujya-backend","tags":["latest","v6.2.0-orchestration-21-g0441072","v6.3.0-monitoring"]}

# staging or prod: the same command as the deployment, with the previous version
$env:TUJYA_VERSION = "v6.2.0-orchestration-21-g0441072"
docker compose -f docker-compose.yml -f infra/compose/docker-compose.prod.yml up -d backend frontend

# the base stack of this machine: point its image variables at the registry
$env:BACKEND_IMAGE = "localhost:5001/tujya-backend:v6.2.0-orchestration-21-g0441072"
$env:FRONTEND_IMAGE = "localhost:5001/tujya-frontend:v6.2.0-orchestration-21-g0441072"
docker compose up -d --no-build --no-deps backend frontend
```

Check:

```powershell
docker inspect tujia2-backend-1 --format '{{.Config.Image}} {{index .Config.Labels "org.opencontainers.image.version"}}'
curl.exe -s http://127.0.0.1:8000/health            # status ok, the models still served (version, sha256)
curl.exe -s http://127.0.0.1:8000/model/metadata
```

(the container name starts with your `COMPOSE_PROJECT_NAME`). To go forward again: the same
command with the newer tag. An application rollback does not change the models, and a model
rollback does not change the images: each can be undone alone.
