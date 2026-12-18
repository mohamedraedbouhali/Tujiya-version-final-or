# Architecture

Tujya is one web application built from the work of two modules: a vision pipeline that
identifies pills (module 1, MLOps) and a cited RAG agent that answers questions about them
(module 2, AI engineering). Everything runs locally with Docker Compose; every published port
is bound to `127.0.0.1`.

## Services

```mermaid
flowchart LR
  user["Browser"] --> fe["frontend<br/>nginx + React<br/>:8080"]
  fe -- "/api, /docs" --> be["backend<br/>FastAPI<br/>:8000"]
  be --> onnx["ONNX Runtime<br/>detector + classifier<br/>(models/)"]
  be --> pg[("postgres + pgvector<br/>:5432<br/>accounts, medicine tables")]
  be --> qd[("qdrant<br/>:6333<br/>RAG chunks")]
  be --> ol["ollama<br/>:11434<br/>qwen2.5:3b, bge-m3"]
  mlf["mlflow<br/>:5000<br/>tracking + Model Registry"] -. "registry publish<br/>(ONNX files)" .-> onnx
  init1["pharma-init<br/>(one-shot)"] --> pg
  init2["rag-init<br/>(one-shot)"] --> qd
  spark["spark-master / spark-worker<br/>:8090 / :8091<br/>(profile spark)"] -. "DVC stages" .-> data[("data/ (DVC)")]
  data --> init1
  data --> init2
  pf["prefect<br/>:4200<br/>runs, schedules (UI + API)"] -. "flows on the host:<br/>dvc repro, GET /monitoring/drift" .-> data
  pf -.-> be
  prom["prometheus<br/>:9090<br/>metrics, alert rules"] -- "GET /metrics<br/>every 15 s" --> be
  graf["grafana<br/>:3000<br/>dashboard Tujya"] --> prom
  reg[("registry<br/>:5001<br/>app images by version")] -. "staging / prod pull" .-> be
  reg -.-> fe
```

| Service | Image | Host address | Role |
|---|---|---|---|
| `frontend` | [frontend/Dockerfile](../frontend/Dockerfile) (Vite build, nginx) | http://localhost:8080 | web app; proxies `/api`, `/docs`, `/openapi.json` to the backend |
| `backend` | [backend/Dockerfile](../backend/Dockerfile) | http://localhost:8000 (Swagger: `/docs`) | FastAPI: scan, interactions, chat, documents, accounts |
| `postgres` | `pgvector/pgvector:pg16` | localhost:5432 | accounts, medicine tables, MLflow store |
| `mlflow` | [infra/mlflow/Dockerfile](../infra/mlflow/Dockerfile) | http://localhost:5000 | experiment tracking, Model Registry, Prompt Registry |
| `adminer` | `adminer:6.3.1` | http://localhost:8081 | web UI of PostgreSQL (login below) |
| `qdrant` | `qdrant/qdrant:v1.20.0` | http://localhost:6333/dashboard | vector index of the RAG (dense + BM25 sparse); the bare port only returns a JSON version string |
| `ollama` | `ollama/ollama:0.40.12` | http://localhost:11434 | local LLM and embeddings (GPU when available) |
| `pharma-init` | backend image | none | reloads the medicine tables from `data/processed/pharma`, then exits |
| `rag-init` | backend image | none | pulls the Ollama models and indexes the corpus in Qdrant, then exits |
| `spark-master`, `spark-worker` | [infra/spark](../infra/spark/) | http://localhost:8090, :8091 (job UI :4040) | PySpark jobs, only with `--profile spark` |
| `prometheus` | `prom/prometheus:v3.17.0` | http://localhost:9090 | scrapes the API's `/metrics` (and Qdrant, Grafana, the registry) every 15 s, evaluates the alerts `DataDriftDetected` and `BackendDown` ([monitoring.md](monitoring.md)) |
| `grafana` | `grafana/grafana:13.4.0` | http://localhost:3000 | the provisioned "Tujya" dashboard, anonymous viewer ([monitoring.md](monitoring.md)) |
| `registry` | `registry:2.8.3` | http://localhost:5001 | local Docker registry of the backend and frontend images, by Git version ([delivery.md](delivery.md)) |
| `prefect` | `prefecthq/prefect:3.9.8-python3.12` | http://localhost:4200 | orchestrator: stores and shows the runs of the flows (SQLite in the `prefect` volume); the flows run on the host with `python -m src.orchestration.serve` ([orchestration.md](orchestration.md)) |

Both databases in the browser:

- PostgreSQL: http://localhost:8081 (Adminer). System `PostgreSQL`, Server `postgres`,
  Username `tujya`, Password: the value of `POSTGRES_PASSWORD` in `.env` (default `tujya`),
  Database `tujya` (app tables) or `mlflow` (MLflow tracking).
- Qdrant: http://localhost:6333/dashboard (the bare port only returns a JSON version string).

The admin dashboard links to MLflow, Qdrant, Adminer, Swagger, the Spark UI, Prefect, Grafana,
Prometheus and the registry (section *Tools*, admins only). Their ports are in [frontend/src/lib/tools.ts](../frontend/src/lib/tools.ts),
which `tests/test_docker_compose.py` keeps equal to the defaults of `docker-compose.yml`;
`node scripts/admin-tools-screenshots.mjs` (in `frontend/`) checks the links in a browser.

| Dark theme | Mobile width |
|---|---|
| ![Tools, dark theme](screenshots/40-admin-tools-dark.jpg) | ![Tools, mobile](screenshots/41-admin-tools-mobile.jpg) |

The project name (prefix of containers, volumes and images) comes from `COMPOSE_PROJECT_NAME`
in `.env` ([.env.example](../.env.example)). `docker compose down` keeps the volumes.

Environments: dev, staging and prod are overlays of this file
([infra/compose/](../infra/compose/), [delivery.md](delivery.md#environments)); staging and
prod pull the app images from the registry by their version tag.

## Monitoring

Two levels ([monitoring.md](monitoring.md)): the **model** (drift of the scanned photos, KS test
and PSI per statistic: `GET /monitoring/drift`, the Monitoring page, the Prefect drift flow) and
the **system** (Prometheus metrics of the API: traffic, latency, process resources, inference
time, confidence; Grafana; alerts). Every request has a correlation id (`X-Request-ID`) found on
each of its JSON log lines; no metric, label or log line holds health data.

## Flow of a photo

```mermaid
sequenceDiagram
  participant U as Browser
  participant A as backend (POST /api/scan)
  participant D as detector.onnx
  participant C as classifier.onnx
  participant O as OCR (RapidOCR)
  participant P as medicine tables
  U->>A: photo (multipart)
  A->>A: decode, size limits, drift statistics (8 numbers, no image kept)
  A->>D: letterboxed image
  D-->>A: pill boxes
  A->>C: one square crop per box
  C-->>A: top-5 classes per pill
  A->>O: printed text (medicine boxes)
  A->>A: decide_kind: pill, box or refused
  A->>P: active ingredients and sources of each class
  A-->>U: pills with top-5, ingredients, needs_confirmation, timings
```

Code: [backend/app/routers/scan.py](../backend/app/routers/scan.py),
[backend/app/inference.py](../backend/app/inference.py),
[backend/app/boxes.py](../backend/app/boxes.py), [backend/app/drift.py](../backend/app/drift.py).
With two or more pills, `POST /api/interactions` looks up every pair of ingredients in the
DDInter tables. The course endpoints (`/predict`, `/predict/visualize`) run the same detector
and classifier without accounts or medicine tables ([api.md](api.md)).

## Flow of a question

```mermaid
flowchart LR
  q["POST /api/chat"] --> u["understand<br/>drug names, language,<br/>dose question?"]
  u -- "dose question" --> r["refused"]
  u --> t["tools<br/>(qwen2.5:3b tool calling)"]
  t --> s["search_documents<br/>query rewriting + hybrid search<br/>(Qdrant, bge-m3 + BM25)"]
  t --> i["check_interaction<br/>(DDInter tables)"]
  s --> a["answer<br/>numbered citations"]
  i --> a
  a --> sf["safety node<br/>no dose, never 'safe',<br/>citations, disclaimer"]
  sf --> sse["Server-Sent Events<br/>sentence by sentence"]
```

Code: [src/agent/graph.py](../src/agent/graph.py), [src/agent/tools.py](../src/agent/tools.py),
[src/rag/retrieval.py](../src/rag/retrieval.py), [src/agent/safety.py](../src/agent/safety.py).
The same tools are exposed to any MCP client by [src/agent/mcp_server.py](../src/agent/mcp_server.py).

## Code layout and environments

| Folder | Role | Runs in |
|---|---|---|
| [src/data](../src/data/) | C3PI download, auto-labels, datasets, Spark jobs, drift reference, polite data pipeline | `.venv` / `.venv-train`, Spark containers |
| [src/models](../src/models/) | training, Kaggle runners, comparison, ONNX export, quantization, Registry | `.venv-train` (PyTorch), Kaggle GPU |
| [src/rag](../src/rag/) | corpus, chunking, Qdrant index, retrieval, reranking, query rewriting | backend |
| [src/agent](../src/agent/) | LangGraph agent, tools, safety rules, MCP server | backend |
| [src/evaluation](../src/evaluation/) | retrieval and generation benchmarks | `.venv` |
| [src/orchestration](../src/orchestration/) | Prefect flows calling `dvc repro`, the API and `src.models` ([orchestration.md](orchestration.md)) | `.venv`, on the host |
| [backend/app](../backend/app/) | FastAPI application | `backend` container |
| [frontend](../frontend/) | React application | `frontend` container |

Two Python environments: `.venv` (API, `src/` except training, every test suite; installed
from [requirements-dev.txt](../requirements-dev.txt)) and `.venv-train` (PyTorch, Ultralytics,
DVC; [src/models/requirements-train.txt](../src/models/requirements-train.txt)). The backend
image does not contain PyTorch: it serves ONNX models only.

## CI

[.github/workflows/ci-tests.yml](../.github/workflows/ci-tests.yml) runs ruff, black, flake8,
mypy, ESLint and every test suite. [.github/workflows/docker-build.yml](../.github/workflows/docker-build.yml)
builds the multi-stage images and smoke-tests them; nothing is published, the app runs only on
the owner's PC. A GitHub runner cannot reach the local registry: images are pushed to it from
this machine with `python tools/push_images.py` ([delivery.md](delivery.md)).
