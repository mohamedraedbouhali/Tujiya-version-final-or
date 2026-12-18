# Tujya

[![ci-tests](https://github.com/melekbouabid/syRX/actions/workflows/ci-tests.yml/badge.svg)](https://github.com/melekbouabid/syRX/actions/workflows/ci-tests.yml)
[![docker-build](https://github.com/melekbouabid/syRX/actions/workflows/docker-build.yml/badge.svg)](https://github.com/melekbouabid/syRX/actions/workflows/docker-build.yml)

Tujya is a decision-support platform for drug and dietary-supplement manufacturers. It checks
interactions between active ingredients (DDInter), predicts molecule toxicity (Tox21), answers
questions over official drug labels and the scientific literature with a cited RAG assistant,
and uses computer vision to flag look-alike risks with existing pills and to read packaging text
(OCR). The full MLOps lifecycle is automated (DVC, MLflow, ONNX, Docker Compose, GitHub Actions
CI/CD). Student project evaluated in two modules: **Vision & MLOps** and **AI Engineering**.

**Who it is for.** R&D and quality teams of drug and supplement manufacturing sites: Tujya gives
them quick, cited access to drug labels, the scientific literature and interaction data, to make
their daily checks easier.

**Problem solved.** Before producing a new medicine or supplement, a lab must check its
ingredients' interactions, their toxicity and whether its pill could be confused with an existing
product. This information is scattered across interaction databases, official labels, the
literature and pill image catalogues; Tujya gathers it in one tool with cited sources to speed up
and secure the first checks.

| Function | Where |
|---|---|
| Interactions between active ingredients (DDInter) | `POST /api/interactions` ([medicines.py](backend/app/routers/medicines.py)); Scanner page, interactions report |
| Molecule toxicity (Tox21 assays) | `POST /api/toxicity` ([toxicity.py](backend/app/routers/toxicity.py), model in [src/models/toxicity/](src/models/toxicity/)); Toxicity page |
| Cited RAG assistant (openFDA labels, PubMed, DDInter) | `POST /api/chat` ([chat.py](backend/app/routers/chat.py), agent in [src/agent/](src/agent/), RAG in [src/rag/](src/rag/)); chat panel of the Scanner page |
| Drug labels and literature with their citations | `GET /api/documents` ([documents.py](backend/app/routers/documents.py)); Documents page |
| Look-alike risk: a pill photo matched against 380 existing US pills (YOLO11s detection, EfficientNetV2-S top-5 with confidence) | `POST /api/scan`, `POST /predict`, `POST /predict/visualize` ([scan.py](backend/app/routers/scan.py), [vision.py](backend/app/routers/vision.py)); Scanner page (upload or webcam) |
| Packaging text (OCR) and the box's ingredients | `POST /api/scan` on a medicine box ([boxes.py](backend/app/boxes.py), OCR in [src/models/ocr/](src/models/ocr/)); Scanner page |

**Scope and limits.** Decision support and first checks only, not a regulatory validation. The
data cover marketed products (US pills from NLM C3PI, DDInter). The assistant never gives doses
(and never says a combination is safe); a pill match is a suggestion, always shown with its
confidence.

## Team

- Melek Bouabid
- Mohamed Raed Bouhali
- Ilef Ben Hassen

## Architecture

```mermaid
flowchart LR
  user["Browser"] --> fe["frontend<br/>React + nginx :8080"]
  fe --> be["backend<br/>FastAPI :8000"]
  be --> onnx["ONNX Runtime<br/>detector + classifier"]
  be --> pg[("PostgreSQL<br/>medicine tables")]
  be --> qd[("Qdrant :6333<br/>RAG index")]
  be --> ol["Ollama :11434<br/>qwen2.5:3b, bge-m3"]
  mlf["MLflow :5000<br/>Model Registry"] -. "published ONNX models" .-> onnx
```

Services, ports and the flow of a photo and of a question: [docs/architecture.md](docs/architecture.md).

## Installation (one command)

Prerequisites: Docker Desktop (an NVIDIA GPU helps Ollama), the DVC data and the published models.

```bash
git clone https://github.com/melekbouabid/syRX.git && cd syRX
cp .env.example .env                               # contact e-mail for the data pipeline, project name
dvc pull                                           # data from the DVC remote
python -m src.models.registry publish              # served ONNX models from the Model Registry -> models/
docker compose up --build                          # the whole application
```

On the first start `rag-init` pulls the Ollama models and indexes the corpus in Qdrant (a few
minutes); scan and interactions work right away. Without a GPU:
`docker compose -f docker-compose.yml -f infra/ollama/cpu.yml up -d`. `docker compose down`
keeps the volumes.

| Address | What |
|---|---|
| http://localhost:8080 | web app (Scanner, chat, Documents, Monitoring, Toxicity) |
| http://localhost:8000/docs | Swagger UI of the API ([docs/api.md](docs/api.md)) |
| http://localhost:5000 | MLflow: experiments, Model Registry, Prompt Registry |
| http://localhost:6333/dashboard | Qdrant dashboard: indexed chunks and their metadata (the bare port only returns a JSON version string) |
| http://localhost:8081 | Adminer: PostgreSQL in the browser (login below) |
| http://localhost:8090 | Spark master UI (`docker compose --profile spark up -d`) |
| http://localhost:4200 | Prefect: runs of the flows, their retries and schedules ([docs/orchestration.md](docs/orchestration.md)) |
| http://localhost:3000 | Grafana: the "Tujya" dashboard (traffic, latency, inference, confidence, drift), anonymous viewer ([docs/monitoring.md](docs/monitoring.md)) |
| http://localhost:9090 | Prometheus: metrics and alerts (`DataDriftDetected`, `BackendDown`) at `/alerts` |
| http://localhost:8000/metrics | metrics of the API in the Prometheus format (no sign-in, this machine only) |
| http://localhost:5001 | local Docker registry of the app images (`/v2/_catalog`; [docs/delivery.md](docs/delivery.md)) |

PostgreSQL login in Adminer: System `PostgreSQL`, Server `postgres`, Username `tujya`, Password: the value of `POSTGRES_PASSWORD` in `.env` (default `tujya`), Database `tujya` (app tables) or `mlflow` (MLflow tracking).

An administrator opens these tools from the **Tools** section of the admin dashboard (one card
per tool, each in a new tab, on the host the app is opened from):

![Tools section of the admin dashboard](docs/screenshots/39-admin-tools.jpg)

Demo accounts created on the first start: `user@gmail.com` / `user` and `admin@gmail.com` /
`admin` (change the latter before any other use, `backend/.env.example`).

| Cited answer of the agent | Swagger |
|---|---|
| ![Chat answer](docs/screenshots/09-chat-answer.jpg) | ![Swagger](docs/screenshots/07-swagger.jpg) |

## Documentation

| | |
|---|---|
| [Module 1: vision and MLOps](docs/module1/README.md) | data -> Kaggle + Optuna -> MLflow -> comparison -> champion -> ONNX -> API -> drift -> OCR; [results](docs/module1/results.md) |
| [Module 2: AI engineering](docs/module2/README.md) | corpus -> chunking -> Qdrant -> retrieval -> rewriting -> reranking -> RAG chain -> agent and MCP -> evaluation; [results](docs/module2/results.md) |
| [Data](docs/data.md) | sources, licences, counts before / after, cleaning, split without leakage, PySpark |
| [Orchestration](docs/orchestration.md) | Prefect flows on top of DVC: schedules, retries, timeouts, failure hook, resume, drift alert |
| [Monitoring](docs/monitoring.md) | model drift (KS, PSI) and system metrics (Prometheus, Grafana), alerts, structured JSON logs |
| [Delivery](docs/delivery.md) | local Docker registry, dev / staging / prod overlays, rollback of a model and of the application |
| [Key decisions](docs/decisions.md) | the main choices and the evidence behind them |

## Tests and checks

```bash
uv venv .venv -p 3.12 && uv pip install -p .venv -r requirements-dev.txt   # project venv
python -m pytest                                # tests of src/ (tests/)
cd backend && python -m pytest && cd ..         # API tests (backend/tests/)
python -m pytest tools/tests                    # Git hooks, image push script
cd frontend && npm ci && npm ci --prefix eslint && npm test && npm run lint && npm run build && cd ..
ruff check . && ruff format --check . && mypy
dvc status                                      # data and pipeline up to date
```

The CI ([.github/workflows/](.github/workflows/)) runs the same checks and builds the Docker
images without publishing them.

## Orchestration (Prefect)

DVC stays the source of truth of the pipeline; Prefect schedules it, retries what may succeed
later and keeps the history of every run ([docs/orchestration.md](docs/orchestration.md)):

```powershell
docker compose up -d prefect                       # UI and API: http://localhost:4200
$env:PREFECT_API_URL = "http://127.0.0.1:4200/api"
python -m src.orchestration.serve                  # daily drift check, weekly DVC pipeline
```

![Runs of the flows in the Prefect UI](docs/screenshots/42-prefect-runs.jpg)

## Monitoring and delivery

The API exports Prometheus metrics (system and model, never health data) and JSON logs with a
request id; Prometheus scrapes it every 15 s and alerts on data drift, Grafana shows the "Tujya"
dashboard ([docs/monitoring.md](docs/monitoring.md)). Versioned images go to a local registry,
and dev / staging / prod are overlays of the same compose file ([docs/delivery.md](docs/delivery.md)):

```powershell
docker compose up -d prometheus grafana registry  # http://localhost:9090, :3000, :5001
python tools/push_images.py                       # images tagged with the Git version + latest
$env:TUJYA_VERSION = "v6.3.0-monitoring"
docker compose -f docker-compose.yml -f infra/compose/docker-compose.staging.yml config --quiet
```

![The Tujya dashboard in Grafana](docs/screenshots/46-grafana-dashboard.jpg)

## Repository layout

```text
backend/            FastAPI app (app/) and its tests (tests/)
frontend/           React app (Vite, Tailwind), Vitest tests, screenshot scripts
src/
  data/             C3PI download, auto-labels, datasets, Spark jobs, polite data pipeline
  models/           training, Kaggle runners, comparison, ONNX export, quantization, Registry
  rag/              corpus, chunking, Qdrant index, retrieval, reranking, query rewriting
  agent/            LangGraph agent, tools, safety rules, MCP server
  evaluation/       retrieval and generation benchmarks, their result files
  orchestration/    Prefect flows: DVC pipeline, drift check, retraining, served on a schedule
  utils/            MLflow helpers, Grad-CAM
tests/              tests of src/
config/             class tables, splits, search spaces, RAG grid, brand table
data/               DVC-tracked data (raw/, processed/, external/), never in git
notebooks/          summary notebooks of both modules, Kaggle training notebooks
infra/              MLflow, PostgreSQL, Ollama, Spark, Prometheus, Grafana; compose overlays
tools/              Git hooks, image push script, their tests
docs/               documentation (this README links every page)
docker-compose.yml  the whole stack; dvc.yaml + params.yaml: the DVC pipeline
```

## Contributing

- Branches: `main` is always stable; work happens on `feature/<topic>`, `fix/<topic>`,
  `refactor/<topic>`, `docs/<topic>`, `chore/<topic>` and one `experiment/<model>` branch per
  training experiment, merged with `git merge --no-ff`.
- Commit messages follow [Conventional Commits](https://www.conventionalcommits.org/):
  `type(scope): description`, with type `feat`, `fix`, `exp`, `data`, `docs`, `refactor`,
  `chore`, `test`, `ci`, `perf` or `style`.
- Hooks ([.pre-commit-config.yaml](.pre-commit-config.yaml), install with
  `pre-commit install --hook-type pre-commit --hook-type commit-msg`): ruff, ESLint, notebooks
  without outputs, no hard-coded secret, commit message format.
- Annotated tags mark validated milestones; models are versioned in the MLflow Model Registry
  (aliases `champion`, `challenger`, `served`), data with DVC.
