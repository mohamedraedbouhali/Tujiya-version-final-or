"""Application factory. Run with `uvicorn app.main:app --reload` from the backend folder."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse, RedirectResponse, Response
from sqlalchemy.orm import sessionmaker

from app.accounts import seed_accounts, warn_about_default_password
from app.activity import prune
from app.boxes import BoxReader, OcrHolder, RxNavClient
from app.config import Settings
from app.db import Base, make_engine
from app.drift import DriftMonitor
from app.inference import ScannerHolder
from app.limits import BodySizeLimit
from app.logs import configure_logging
from app.metrics import Metrics, ObserveRequests
from app.reports import signing_key
from app.routers import (
    admin,
    auth,
    catalog,
    chat,
    demo,
    documents,
    medicines,
    monitoring,
    my,
    scan,
    toxicity,
    users,
    vision,
)
from src.agent.runtime import AgentHolder
from src.models.toxicity.model import ToxHolder

DESCRIPTION = (
    "Pill identification and interaction checks for the Tujya project. "
    "Information uniquement, consultez un pharmacien ou un médecin. "
    "No doses are ever given; a pair missing from the database is reported as "
    '"aucune interaction connue dans cette base de données", never as safe.'
)


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level, settings.log_format)
    engine = make_engine(settings.database_url)
    session_factory = sessionmaker(engine, expire_on_commit=False)
    # Medicine tables: their own database (PostgreSQL in docker compose), read only here.
    pharma_engine = make_engine(settings.pharma_database_url)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        Base.metadata.create_all(engine)
        with session_factory() as db:
            seed_accounts(db, settings)
            warn_about_default_password(db, settings)
            prune(db, settings.activity_retention_days)
        yield
        engine.dispose()
        pharma_engine.dispose()

    # Swagger UI at /docs (required by the course); the older /api/docs address redirects
    # there and /api/openapi.json serves the same schema, so existing links keep working.
    app = FastAPI(
        title="Tujya API",
        version="0.3.0",
        description=DESCRIPTION,
        lifespan=lifespan,
        docs_url="/docs",
        redoc_url=None,
        openapi_url="/openapi.json",
    )

    @app.get("/api/docs", include_in_schema=False)
    def old_docs_address() -> RedirectResponse:
        return RedirectResponse("/docs")

    @app.get("/api/openapi.json", include_in_schema=False)
    def old_schema_address() -> JSONResponse:
        return JSONResponse(app.openapi())

    app.state.settings = settings
    app.state.session_factory = session_factory
    app.state.pharma_engine = pharma_engine
    # Seal of the chat answers that a user may add to a report (app/reports.py).
    app.state.report_key = signing_key(settings.report_seal_key)
    app.state.scanner = ScannerHolder(
        settings.models_dir,
        providers=settings.onnx_providers,
        threads=settings.onnx_threads,
        conf=settings.scan_detection_confidence,
    )
    # Medicine boxes: OCR loaded on the first scan, brand and INN tables in config/.
    app.state.boxes = BoxReader(
        OcrHolder(settings.ocr_threads, enabled=settings.box_ocr_enabled),
        settings.brand_table_file,
        settings.inn_aliases_file,
        RxNavClient(
            settings.rxnav_contact_email,
            base_url=settings.rxnav_url,
            timeout=settings.rxnav_timeout_seconds,
        ),
    )
    # Data drift: statistics of the scanned photos in a sliding window, in memory.
    app.state.drift = DriftMonitor.from_file(settings.drift_reference_file)
    # Bonus: Tox21 toxicity model, loaded on first use (models/tox21, docs/module2/README.md).
    app.state.toxicity = ToxHolder(settings.tox_model_dir, settings.ingredient_smiles_file)
    # Module 2 agent: built on the first /api/chat call (Ollama, chunk index in Qdrant).
    app.state.agents = AgentHolder(
        settings, pharma_engine, app.state.scanner, toxicity=app.state.toxicity
    )

    # Prometheus metrics (app/metrics.py); the drift gauges read app.state.drift at each
    # scrape, and the model info only reports models already loaded (no load for a scrape).
    def served_manifest() -> dict[str, Any] | None:
        # The scanner ScannerHolder.get() has already loaded, if any (a scrape never loads
        # the models). Read here: app/inference.py is a dependency of the DVC stages
        # drift_reference and gradcam_gallery, and stays unchanged.
        scanner = getattr(app.state.scanner, "_scanner", None)
        return scanner.manifest if scanner is not None else None

    app.state.metrics = metrics = Metrics(
        app.version, drift=lambda: getattr(app.state, "drift", None), manifest=served_manifest
    )
    metrics.start_at_zero(
        ("/api/scan", "/predict", "/predict/visualize"),
        settings.llm_model,
        settings.llm_prompt_version,
    )
    # Refuse an oversized upload from its Content-Length, before the body is read.
    app.add_middleware(BodySizeLimit, max_bytes=settings.scan_max_bytes + 64 * 1024)
    # Outermost: request id, request metrics and the "request" log line of every answer,
    # the 413 of BodySizeLimit included.
    app.add_middleware(ObserveRequests, metrics=metrics)

    app.include_router(auth.router)
    app.include_router(admin.router)
    app.include_router(scan.router)
    app.include_router(medicines.router)
    app.include_router(demo.router)
    app.include_router(catalog.router)
    app.include_router(chat.router)
    app.include_router(documents.router)
    app.include_router(toxicity.router)
    app.include_router(my.router)
    app.include_router(my.public_router)
    app.include_router(users.router)
    # Endpoints of the course guide: /health, /model/metadata, /predict, /predict/visualize.
    app.include_router(vision.router)
    app.include_router(monitoring.router)

    @app.get("/api/health", tags=["health"])
    def health() -> dict[str, str]:
        return {"status": "ok"}

    # No sign-in, like /health: Prometheus scrapes it from the private Docker network
    # (http://backend:8000/metrics), and the host port 8000 is bound to 127.0.0.1 only
    # (docker-compose.yml), so nothing outside this machine reaches it. The web app's nginx
    # does not forward /metrics (frontend/nginx.conf): it is not on the 8080 site either.
    # Aggregate numbers only, never health data (PRIVACY in app/metrics.py).
    @app.get(
        "/metrics",
        tags=["monitoring"],
        summary="Prometheus metrics: API, process, models and drift (text exposition format)",
        response_class=Response,
        responses={200: {"content": {"text/plain": {}}}},
    )
    def prometheus_metrics() -> Response:
        return metrics.exposition()

    return app


app = create_app()
