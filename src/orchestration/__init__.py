"""Prefect orchestration of the existing pipeline (docs/orchestration.md).

Prefect schedules the runs, retries what may succeed later, resumes a failed run and shows the
history in its UI; DVC stays the source of truth of the pipeline and the flows only call the
existing commands (`dvc repro`, `python -m src.models...`, the API).
"""
