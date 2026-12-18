"""Flow `retraining_flow`: drift check -> data -> Kaggle import -> comparison -> promotion -> ONNX.

Training itself runs on Kaggle (GPU), not on this machine: the flow imports the exports of the
Kaggle notebooks when there are some, and otherwise stops cleanly with what to run on Kaggle.
Each step calls the existing command:

1. drift check: GET /monitoring/drift (the tasks of drift_check.py), informative only;
2. data: `dvc repro prepare_detect_v2 prepare_classify_v2` (the datasets packaged for Kaggle);
3. import: `python -m src.models.<detection|classification>.import_kaggle <exports>`, which logs
   the runs in MLflow, registers the model and applies `promote_if_better`
   (src/models/registry.py): the candidate becomes champion only if it beats the champion by
   `registry.<model>.min_gain` of params.yaml on the same comparison split;
4. comparison: `python -m src.models.<...>.compare` (table and figure of all candidates);
5. decision: the promotion outcome of step 3; nothing is published without a gain;
6. publication: `python -m src.models.registry publish` (ONNX files served by the API).

Started by a person, never by a schedule: `python -m src.orchestration.retraining --help`.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Literal

from prefect import allow_failure, flow, get_run_logger, task
from prefect.states import Completed, State
from prefect.tasks import exponential_backoff

from src.orchestration.common import (
    ROOT,
    load_params,
    python_command,
    retry_only_transient,
    run_command,
    write_failure_summary,
)
from src.orchestration.data_pipeline import GROUPS, repro_group
from src.orchestration.drift_check import API_URL, fetch_drift_report, route_drift, summarize
from src.orchestration.errors import KaggleRunMissing

Model = Literal["detector", "classifier"]
PACKAGES: dict[str, str] = {
    "detector": "src.models.detection",
    "classifier": "src.models.classification",
}
EXPORTS_DIR = ROOT / "data" / "kaggle_exports"  # git-ignored (data/**)


def kaggle_instructions(model: str) -> str:
    package = PACKAGES[model]
    return (
        f"To run on Kaggle: `python -m {package}.package_kaggle`, upload the dataset, run the "
        f"notebook of notebooks/module1/kaggle on a GPU, download its export (.zip) into "
        f"{EXPORTS_DIR / model}, then start retraining_flow again."
    )


def find_kaggle_exports(model: str, exports: list[str]) -> list[str]:
    """The exports given, or the .zip / folders waiting in data/kaggle_exports/<model>.

    Raises KaggleRunMissing when there is none: the flow catches it and stops cleanly.
    """
    if exports:
        paths = [Path(p) for p in exports]
    else:
        folder = EXPORTS_DIR / model
        paths = sorted(
            p
            for p in (folder.iterdir() if folder.is_dir() else [])
            if p.suffix == ".zip" or (p / "run.json").is_file()
        )
    missing = [p for p in paths if not p.exists()]
    if not paths or missing:
        found = f"missing: {', '.join(map(str, missing))}. " if missing else ""
        raise KaggleRunMissing(
            f"No Kaggle export of the {model}. {found}{kaggle_instructions(model)}"
        )
    return [str(p) for p in paths]


def parse_import_output(lines: list[str]) -> list[dict[str, Any]]:
    """The JSON results printed by import_kaggle (one object per export, indented)."""
    text = "\n".join(lines)
    decoder = json.JSONDecoder()
    results: list[dict[str, Any]] = []
    index = text.find("\n{")
    start = 0 if text.startswith("{") else index + 1 if index >= 0 else -1
    while 0 <= start < len(text):
        obj, end = decoder.raw_decode(text, start)
        if isinstance(obj, dict):
            results.append(obj)
        nxt = text.find("\n{", end)
        start = nxt + 1 if nxt >= 0 else -1
    return results


@task(
    name="import-kaggle-run",
    task_run_name="import {model} exports",
    # No retries on purpose: an import is not idempotent. It creates MLflow runs and a new
    # registered version, so a second attempt after a partial failure would duplicate them.
    retries=0,
    timeout_seconds=3600,
)
def import_kaggle_run(model: str, exports: list[str]) -> list[dict[str, Any]]:
    logger = get_run_logger()
    command = [*python_command(), "-m", f"{PACKAGES[model]}.import_kaggle", *exports]
    result = run_command(command, timeout=3500, log=logger.info)
    return parse_import_output(result.lines)


@task(name="archive-imported-exports")
def archive_imported(exports: list[str]) -> None:
    """Move the imported exports to `imported/` so the next run does not import them twice."""
    for export in map(Path, exports):
        if export.parent.parent == EXPORTS_DIR:  # only the ones found in data/kaggle_exports
            target = export.parent / "imported"
            target.mkdir(exist_ok=True)
            shutil.move(str(export), str(target / export.name))


@task(name="compare-candidates", timeout_seconds=1800)
def compare_candidates(model: str) -> None:
    """Comparison table and figure of every candidate (read from MLflow)."""
    logger = get_run_logger()
    run_command(
        [*python_command(), "-m", f"{PACKAGES[model]}.compare"], timeout=1780, log=logger.info
    )


def should_publish(results: list[dict[str, Any]]) -> bool:
    """Publish only if promote_if_better made a candidate the champion (a real gain)."""
    return any(r.get("promoted") is True and r.get("alias") == "champion" for r in results)


@task(
    name="publish-onnx",
    # Publication is idempotent (it writes the same files from the Registry again), so retrying
    # it when the MLflow server is unreachable is safe: 3 attempts, 15 s then 30 s apart.
    retries=2,
    retry_delay_seconds=exponential_backoff(backoff_factor=15),
    retry_condition_fn=retry_only_transient,
    timeout_seconds=1800,
)
def publish_onnx() -> str:
    logger = get_run_logger()
    result = run_command(
        [*python_command(), "-m", "src.models.registry", "publish"], timeout=1780, log=logger.info
    )
    return result.tail(30)


@flow(
    name="retraining",
    description="Drift check, v2 datasets, Kaggle import, comparison, promote_if_better, ONNX.",
    on_failure=[write_failure_summary],
)
def retraining_flow(
    model: Model = "detector",
    exports: list[str] | None = None,
    require_drift: bool = False,
    api_url: str = API_URL,
) -> dict[str, Any] | State:
    logger = get_run_logger()

    # 1. Drift check. Optional: the API may be stopped while retraining (return_state=True
    #    keeps the failure here; the flow goes on and says it does not know the drift).
    drift_state = fetch_drift_report(api_url, return_state=True)
    route = "unknown"
    if drift_state.is_completed():
        thresholds = load_params()["drift"]
        route = route_drift(summarize(drift_state.result()), thresholds)
    logger.info("Drift before retraining: %s", route)
    if require_drift and route not in ("drift", "warning"):
        return Completed(message=f"No retraining: drift is '{route}' and require_drift is set.")

    # 2. Datasets of C3PI v2, the input of the Kaggle notebooks (DVC skips them if unchanged).
    data = next(g for g in GROUPS if g.name == "prepare_v2")
    repro_group.with_options(timeout_seconds=data.timeout_s + 60)(
        data.name, list(data.stages), data.timeout_s
    )

    # 3. Kaggle exports: without one, stop cleanly (Completed) with the steps to run on Kaggle.
    #    Training needs a GPU: it is not a failure of this machine, so the run ends Completed.
    try:
        paths = find_kaggle_exports(model, list(exports or []))
    except KaggleRunMissing as missing:
        logger.warning("To run on Kaggle first. %s", missing)
        return Completed(message=f"Waiting for a Kaggle run. {missing}")
    results = import_kaggle_run(model, paths)
    archive_imported(paths)

    # 4. Comparison table (documentation only: allow_failure, the decision does not use it).
    compared = compare_candidates.submit(model)

    # 5. Decision: promote_if_better already ran inside the import; read its outcome.
    for r in results:
        logger.info("%s v%s: %s", r.get("arch"), r.get("version"), r.get("promotion"))
    if not should_publish(results):
        compared.wait()
        return Completed(message="No candidate beat the champion by min_gain: nothing promoted.")

    # 6. Publication of the new champion's ONNX files (models/, read by the API on start).
    publish_onnx.submit(wait_for=[allow_failure(compared)], return_state=False).result()
    logger.info("Published. Restart the API to serve it: docker compose restart backend")
    return {"model": model, "drift": route, "results": results, "published": True}


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m src.orchestration.retraining")
    parser.add_argument("--model", choices=sorted(PACKAGES), default="detector")
    parser.add_argument("--require-drift", action="store_true")
    parser.add_argument("exports", nargs="*", help="Kaggle exports (.zip or folders)")
    args = parser.parse_args(argv)
    retraining_flow(model=args.model, exports=args.exports, require_drift=args.require_drift)


if __name__ == "__main__":
    main()
