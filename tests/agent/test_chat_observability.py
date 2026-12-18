"""Metrics and logs of POST /api/chat (app/metrics.py, app/logs.py): counts, never the question."""

from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Callable

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from prometheus_client.parser import text_string_to_metric_families

from app.logs import JsonFormatter
from backend.tests.support.fixtures import USER, sign_in
from src.agent.runtime import AgentHolder
from src.rag.embedder import FakeEmbedder
from tests.support.rag_fakes import DIM, FakeChatModel, build_index

QUESTION = "Quelle dose de warfarine dois-je prendre ?"
LABELS = {"model": "fake-llm", "version": "v1"}  # LLM name and prompt version


@pytest.fixture
def llm() -> FakeChatModel:
    return FakeChatModel(prompts=[])


@pytest.fixture
def client(app: FastAPI, pharma: str, llm: FakeChatModel, browser: Callable) -> TestClient:
    asyncio.run(build_index(pharma))
    app.state.agents = AgentHolder(
        app.state.settings, app.state.pharma_engine, llm=llm, embedder=FakeEmbedder(DIM)
    )
    return sign_in(browser(), USER)


def counter(client: TestClient, name: str) -> float:
    for family in text_string_to_metric_families(client.get("/metrics").text):
        for sample in family.samples:
            if sample.name == name and sample.labels == LABELS:
                return float(sample.value)
    return 0.0


def test_answers_and_safety_refusals_are_counted(client: TestClient, llm: FakeChatModel) -> None:
    llm.answer = "Le losartan peut donner des vertiges [1]."
    assert client.post("/api/chat", json={"question": "Effets du losartan ?"}).is_success
    refused = client.post("/api/chat", json={"question": QUESTION}).json()
    assert refused["safety"]["action"] == "refused"
    assert counter(client, "tujya_chat_answers_total") == 2
    assert counter(client, "tujya_chat_safety_refusals_total") == 1


def test_streamed_answers_are_counted_too(client: TestClient, llm: FakeChatModel) -> None:
    llm.answer = "Le fluconazole augmente le temps de prothrombine [1]."
    response = client.post("/api/chat", json={"question": "fluconazole ?", "stream": True})
    assert "event: final" in response.text
    assert counter(client, "tujya_chat_answers_total") == 1


def test_the_question_and_the_answer_are_never_logged(
    client: TestClient, llm: FakeChatModel, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="tujya")
    llm.answer = "Le losartan peut donner des vertiges [1]."
    asked = "Le losartan et la warfarine, quels effets ?"
    body = client.post("/api/chat", json={"question": asked}).json()
    formatter = JsonFormatter()
    lines = [json.loads(formatter.format(r)) for r in caplog.records if r.name.startswith("tujya")]
    chat = [line for line in lines if line.get("event") == "chat"]
    assert len(chat) == 1 and chat[0]["model"] == "fake-llm" and chat[0]["refused"] is False
    printed = json.dumps(lines).lower()
    for text in ("losartan", "warfarin", asked.lower(), body["answer"][:30].lower()):
        assert text not in printed, text
    assert "losartan" not in client.get("/metrics").text.lower()
