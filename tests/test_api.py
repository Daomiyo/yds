from __future__ import annotations

import os

import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient

from src.api.app import app


def test_chat_auth_and_response() -> None:
    os.environ["KAFU_API_TOKEN"] = "test_token"
    client = TestClient(app)
    no_auth = client.post("/chat", json={"question": "空调滤网多久清洁一次？"})
    assert no_auth.status_code == 422

    ok = client.post(
        "/chat",
        json={"question": "物流一直显示待揽收，是什么原因？", "session_id": "api_test"},
        headers={"Authorization": "Bearer test_token"},
    )
    assert ok.status_code == 200
    body = ok.json()
    assert body["code"] == 0
    assert body["data"]["session_id"] == "api_test"
    assert "answer" in body["data"]
