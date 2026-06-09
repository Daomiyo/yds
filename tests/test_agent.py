from __future__ import annotations

from src.agent.agent import CustomerServiceAgent


def test_agent_returns_answer_and_session() -> None:
    agent = CustomerServiceAgent("configs/config.yaml")
    result = agent.answer("空调滤网多久清洁一次？", session_id="pytest_session")
    assert result["session_id"] == "pytest_session"
    assert "每两周" in result["answer"] or "清洁" in result["answer"]
    assert result["image_ids"]


def test_agent_multiturn_context() -> None:
    agent = CustomerServiceAgent("configs/config.yaml")
    sid = "pytest_multiturn"
    first = agent.answer("空调滤网多久清洁一次？", session_id=sid)
    second = agent.answer("刚才那个再详细点", session_id=sid)
    assert second["session_id"] == sid
    assert second["answer"]
    assert first["answer"]
