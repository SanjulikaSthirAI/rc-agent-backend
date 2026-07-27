"""Smoke tests: prove the app imports and wires up without a live backend."""

from fastapi.testclient import TestClient

from app.main import app

client = TestClient(app)


def test_health_endpoint():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_agent_imports():
    from app.agent import Agent
    a = Agent()
    assert a is not None
