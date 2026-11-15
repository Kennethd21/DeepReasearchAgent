"""Tests for the FastAPI backend."""

import pytest
from fastapi.testclient import TestClient
from src.api import app


client = TestClient(app)


class TestHealthEndpoint:
    def test_health_returns_200(self):
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert "version" in data

    def test_health_reports_key_status(self):
        resp = client.get("/health")
        data = resp.json()
        assert "gemini_key_set" in data
        assert "tavily_key_set" in data


class TestResearchEndpoint:
    def test_research_rejects_short_query(self):
        resp = client.post("/research", json={"query": "hi"})
        assert resp.status_code == 422  # validation error

    def test_research_rejects_invalid_depth(self):
        resp = client.post("/research", json={"query": "a valid query", "depth": "superdeep"})
        assert resp.status_code == 422

