"""Unit tests for the research agent graph and models."""

from unittest.mock import patch

import pytest
from pydantic import ValidationError

from src.agent.models import EvaluationDecision, ResearchReport, SourceModel
from src.agent.state import ResearchState, Source


# ── Model tests ──────────────────────────────────────────────────
class TestSourceModel:
    def test_domain_auto_extraction(self):
        s = SourceModel(url="https://arxiv.org/abs/1234", title="Paper", snippet="text")
        assert s.domain == "arxiv.org"

    def test_empty_url(self):
        s = SourceModel(url="", title="No URL")
        assert s.domain == ""

    def test_relevance_bounds(self):
        s = SourceModel(url="https://example.com", relevance_score=0.9)
        assert 0.0 <= s.relevance_score <= 1.0


class TestResearchReport:
    def test_citation_count(self):
        report = ResearchReport(
            query="test",
            report_markdown="According to [1], the results are [2] confirmed by [3]."
        )
        assert report.citation_count == 3

    def test_top_domains(self):
        report = ResearchReport(
            query="test",
            sources=[
                SourceModel(url="https://a.com/1", title="A1"),
                SourceModel(url="https://a.com/2", title="A2"),
                SourceModel(url="https://b.com/1", title="B1"),
            ]
        )
        assert report.top_domains["a.com"] == 2
        assert report.top_domains["b.com"] == 1

    def test_export_dict_has_metrics(self):
        report = ResearchReport(query="q", report_markdown="r")
        export = report.to_export_dict()
        assert "metrics" in export
        assert "created_at" in export


class TestEvaluationDecision:
    def test_valid_continue(self):
        d = EvaluationDecision(decision="continue")
        assert d.decision == "continue"

    def test_valid_synthesize(self):
        d = EvaluationDecision(decision="synthesize", confidence=0.9)
        assert d.confidence == 0.9

    def test_invalid_decision(self):
        with pytest.raises(ValidationError):
            EvaluationDecision(decision="invalid")


# ── Graph structure tests ────────────────────────────────────────
class TestGraphStructure:
    @patch.dict("os.environ", {"GEMINI_API_KEY": "test", "TAVILY_API_KEY": "test"})
    def test_build_graph_returns_compiled(self):
        from src.agent.graph import build_graph
        graph = build_graph()
        # A compiled graph should be invokable
        assert hasattr(graph, "invoke")

    def test_state_schema_has_required_keys(self):
        """Ensure ResearchState TypedDict has all required keys."""
        required = {
            "query", "sub_queries", "current_sub_query",
            "findings", "sources", "iteration",
            "max_iterations", "report", "status", "error"
        }
        assert required == set(ResearchState.__annotations__.keys())


# ── Tool tests ───────────────────────────────────────────────────
class TestTools:
    def test_format_sources(self):
        from src.agent.tools import format_sources
        sources = [
            Source(url="https://a.com", title="A", snippet="Snippet A"),
            Source(url="https://b.com", title="B", snippet="Snippet B"),
        ]
        formatted = format_sources(sources)
        assert "[1]" in formatted
        assert "[2]" in formatted
        assert "https://a.com" in formatted


# ── PDF tool tests ───────────────────────────────────────────────
class TestPDFTool:
    def test_fetch_pdf_returns_none_on_bad_url(self):
        from src.agent.pdf_tool import fetch_pdf_text
        result = fetch_pdf_text("https://definitely-not-a-real-url.invalid/bad.pdf")
        assert result is None


# ── Cache tests ──────────────────────────────────────────────────
class TestSemanticCache:
    def test_cache_miss_returns_none(self):
        from src.agent.cache import SemanticCache
        cache = SemanticCache(collection_name="test_cache")
        result = cache.lookup("completely novel query")
        # Without stored data, should be None (or None if chromadb not installed)
        assert result is None

