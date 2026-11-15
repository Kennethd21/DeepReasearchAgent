"""Enhanced Pydantic models for structured, validated outputs."""

from pydantic import BaseModel, Field, HttpUrl
from typing import Optional
from datetime import datetime


class SourceModel(BaseModel):
    """A validated source citation."""
    url: str = Field(..., description="Source URL")
    title: str = Field(default="Untitled", description="Page title")
    snippet: str = Field(default="", description="Relevant excerpt")
    domain: str = Field(default="", description="Extracted domain name")
    relevance_score: float = Field(
        default=0.0, ge=0.0, le=1.0,
        description="How relevant this source is (0-1)"
    )

    def model_post_init(self, __context) -> None:
        """Auto-extract domain from URL after init."""
        if self.url and not self.domain:
            from urllib.parse import urlparse
            parsed = urlparse(self.url)
            self.domain = parsed.netloc or ""


class SubQueryResult(BaseModel):
    """Result of searching a single sub-query."""
    sub_query: str
    sources: list[SourceModel] = []
    findings: str = ""
    search_time_ms: float = 0.0


class ResearchReport(BaseModel):
    """Structured output for a complete research report."""
    query: str = Field(..., description="Original research query")
    sub_queries: list[str] = Field(default_factory=list)
    report_markdown: str = Field(default="", description="Full markdown report")
    sources: list[SourceModel] = Field(default_factory=list)
    total_iterations: int = Field(default=0, ge=0)
    research_time_seconds: float = Field(default=0.0)
    token_usage: dict = Field(
        default_factory=lambda: {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    )
    created_at: datetime = Field(default_factory=datetime.now)

    @property
    def citation_count(self) -> int:
        """Count inline citations [n] in the report."""
        import re
        return len(re.findall(r"\[\d+\]", self.report_markdown))

    @property
    def top_domains(self) -> dict[str, int]:
        """Count how many sources come from each domain."""
        domain_counts: dict[str, int] = {}
        for s in self.sources:
            d = s.domain or "unknown"
            domain_counts[d] = domain_counts.get(d, 0) + 1
        return dict(sorted(domain_counts.items(), key=lambda x: x[1], reverse=True))

    def to_export_dict(self) -> dict:
        """Serializable dict for JSON export."""
        return {
            "query": self.query,
            "sub_queries": self.sub_queries,
            "report": self.report_markdown,
            "sources": [s.model_dump() for s in self.sources],
            "metrics": {
                "total_iterations": self.total_iterations,
                "research_time_seconds": round(self.research_time_seconds, 2),
                "citation_count": self.citation_count,
                "source_count": len(self.sources),
                "top_domains": self.top_domains,
                "token_usage": self.token_usage,
            },
            "created_at": self.created_at.isoformat(),
        }


class EvaluationDecision(BaseModel):
    """Structured output from the evaluate node."""
    decision: str = Field(
        ..., pattern="^(continue|synthesize)$",
        description="Whether to continue searching or synthesize"
    )
    reasoning: str = Field(default="", description="Brief justification")
    confidence: float = Field(
        default=0.5, ge=0.0, le=1.0,
        description="Confidence in having enough information"
    )

