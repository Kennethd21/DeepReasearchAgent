"""State schema for the research agent graph."""

from operator import add
from typing import Annotated, TypedDict


class Source(TypedDict):
    """A cited source with URL and title."""
    url: str
    title: str
    snippet: str


class ResearchState(TypedDict):
    """State maintained throughout the research graph execution."""
    query: str
    sub_queries: list[str]
    current_sub_query: str
    findings: Annotated[list[str], add]
    sources: Annotated[list[Source], add]
    iteration: int
    max_iterations: int
    report: str
    status: str
    error: str
