'''graph_viz.py
Utility to render the LangGraph StateGraph as a GraphViz SVG for Streamlit.
''' 
from collections.abc import Iterable

import graphviz


def render_graph(nodes: Iterable[str], edges: Iterable[tuple[str, str]]) -> str:
    """Return an SVG string representing the graph.
    
    Parameters
    ----------
    nodes: iterable of node identifiers (str)
    edges: iterable of (src, dst) tuples
    """
    dot = graphviz.Digraph(comment="Research Loop")
    for n in nodes:
        dot.node(n, n)
    for src, dst in edges:
        dot.edge(src, dst)
    # Render to SVG bytes and decode to string
    return dot.pipe(format="svg").decode("utf-8")

