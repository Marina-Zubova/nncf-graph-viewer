import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from nncf_graph_viewer.parsers.registry import get_parser
from nncf_graph_viewer.passes.pipeline import PassSpec, Pipeline
from nncf_graph_viewer.renderer import GraphvizRenderer


@dataclass
class VisualizationResult:
    nodes_before: int
    edges_before: int
    nodes_after: int
    edges_after: int
    load_seconds: float      # model loading + graph construction
    transform_seconds: float # all passes
    render_seconds: float    # Graphviz layout + SVG export


def visualize(
    model_path: str | Path,
    output_path: str | Path,
    passes: Sequence[PassSpec] = (),
    fast_layout: bool = False,
) -> VisualizationResult:
    """Load a model, apply the passes in order and save the graph as SVG."""
    # Build the pipeline first: a wrong pass name or option fails before any slow work.
    pipeline = Pipeline.from_specs(passes)

    t0 = time.perf_counter()
    # gets model parser relevant for model extension, then the parser reads the file and returns a graph 
    graph = get_parser(model_path).parse(Path(model_path))  
    t1 = time.perf_counter()

    nodes_before, edges_before = graph.num_nodes, graph.num_edges

    transformed = pipeline.run(graph)
    t2 = time.perf_counter()

    GraphvizRenderer(fast_layout=fast_layout).render(transformed, output_path)
    t3 = time.perf_counter()

    return VisualizationResult(
        nodes_before, edges_before, transformed.num_nodes, transformed.num_edges,
        t1 - t0, t2 - t1, t3 - t2,
    )