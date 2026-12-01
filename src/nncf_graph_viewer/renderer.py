from html import escape
from pathlib import Path

import graphviz

from nncf_graph_viewer.errors import RenderError
from nncf_graph_viewer.graph import Edge, Graph, Node

FILLCOLOR_BY_TYPE = {
    "Parameter": "#EDEADE",
    "Result": "#EDEADE",
    "Constant": "#FFD54F",
    "MatMul": "#90CAF9",
    "Add": "#B39DDB",
}
DEFAULT_FILLCOLOR = "#E0E0E0"   # for operation types not known in advance
DEFAULT_BORDER_COLOR = "black"
MAX_NAME_LEN = 40


def _format_shape(shape: tuple[int | None, ...] | None) -> str: # formatting tensor shapes
    if shape is None:
        return ""
    return "[" + ",".join("?" if d is None else str(d) for d in shape) + "]"


def _node_label(node: Node) -> str:
    # HTML-like label: all text is escaped, so odd characters in names are safe.
    name = node.node_name
    if len(name) > MAX_NAME_LEN:
        name = "..." + name[-MAX_NAME_LEN:]
    lines = [
        f"<B>{escape(node.op_type)}</B>",
        f"node_id: {node.node_id}",
        escape(name),
    ]
    lines += [f"{escape(k)}: {escape(v)}" for k, v in node.attributes.items()]
    return "<" + "<BR/>".join(lines) + ">"


def _edge_label(edge: Edge) -> str:
    text = f"out {edge.from_port} → in {edge.to_port}"
    details = " ".join(p for p in (_format_shape(edge.shape), edge.dtype or "") if p)
    if details:
        text += "\n" + details
    return text


class GraphvizRenderer:
    def render(self, graph: Graph, output_path: str | Path) -> None:
        dg = graphviz.Digraph(format="svg", graph_attr={"rankdir": "TB", "ranksep": "0.3"}) # TB is top to bottom, the hierarchical layout
        dg.node_attr.update(
            shape="box", style="rounded,filled", fontsize="10", fontname="Tahoma"
        )
        dg.edge_attr.update(arrowsize="0.5", fontsize="9", fontname="Tahoma")

        for node in graph.nodes():
            border = node.viz.get("border_color", DEFAULT_BORDER_COLOR)
            dg.node(
                str(node.node_id),            # rendering nodes by ID
                label=_node_label(node),
                fillcolor=FILLCOLOR_BY_TYPE.get(node.op_type, DEFAULT_FILLCOLOR),
                color=border,
                penwidth="3" if "border_color" in node.viz else "1",
            )
        for edge in graph.edges():
            dg.edge(str(edge.from_node), str(edge.to_node), label=_edge_label(edge))

        try:
            svg = dg.pipe(format="svg")       # run `dot`, get SVG bytes back
            Path(output_path).write_bytes(svg)
        except graphviz.ExecutableNotFound as exc:
            raise RenderError(
                "Graphviz 'dot' executable not found. Install Graphviz and add it to PATH."
            ) from exc
        except (graphviz.CalledProcessError, OSError) as exc:
            raise RenderError(f"Could not render graph to {output_path}: {exc}") from exc