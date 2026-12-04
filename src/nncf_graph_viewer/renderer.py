from html import escape
from pathlib import Path

import graphviz

from nncf_graph_viewer.errors import RenderError
from nncf_graph_viewer.graph import Edge, Graph, Node
from nncf_graph_viewer.formatting import format_shape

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
    details = " ".join(p for p in (format_shape(edge.shape), edge.dtype or "") if p)
    if details:
        text += "\n" + details
    return text


class GraphvizRenderer():
    def __init__(self, fast_layout: bool = False) -> None:
        #self._compact_edges = compact_edges # tried compact mode for edges, didn't see speedup
        self._fast_layout = fast_layout
    
    def render(self, graph: Graph, output_path: str | Path) -> None:
        dg = graphviz.Digraph(format="svg", graph_attr={"rankdir": "TB", "ranksep": "0.3"}) # TB is top to bottom, the hierarchical layout
        dg.node_attr.update(
            shape="box", style="rounded,filled", fontsize="10", fontname="Tahoma"
        )
        dg.edge_attr.update(arrowsize="0.5", fontsize="9", fontname="Tahoma")
        if self._fast_layout:
            # temporary changing the args to investigate which one is responsible for speedup
            dg.graph_attr.update(mclimit="0.1", nslimit="1", nslimit1="1", splines="false")
            #dg.graph_attr.update(mclimit="0.1")
            #dg.graph_attr.update(splines="false")
            #dg.graph_attr.update(nslimit="1", nslimit1="1")
            #dg.graph_attr.update(mclimit="0.1", nslimit="1", nslimit1="1")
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
            '''if self._compact_edges: # compact edges version, didn't show speedup
                # head/tail labels do not take part in layout, so dot stays faster
                dg.edge(str(edge.from_node), str(edge.to_node),
                        taillabel=str(edge.from_port), headlabel=str(edge.to_port))
            else:
                dg.edge(str(edge.from_node), str(edge.to_node), label=_edge_label(edge))'''

        try:
            svg = dg.pipe(format="svg")       # run `dot`, get SVG bytes back
            Path(output_path).write_bytes(svg)
        except graphviz.ExecutableNotFound as exc:
            raise RenderError(
                "Graphviz 'dot' executable not found. Install Graphviz and add it to PATH."
            ) from exc
        except (graphviz.CalledProcessError, OSError) as exc:
            raise RenderError(f"Could not render graph to {output_path}: {exc}") from exc