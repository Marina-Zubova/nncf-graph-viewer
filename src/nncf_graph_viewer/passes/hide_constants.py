from nncf_graph_viewer.formatting import format_shape
from nncf_graph_viewer.graph import Edge, Graph
from nncf_graph_viewer.passes.base import TransformationPass
from nncf_graph_viewer.passes.registry import register_pass

def _describe_tensor(edge: Edge) -> str:
    # Only dtype and shape are shown; tensor values are never read or copied.
    shape = format_shape(edge.shape, sep=", ") if edge.shape is not None else "[?]"
    return f"{edge.dtype or '?'}{shape}"

@register_pass("hide-constants")
class HideConstantsPass(TransformationPass):
    def apply(self, graph: Graph) -> Graph:
        constants = [n for n in graph.nodes() if n.op_type == "Constant"] # collecting constant nodes

        for const in constants:
            edges = list(graph.out_edges(const.node_id))   # collecting constant edges
               
            shared = len({e.to_node for e in edges}) > 1 # Shared = more than one consumer node

            for edge in edges:
                text = _describe_tensor(edge)
                if shared:
                    text += f" (shared: {const.node_id})"
                # The key is the destination input port, so the port index is preserved.
                graph.node(edge.to_node).attributes[f"[{edge.to_port}]"] = text
                graph.remove_edge(edge) # removing edges

            # Remove the node only once no connections remain.
            if not graph.out_edges(const.node_id) and not graph.in_edges(const.node_id):
                graph.remove_node(const.node_id)
        return graph