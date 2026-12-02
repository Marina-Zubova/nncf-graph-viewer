from collections.abc import Iterable

from nncf_graph_viewer.graph import Graph
from nncf_graph_viewer.passes.base import TransformationPass

from nncf_graph_viewer.passes.registry import register_pass

HIGHLIGHT_COLOR = "red"

@register_pass("highlight-nodes")
class HighlightNodesPass(TransformationPass):
    def __init__(self, node_names: Iterable[str]) -> None:
        self._names = set(node_names)   # a set: O(1) membership check per node

    def apply(self, graph: Graph) -> Graph: # highlight all nodes whose names match, store metadata in viz
        for node in graph.nodes():
            if node.node_name in self._names:
                node.viz["border_color"] = HIGHLIGHT_COLOR  
        return graph