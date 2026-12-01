import pytest

from nncf_graph_viewer.graph import Edge, Graph, Node
from nncf_graph_viewer.passes.highlight_nodes import HighlightNodesPass

def make_graph() -> Graph:
    g = Graph()
    g.add_node(Node(0, "input", "Parameter"))
    g.add_node(Node(1, "mm", "MatMul"))
    g.add_node(Node(2, "add", "Add"))
    g.add_edge(Edge(0, 0, 1, 0))
    g.add_edge(Edge(1, 0, 2, 0))
    return g

def test_only_matching_nodes_are_highlighted():
    g = HighlightNodesPass(["mm"]).apply(make_graph())

    assert g.node(1).viz == {"border_color": "red"}
    assert g.node(0).viz == {}          # others unchanged
    assert g.node(2).viz == {}

def test_all_nodes_with_duplicate_names_are_highlighted():
    g = make_graph()
    g.add_node(Node(3, "mm", "MatMul"))   # same name as node 1
    HighlightNodesPass(["mm"]).apply(g)

    assert g.node(1).viz["border_color"] == "red"
    assert g.node(3).viz["border_color"] == "red"

def test_unknown_or_empty_name_list_changes_nothing():
    g = make_graph()
    HighlightNodesPass(["nope"]).apply(g)
    HighlightNodesPass([]).apply(g)

    assert all(n.viz == {} for n in g.nodes())


def test_structure_is_preserved():
    g = HighlightNodesPass(["mm"]).apply(make_graph())

    assert g.num_nodes == 3 and g.num_edges == 2