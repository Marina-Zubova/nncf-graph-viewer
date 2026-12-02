import pytest

from nncf_graph_viewer.graph import Edge, Graph, Node
from nncf_graph_viewer.passes.hide_constants import HideConstantsPass


def make_graph() -> Graph:
    """input(0) -> mm(2) <- w(1, Constant)"""
    g = Graph()
    g.add_node(Node(0, "input", "Parameter"))
    g.add_node(Node(1, "w", "Constant"))
    g.add_node(Node(2, "mm", "MatMul"))
    g.add_edge(Edge(0, 0, 2, 0, (1, 768), "f32"))
    g.add_edge(Edge(1, 0, 2, 1, (768, 1024), "f32"))
    return g

def test_single_consumer_gets_attribute_without_marker():
    g = HideConstantsPass().apply(make_graph())

    assert g.node(2).attributes == {"[1]": "f32[768, 1024]"}

def test_constant_node_and_its_edge_are_removed():
    g = HideConstantsPass().apply(make_graph())

    assert [n.node_id for n in g.nodes()] == [0, 2]
    assert g.num_edges == 1


def test_unrelated_connections_are_preserved():
    g = HideConstantsPass().apply(make_graph())

    (edge,) = g.in_edges(2)
    assert (edge.from_node, edge.from_port, edge.to_port) == (0, 0, 0)
    assert edge.shape == (1, 768)


def test_port_index_is_preserved():
    g = Graph()
    g.add_node(Node(0, "c", "Constant"))
    g.add_node(Node(1, "add", "Add"))
    g.add_edge(Edge(0, 0, 1, 0, (1,), "f32"))      # Constant on port 0
    HideConstantsPass().apply(g)

    assert list(g.node(1).attributes) == ["[0]"]


def test_shared_constant_marks_every_consumer_with_its_id():
    g = make_graph()
    g.add_node(Node(3, "mm2", "MatMul"))
    g.add_edge(Edge(0, 0, 3, 0, (1, 768), "f32"))
    g.add_edge(Edge(1, 0, 3, 1, (768, 1024), "f32"))
    HideConstantsPass().apply(g)

    assert g.node(2).attributes == {"[1]": "f32[768, 1024] (shared: 1)"}
    assert g.node(3).attributes == {"[1]": "f32[768, 1024] (shared: 1)"}
    assert g.num_nodes == 3                         # the Constant is gone


def test_two_ports_of_same_consumer_is_not_shared():
    g = Graph()
    g.add_node(Node(0, "c", "Constant"))
    g.add_node(Node(1, "mul", "Multiply"))
    g.add_edge(Edge(0, 0, 1, 0, (4,), "f32"))
    g.add_edge(Edge(0, 0, 1, 1, (4,), "f32"))
    HideConstantsPass().apply(g)

    assert g.node(1).attributes == {"[0]": "f32[4]", "[1]": "f32[4]"}
    assert g.num_nodes == 1 and g.num_edges == 0


def test_missing_metadata_does_not_crash():
    g = Graph()
    g.add_node(Node(0, "c", "Constant"))
    g.add_node(Node(1, "op", "Add"))
    g.add_edge(Edge(0, 0, 1, 0))                    # no shape, no dtype
    HideConstantsPass().apply(g)

    assert g.node(1).attributes == {"[0]": "?[?]"}


def test_dynamic_dimension_is_shown_as_question_mark():
    g = Graph()
    g.add_node(Node(0, "c", "Constant"))
    g.add_node(Node(1, "op", "Add"))
    g.add_edge(Edge(0, 0, 1, 0, (None, 8), "f32"))
    HideConstantsPass().apply(g)

    assert g.node(1).attributes == {"[0]": "f32[?, 8]"}


def test_graph_without_constants_is_unchanged():
    g = Graph()
    g.add_node(Node(0, "a", "Parameter"))
    g.add_node(Node(1, "b", "Result"))
    g.add_edge(Edge(0, 0, 1, 0))
    HideConstantsPass().apply(g)

    assert g.num_nodes == 2 and g.num_edges == 1
    assert g.node(1).attributes == {}


def test_constant_convert_chain_hides_constant_keeps_convert():
    g = Graph()
    g.add_node(Node(0, "w16", "Constant"))
    g.add_node(Node(1, "w", "Convert"))
    g.add_node(Node(2, "mm", "MatMul"))
    g.add_edge(Edge(0, 0, 1, 0, (4, 4), "f16"))
    g.add_edge(Edge(1, 0, 2, 1, (4, 4), "f32"))
    HideConstantsPass().apply(g)

    assert [n.op_type for n in g.nodes()] == ["Convert", "MatMul"]
    assert g.node(1).attributes == {"[0]": "f16[4, 4]"}
    assert g.num_edges == 1                         # Convert -> MatMul survives


def test_running_twice_changes_nothing_more():
    g = HideConstantsPass().apply(make_graph())
    before = (g.num_nodes, g.num_edges, dict(g.node(2).attributes))
    HideConstantsPass().apply(g)

    assert (g.num_nodes, g.num_edges, dict(g.node(2).attributes)) == before


def test_original_graph_untouched_when_run_on_a_copy():
    original = make_graph()
    HideConstantsPass().apply(original.copy())

    assert original.num_nodes == 3 and original.num_edges == 2
    assert original.node(2).attributes == {}