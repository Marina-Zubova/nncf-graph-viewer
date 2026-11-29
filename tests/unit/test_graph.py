import pytest

from nncf_graph_viewer.errors import GraphError
from nncf_graph_viewer.graph import Edge, Graph, Node

def test_create_node_and_edge(): # checks that node and edge classes store their fields and have the right defaults
    node = Node(node_id=2, node_name="mm", op_type="MatMul")
    edge = Edge(from_node=0, from_port=0, to_node=2, to_port=1, shape=(1, 768), dtype="f32")

    assert node.attributes == {} and node.viz == {}
    assert edge.to_port == 1
    assert edge.shape == (1, 768)

def test_add_nodes_and_edge(): # connects output port 0 of node 0 to input port 1 of node 2
    g = Graph()
    g.add_node(Node(0, "input", "Parameter"))
    g.add_node(Node(2, "mm", "MatMul"))
    g.add_edge(Edge(0, 0, 2, 1))

    assert g.out_edges(0)[0].to_port == 1
    assert g.in_edges(2)[0].from_node == 0


def test_duplicate_node_id_rejected(): # adds node ID 0, then tries to add another node with ID 0 inside pytest.raises
    g = Graph()
    g.add_node(Node(0, "a", "Add"))
    with pytest.raises(GraphError):
        g.add_node(Node(0, "b", "Add"))


def test_duplicate_names_allowed():
    g = Graph()
    g.add_node(Node(0, "same", "Add"))
    g.add_node(Node(1, "same", "Add"))
    
    assert g.node(0).node_name == g.node(1).node_name == "same"   


def test_edge_to_missing_node_rejected():
    g = Graph()
    g.add_node(Node(0, "a", "Add"))
    with pytest.raises(GraphError):
        g.add_edge(Edge(0, 0, 99, 0)) # expect GraphError as node 99 does not exist


def test_multiple_edges_between_same_nodes():
    g = Graph()
    g.add_node(Node(0, "split", "Split"))
    g.add_node(Node(1, "add", "Add"))
    g.add_edge(Edge(0, 0, 1, 0))
    g.add_edge(Edge(0, 1, 1, 1))

    assert len(g.out_edges(0)) == 2
    assert [e.from_port for e in g.out_edges(0)] == [0, 1]
    assert [e.to_port for e in g.out_edges(0)] == [0, 1]

    
def test_dynamic_and_missing_shapes():
    g = Graph()
    g.add_node(Node(0, "a", "Parameter"))
    g.add_node(Node(1, "b", "Add"))
    g.add_node(Node(2, "c", "Result"))
    g.add_edge(Edge(0, 0, 1, 0, shape=(None, 128), dtype="f32"))  # batch dim dynamic
    g.add_edge(Edge(1, 0, 2, 0))                                   # no metadata at all

    assert g.in_edges(1)[0].shape == (None, 128)
    assert g.in_edges(2)[0].shape is None
    assert g.in_edges(2)[0].dtype is None