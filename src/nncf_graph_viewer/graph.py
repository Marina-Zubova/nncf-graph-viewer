
from dataclasses import dataclass
from dataclasses import field
from typing import Any

from nncf_graph_viewer.errors import GraphError

from collections.abc import Iterator
from dataclasses import replace

@dataclass
class Node:
    node_id: int
    node_name: str
    op_type: str
    attributes: dict[str, str] = field(default_factory=dict)
    viz: dict[str, Any] = field(default_factory=dict)  # visualization metadata

@dataclass(frozen=True)
class Edge:
    from_node: int
    from_port: int
    to_node: int
    to_port: int
    shape: tuple[int | None, ...] | None = None
    dtype: str | None = None

class Graph:
    def __init__(self) -> None:
        self._nodes: dict[int, Node] = {} # dict of nodes of a graph, search by ID
        self._in_edges: dict[int, list[Edge]] = {}  # edges coming into the node
        self._out_edges: dict[int, list[Edge]] = {} # edges coming out of the node

    def add_node(self, node: Node) -> None:
        if node.node_id in self._nodes:
            raise GraphError(f"Node with id {node.node_id} already exists") # nodes with the same ID are not allowed
        self._nodes[node.node_id] = node
        self._in_edges[node.node_id] = []
        self._out_edges[node.node_id] = []

    def _check_node(self, node_id: int) -> None: # internal helper to check if node exists
            if node_id not in self._nodes:
                raise GraphError(f"Node {node_id} does not exist")
            
    def add_edge(self, edge: Edge) -> None:
        self._check_node(edge.from_node)
        self._check_node(edge.to_node)
        self._out_edges[edge.from_node].append(edge)
        self._in_edges[edge.to_node].append(edge)
    
    def node(self, node_id: int) -> Node: # node lookup
        self._check_node(node_id)
        return self._nodes[node_id]

    def in_edges(self, node_id: int) -> list[Edge]: # all edges going into the node
        self._check_node(node_id)
        return self._in_edges[node_id]

    def out_edges(self, node_id: int) -> list[Edge]: # all edges going out of the node
        self._check_node(node_id)
        return self._out_edges[node_id]

    def remove_edge(self, edge: Edge) -> None: # removing edge from both tables
        if edge not in self._out_edges.get(edge.from_node, []):
            raise GraphError("Edge is not in the graph")
        self._out_edges[edge.from_node].remove(edge)
        self._in_edges[edge.to_node].remove(edge)

    def remove_node(self, node_id: int) -> None: # removing node's edges from both tables, node ID from the graph
        self._check_node(node_id)
        for edge in list(self._in_edges[node_id]):
            self.remove_edge(edge)
        for edge in list(self._out_edges[node_id]):
            self.remove_edge(edge)
        del self._nodes[node_id]
        del self._in_edges[node_id]
        del self._out_edges[node_id]

    def nodes(self) -> Iterator[Node]: # iterator for nodes
        return iter(self._nodes.values())

    def edges(self) -> Iterator[Edge]: # iterator for edges
        for out_list in self._out_edges.values():
            yield from out_list

    @property
    def num_nodes(self) -> int: # get number of nodes in the graph
        return len(self._nodes)

    @property
    def num_edges(self) -> int: # get number of edges in the graph
        return sum(len(out_list) for out_list in self._out_edges.values())

    def copy(self) -> "Graph":
        new_graph = Graph()
        for node in self._nodes.values():
            # Creating a new Node with its own dicts to avoid modifications in the original graph
            new_graph.add_node(
                replace(node, attributes=dict(node.attributes), viz=dict(node.viz))
            )
        for edge in self.edges():
            # Edge is frozen (immutable), 44444so the same object can be shared safely.
            new_graph.add_edge(edge)
        return new_graph