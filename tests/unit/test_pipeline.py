import pytest

from nncf_graph_viewer.errors import PassConfigError, UnknownPassError
from nncf_graph_viewer.graph import Edge, Graph, Node
from nncf_graph_viewer.passes.base import TransformationPass
from nncf_graph_viewer.passes.pipeline import PassSpec, Pipeline
from nncf_graph_viewer.passes.registry import create_pass


class Recorder(TransformationPass):
    def __init__(self, label: str, log: list[str]) -> None:
        self.label, self.log = label, log

    def apply(self, graph: Graph) -> Graph:
        self.log.append(self.label)
        return graph


def make_graph() -> Graph:
    g = Graph()
    g.add_node(Node(0, "input", "Parameter"))
    g.add_node(Node(1, "w", "Constant"))
    g.add_node(Node(2, "mm", "MatMul"))
    g.add_edge(Edge(0, 0, 2, 0, (1, 4), "f32"))
    g.add_edge(Edge(1, 0, 2, 1, (4, 4), "f32"))
    return g


def test_passes_run_in_specified_order():
    log: list[str] = []
    Pipeline([Recorder("a", log), Recorder("b", log), Recorder("c", log)]).run(make_graph())
    assert log == ["a", "b", "c"]


def test_original_graph_is_not_modified():
    original = make_graph()
    Pipeline.from_specs([PassSpec("hide-constants"),
                         PassSpec("highlight-nodes", {"node_names": ["mm"]})]).run(original)

    assert original.num_nodes == 3 and original.num_edges == 2
    assert original.node(2).attributes == {} and original.node(2).viz == {}


def test_multiple_real_passes_combine_and_graph_stays_valid():
    result = Pipeline.from_specs([
        PassSpec("highlight-nodes", {"node_names": ["mm"]}),
        PassSpec("hide-constants"),
    ]).run(make_graph())

    assert result.num_nodes == 2 and result.num_edges == 1
    assert result.node(2).viz["border_color"] == "red"
    assert "[1]" in result.node(2).attributes


def test_disabled_pass_is_skipped():
    result = Pipeline.from_specs([PassSpec("hide-constants", enabled=False)]).run(make_graph())
    assert result.num_nodes == 3


def test_empty_pipeline_returns_equal_copy():
    original = make_graph()
    result = Pipeline([]).run(original)
    assert result is not original and result.num_nodes == 3


def test_unknown_pass_name_raises():
    with pytest.raises(UnknownPassError):
        create_pass("does-not-exist")


def test_invalid_pass_options_raise():
    with pytest.raises(PassConfigError):
        create_pass("hide-constants", bogus=1)