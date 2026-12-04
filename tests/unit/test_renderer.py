import xml.etree.ElementTree as ET

import pytest

from nncf_graph_viewer.errors import RenderError
from nncf_graph_viewer.graph import Edge, Graph, Node
from nncf_graph_viewer.renderer import GraphvizRenderer


def make_graph() -> Graph: # small graph with awkward cases
    g = Graph()
    g.add_node(Node(0, "input", "Parameter"))
    g.add_node(Node(1, "w", "Constant", {"dtype": "f32"}))
    g.add_node(Node(2, "mm", "MatMul"))
    g.add_node(Node(3, "weird", "SomeFutureOp"))      # unknown type
    g.add_edge(Edge(0, 0, 2, 0, (None, 768), "f32"))
    g.add_edge(Edge(1, 0, 2, 1, (768, 1024), "f32"))
    g.add_edge(Edge(2, 0, 3, 0))                       # no metadata
    return g


def render(g: Graph, tmp_path) -> str: # returns svg as text
    out = tmp_path / "g.svg"
    GraphvizRenderer().render(g, out)
    return out.read_text(encoding="utf-8")


def test_produces_valid_svg(tmp_path): # checking if XML is nor brocken
    svg = render(make_graph(), tmp_path)
    root = ET.fromstring(svg)                          
    assert root.tag.endswith("svg")


def test_shows_types_and_ports(tmp_path): # checking if operation types and port information is visible in SVG
    svg = render(make_graph(), tmp_path)
    assert "MatMul" in svg and "SomeFutureOp" in svg
    assert "out 0 → in 1" in svg


def test_highlight_metadata_reflected(tmp_path):
    g = make_graph()
    assert "red" not in render(g, tmp_path) # with no metadata, nothing should be highlighted in red
    g.node(2).viz["border_color"] = "red" # highlighting a node in red
    assert 'stroke="red"' in render(g, tmp_path) # checking if red border will show up


def test_duplicate_names_are_separate_nodes(tmp_path): # nodes with same names are displayed as separate boxes in SVG
    g = Graph()
    g.add_node(Node(0, "same", "Add"))
    g.add_node(Node(1, "same", "Add"))
    svg = render(g, tmp_path)
    assert svg.count('class="node"') == 2

def test_only_highlighted_node_changes(tmp_path):
    g = make_graph()
    g.node(2).viz["border_color"] = "red"
    svg = render(g, tmp_path)
    assert svg.count('stroke="red"') == 1      # one highlighted node, not all


def test_attributes_and_dynamic_shape_are_shown(tmp_path):
    svg = render(make_graph(), tmp_path)
    assert "dtype: f32" in svg                  # node attribute
    assert "[?,768]" in svg                     # None dimension printed as ?


def test_unwritable_path_raises_render_error(tmp_path):
    bad_path = tmp_path / "no_such_folder" / "out.svg"
    with pytest.raises(RenderError):
        GraphvizRenderer().render(make_graph(), bad_path)

def test_fast_layout_produces_valid_svg(tmp_path):
    out = tmp_path / "fast.svg"
    GraphvizRenderer(fast_layout=True).render(make_graph(), out)

    root = ET.fromstring(out.read_text(encoding="utf-8"))
    assert root.tag.endswith("svg")
    assert "MatMul" in out.read_text(encoding="utf-8")