import numpy as np
import openvino as ov
import pytest
from openvino import opset13 as ops

from nncf_graph_viewer.errors import ModelLoadError
from nncf_graph_viewer.parsers.openvino_parser import OpenVINOParser


@pytest.fixture
def tiny_model_path(tmp_path):
    param = ops.parameter([1, 768], np.float32, name="input")
    w = ops.constant(np.zeros((768, 1024), np.float32), name="w")
    mm = ops.matmul(param, w, False, False)
    mm.set_friendly_name("mm")
    bias = ops.constant(np.zeros((1, 1024), np.float32), name="bias")
    add = ops.add(mm, bias)
    add.set_friendly_name("add")
    res = ops.result(add, name="output")
    model = ov.Model([res], [param], "tiny")

    path = tmp_path / "tiny.xml"
    ov.save_model(model, str(path), compress_to_fp16=False)
    return path


def test_parser_extracts_nodes(tiny_model_path):
    g = OpenVINOParser().parse(tiny_model_path)

    assert g.num_nodes == 6
    assert g.num_edges == 5
    assert sorted(n.op_type for n in g.nodes()) == [
        "Add", "Constant", "Constant", "MatMul", "Parameter", "Result"
    ]


def test_parser_preserves_ports_and_metadata(tiny_model_path):
    g = OpenVINOParser().parse(tiny_model_path)
    matmul = next(n for n in g.nodes() if n.op_type == "MatMul")

    by_port = {e.to_port: e for e in g.in_edges(matmul.node_id)}
    assert g.node(by_port[0].from_node).op_type == "Parameter"
    assert g.node(by_port[1].from_node).op_type == "Constant"
    assert by_port[0].shape == (1, 768)
    assert by_port[1].shape == (768, 1024)
    assert by_port[1].dtype == "f32"


def test_parser_handles_dynamic_shape(tmp_path):
    param = ops.parameter([-1, 128], np.float32, name="input")  # dynamic batch
    res = ops.result(ops.relu(param), name="output")
    path = tmp_path / "dyn.xml"
    ov.save_model(ov.Model([res], [param], "dyn"), str(path))

    g = OpenVINOParser().parse(path)
    assert all(e.shape == (None, 128) for e in g.edges())


def test_parser_rejects_missing_file(tmp_path):
    with pytest.raises(ModelLoadError):
        OpenVINOParser().parse(tmp_path / "nope.xml")


def test_parser_rejects_wrong_extension(tmp_path):
    bad = tmp_path / "model.onnx"
    bad.write_text("x")
    with pytest.raises(ModelLoadError):
        OpenVINOParser().parse(bad)


def test_parser_rejects_corrupt_xml(tmp_path):
    bad = tmp_path / "broken.xml"
    bad.write_text("this is not a model")
    with pytest.raises(ModelLoadError):
        OpenVINOParser().parse(bad)