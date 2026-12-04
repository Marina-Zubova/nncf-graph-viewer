import numpy as np
import openvino as ov
import pytest
from openvino import opset13 as ops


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