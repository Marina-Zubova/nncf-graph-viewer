import numpy as np
import openvino as ov

try:
    from openvino import opset13 as ops
except ImportError:
    import openvino.runtime.opset13 as ops

param = ops.parameter([1, 768], np.float32, name="input")
w = ops.constant(np.zeros((768, 1024), np.float32), name="w")
mm = ops.matmul(param, w, False, False)
mm.set_friendly_name("mm")
bias = ops.constant(np.zeros((1, 1024), np.float32), name="bias")
add = ops.add(mm, bias)
add.set_friendly_name("add")
res = ops.result(add, name="output")

model = ov.Model([res], [param], "tiny")
ov.save_model(model, "models/tiny.xml", compress_to_fp16=False)

loaded = ov.Core().read_model("models/tiny.xml")

for op in loaded.get_ordered_ops():
    print(f"{op.get_type_name():10} name={op.get_friendly_name()}")
    for inp in op.inputs():
        src = inp.get_source_output()
        print(
            f"    in {inp.get_index()} <- {src.get_node().get_friendly_name()} "
            f"out {src.get_index()}  shape={src.get_partial_shape()} "
            f"dtype={src.get_element_type()}"
        )