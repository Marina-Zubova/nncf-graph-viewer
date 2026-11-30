import openvino as ov
model = ov.Core().read_model("models/tiny.xml")
op = model.get_ordered_ops()[2]      # the MatMul
print("all methods of a node")
[print(method) for method in dir(op)]
print("---------------------------------------")
print("built-in docs on inputs")
help(op.inputs)                      
inp = op.inputs()[1]
print("---------------------------------------")
print("all methods of an Input")
[print(method) for method in dir(inp)]
print("---------------------------------------")
print("all methods of an Output")
[print(method) for method in dir(inp.get_source_output())]