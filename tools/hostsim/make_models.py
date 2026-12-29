"""Two tiny ONNX models with the same shape but different weights (y = relu(x @ W))."""
import sys
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

out = sys.argv[1]
for tag, seed in (("a", 1), ("b", 2)):
    w = np.random.default_rng(seed).normal(size=(64, 32)).astype(np.float32)
    w.tofile(f"{out}/{tag}.weights")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["x", "W"], ["m"]), helper.make_node("Relu", ["m"], ["y"])],
        "tiny",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 32])],
        [numpy_helper.from_array(w, "W")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, f"{out}/{tag}.onnx")
