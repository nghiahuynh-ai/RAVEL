"""Numerical parity and safety of the serving attention graph rewrite."""

import copy

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto as T, helper as h, numpy_helper as nh

from streaming_app.optimize_onnx import fuse_attention


def attention_graph():
    prefix = "/block/attn"
    nodes = []
    for name, value in (("b", [0]), ("s", [0]), ("heads", [2]), ("dim", [4])):
        nodes.append(h.make_node("Constant", [], [name], name=name, value=nh.from_array(np.array(value, np.int64))))
    nodes.append(h.make_node("Concat", ["b", "s", "heads", "dim"], ["head_shape"], axis=0))
    for kind in ("q", "k", "v"):
        nodes.extend(
            [
                h.make_node("Add", [kind, "zero"], [kind + "_projection"], name=prefix + f"/to_{kind}/Add"),
                h.make_node(
                    "Reshape", [kind + "_projection", "head_shape"], [kind + "_heads"], name=prefix + f"/Reshape_{kind}"
                ),
                h.make_node(
                    "Transpose",
                    [kind + "_heads"],
                    [kind + "_transposed"],
                    perm=[0, 2, 3, 1] if kind == "k" else [0, 2, 1, 3],
                ),
            ]
        )
    nodes.extend(
        [
            h.make_node("Mul", ["q_transposed", "scale"], ["q_scaled"]),
            h.make_node("Mul", ["k_transposed", "scale"], ["k_scaled"]),
            h.make_node("MatMul", ["q_scaled", "k_scaled"], ["qk"]),
            h.make_node("Add", ["qk", "zero"], ["scores"]),
            h.make_node("Softmax", ["scores"], ["probabilities"], axis=-1),
            h.make_node("MatMul", ["probabilities", "v_transposed"], ["attended"]),
            h.make_node("Transpose", ["attended"], ["transposed"], perm=[0, 2, 1, 3]),
            h.make_node("Reshape", ["transposed", "output_shape"], ["output"], name=prefix + "/Reshape_4"),
        ]
    )
    graph = h.make_graph(
        nodes,
        "attention",
        [h.make_tensor_value_info(k, T.FLOAT, ["batch", "frames", 8]) for k in ("q", "k", "v")],
        [h.make_tensor_value_info("output", T.FLOAT, ["batch", "frames", 8])],
        initializer=[
            nh.from_array(np.array(0, np.float32), "zero"),
            nh.from_array(np.array(4**-0.25, np.float32), "scale"),
            nh.from_array(np.array([0, 0, 8], np.int64), "output_shape"),
        ],
    )
    return h.make_model(graph, opset_imports=[h.make_opsetid("", 17)], ir_version=9)


def test_fused_attention_preserves_dynamic_batch_and_window_results():
    source = attention_graph()
    fused, count = fuse_attention(copy.deepcopy(source))
    assert count == 1
    assert not any(n.op_type == "Softmax" for n in fused.graph.node)
    original = ort.InferenceSession(source.SerializeToString(), providers=["CPUExecutionProvider"])
    optimized = ort.InferenceSession(fused.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    for batch, frames in ((1, 7), (3, 11)):
        feed = {k: rng.standard_normal((batch, frames, 8), dtype=np.float32) for k in ("q", "k", "v")}
        np.testing.assert_allclose(optimized.run(None, feed)[0], original.run(None, feed)[0], atol=1e-6, rtol=1e-5)


def test_fusion_rejects_extra_query_transforms_and_missing_attention():
    model = attention_graph()
    nodes = []
    for node in model.graph.node:
        if node.name == "/block/attn/Reshape_q":
            nodes.append(h.make_node("Identity", ["q_projection"], ["query_transform"]))
            node.input[0] = "query_transform"
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    with pytest.raises(ValueError, match="additional QK normalization"):
        fuse_attention(model)
    model.graph.ClearField("node")
    with pytest.raises(ValueError, match="Expected to fuse every"):
        fuse_attention(model)
