"""Build a verified CUDA serving bundle with fused attention in mixed precision.

The velocity graph is specialized for the service's equal-width, unpadded
windows. Keep the original general-purpose export for training/parity tooling.
Run: python -m streaming_app.optimize_onnx --source streaming_app/onnx --output streaming_app/onnx/cuda
"""

import argparse
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np


def fuse_attention(model):
    """Fuse the exporter's SDPA blocks, rejecting unsupported QK norms/RoPE.

    This deliberately checks the projection-to-head paths rather than silently
    bypassing extra transforms in a differently configured checkpoint.
    """
    import onnx
    from onnx import helper, numpy_helper
    from onnxruntime.transformers.onnx_model import OnnxModel

    named = {n.name: n for n in model.graph.node}
    producers = {output: n for n in model.graph.node for output in n.output}
    replacements = {}
    softmax_count = sum(n.op_type == "Softmax" for n in model.graph.node)

    def parent(node, index, kind):
        result = producers[node.input[index]]
        if result.op_type != kind:
            raise ValueError(f"Unsupported attention path at {node.name}: expected {kind}")
        return result

    def permutation(node):
        return next(list(a.ints) for a in node.attribute if a.name == "perm")

    for node in model.graph.node:
        if not node.name.endswith("/attn/Reshape_4"):
            continue
        prefix = node.name.rsplit("/", 1)[0]
        transpose = parent(node, 0, "Transpose")
        if permutation(transpose) != [0, 2, 1, 3]:
            raise ValueError("Unsupported attention output layout")
        attended = parent(transpose, 0, "MatMul")
        probabilities = parent(attended, 0, "Softmax")
        scores = parent(probabilities, 0, "Add")
        qk = parent(scores, 0, "MatMul")
        query_mul, key_mul = parent(qk, 0, "Mul"), parent(qk, 1, "Mul")
        query = parent(query_mul, 0, "Transpose")
        key = parent(key_mul, 0, "Transpose")
        value = parent(attended, 1, "Transpose")
        if permutation(query) != [0, 2, 1, 3] or permutation(key) != [0, 2, 3, 1] or permutation(value) != [0, 2, 1, 3]:
            raise ValueError("Unsupported attention head layout")
        projections = []
        heads = []
        for transposed, kind in ((query, "q"), (key, "k"), (value, "v")):
            reshaped = parent(transposed, 0, "Reshape")
            projection = named[prefix + f"/to_{kind}/Add"]
            if reshaped.input[0] != projection.output[0]:
                raise ValueError("Attention has additional QK normalization or rotary transforms; cannot fuse")
            shape = parent(reshaped, 1, "Concat")
            head_count = parent(shape, 2, "Constant")
            heads.append(int(numpy_helper.to_array(head_count.attribute[0].t).item()))
            projections.append(projection.output[0])
        if len(set(heads)) != 1:
            raise ValueError("Mismatched attention head counts")
        # The upstream exporter implements standard head_dim**-0.5 SDPA.
        # The service batches only equal-width windows, so no key padding is
        # required. Omitting this mask allows ORT's FlashAttention kernel.
        replacements[node.name] = helper.make_node(
            "MultiHeadAttention",
            projections,
            list(node.output),
            name=prefix + "/FusedAttention",
            domain="com.microsoft",
            num_heads=heads[0],
        )
    if not replacements or len(replacements) != softmax_count:
        raise ValueError(f"Expected to fuse every attention block; fused {len(replacements)}/{softmax_count}")
    nodes = [replacements.get(n.name, n) for n in model.graph.node]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    if not any(x.domain == "com.microsoft" for x in model.opset_import):
        model.opset_import.append(helper.make_opsetid("com.microsoft", 1))
    optimizer = OnnxModel(model)
    optimizer.prune_graph()
    optimizer.remove_unused_constant()
    optimizer.topological_sort()
    onnx.checker.check_model(optimizer.model)
    return optimizer.model, len(replacements)


def optimize_bundle(source, output, *, precision="attention-fp16"):
    import onnx
    import onnxruntime as ort
    from onnx import TensorProto, helper
    from onnxruntime.transformers.fusion_options import FusionOptions
    from onnxruntime.transformers.optimizer import optimize_model

    source, output = Path(source).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Bundle destination already exists: {output}")
    if "CUDAExecutionProvider" not in ort.get_available_providers():
        raise RuntimeError("Verification requires onnxruntime-gpu and a CUDA device")
    ort.preload_dlls()
    manifest = json.loads((source / "manifest.json").read_text())
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".optimize-", dir=output.parent) as directory:
        staging = Path(directory) / "bundle"
        staging.mkdir()
        # Durations, conditioning, flow updates and Vocos stay FP32. Cast only
        # Q/K/V at the attention boundary to allow FlashAttention in ORT.
        for path in source.iterdir():
            if path.is_file() and path.name != "velocity.onnx":
                shutil.copy2(path, staging / path.name)
        model, fused = fuse_attention(onnx.load(source / "velocity.onnx"))
        if precision == "attention-fp16":
            nodes = []
            for node in model.graph.node:
                if node.op_type == "MultiHeadAttention":
                    inputs = []
                    for index, name in enumerate(node.input):
                        cast = name + "_attention_fp16"
                        nodes.append(
                            helper.make_node(
                                "Cast", [name], [cast], name=node.name + f"/Cast{index}", to=TensorProto.FLOAT16
                            )
                        )
                        inputs.append(cast)
                    output_name = node.output[0]
                    node.input[:] = inputs
                    node.output[:] = [output_name + "_attention_fp16"]
                    nodes.append(node)
                    nodes.append(
                        helper.make_node(
                            "Cast",
                            list(node.output),
                            [output_name],
                            name=node.name + "/CastOutput",
                            to=TensorProto.FLOAT,
                        )
                    )
                else:
                    nodes.append(node)
            del model.graph.node[:]
            model.graph.node.extend(nodes)
        onnx.save(model, staging / "velocity.onnx")
        # Fuse residual LayerNorm and GELU subgraphs as well as attention.
        fusion_options = FusionOptions("unet")
        fusion_options.enable_packed_qkv = False
        fused_model = optimize_model(
            str(staging / "velocity.onnx"),
            model_type="unet",
            optimization_options=fusion_options,
            opt_level=0,
        )
        statistics = fused_model.get_fused_operator_statistics()
        fused_model.save_model_to_file(str(staging / "velocity.onnx"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        providers = [("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC", "use_tf32": "0"})]
        reference = ort.InferenceSession(str(source / "velocity.onnx"), options, providers=providers)
        optimized = ort.InferenceSession(str(staging / "velocity.onnx"), options, providers=providers)
        if any("CUDAExecutionProvider" not in s.get_providers() for s in (reference, optimized)):
            raise RuntimeError("CUDA provider did not initialize")
        for session in (reference, optimized):
            session.disable_fallback()
        reports = []
        rng = np.random.default_rng(123)
        for batch, width in ((1, 9), (2, 90), (3, 120), (8, 37)):
            feed = {
                "x": rng.standard_normal((batch, manifest["n_feats"], width), dtype=np.float32),
                "mask": np.ones((batch, 1, width), np.float32),
                "times": rng.random((batch, width), dtype=np.float32),
                "condition": rng.standard_normal((batch, manifest["n_feats"], width), dtype=np.float32),
                "speaker": rng.standard_normal((batch, manifest["speaker_dim"]), dtype=np.float32),
                "style": rng.standard_normal((batch, manifest["style_dim"]), dtype=np.float32),
            }
            # Exercise the frozen-prefix time schedule too.
            feed["times"][:, : min(3, width)] = 1
            expected = reference.run(None, feed)[0]
            actual = optimized.run(
                None, {k: v for k, v in feed.items() if k in {x.name for x in optimized.get_inputs()}}
            )[0]
            error = actual - expected
            relative_rms = float(np.sqrt(np.mean(error**2)) / max(np.sqrt(np.mean(expected**2)), 1e-6))
            max_abs = float(np.abs(error).max())
            if not np.isfinite(actual).all() or relative_rms > (0.005 if precision == "attention-fp16" else 1e-5):
                raise ValueError(f"Optimized velocity parity failed: batch={batch}, width={width}, RMS={relative_rms}")
            reports.append(
                {"batch": batch, "frames": width, "max_abs_error": max_abs, "relative_rms_error": relative_rms}
            )
        manifest["optimization"] = {
            "precision": precision,
            "fused_attention_blocks": fused,
            "unpadded_velocity": True,
            "onnxruntime": ort.__version__,
            "fused_operators": statistics,
        }
        (staging / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        with (source / "velocity.onnx").open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        (staging / "optimization.json").write_text(
            json.dumps({"source_velocity_sha256": digest, "verification": reports}, indent=2) + "\n"
        )
        staging.rename(output)
    return reports


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("streaming_app/onnx"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--precision", choices=("attention-fp16", "fp32"), default="attention-fp16")
    args = parser.parse_args()
    print(json.dumps(optimize_bundle(args.source, args.output, precision=args.precision), indent=2))


if __name__ == "__main__":
    main()
