"""Export and verify a CFM-Forcing checkpoint plus Vocos as a dynamic ONNX bundle.

Run in the training environment with requirements-export.txt installed. Learned
networks are exported individually; duration expansion, flow integration and
iSTFT remain explicit service operations. No checkpoint is loaded at serving time.
"""

import argparse
import json
import re
import shutil
import tempfile
from pathlib import Path


def build_velocity_model(model):
    """Retain checkpoint MIRO targets inside the service's fixed input contract."""
    import torch
    from torch import nn

    class Velocity(nn.Module):
        def __init__(self):
            super().__init__()
            self.estimator = model.generator.estimator
            self.reward_conditioned = getattr(model, "reward_conditioning", None) is not None
            if self.reward_conditioned:
                # Serving has no reward controls. Export the configured targets
                # and omega rather than silently dropping reward conditioning.
                self.register_buffer("positive_bins", torch.tensor(model.reward_positive_bins, dtype=torch.long))
                self.register_buffer("negative_bins", torch.tensor(model.reward_negative_bins, dtype=torch.long))
                self.reward_scale = model.reward_guidance_scale

        def forward(self, x, mask, times, condition, speaker, style):
            kwargs = {"cond": condition, "spk_vectors": speaker, "style_vectors": style}
            if self.reward_conditioned:
                high = self.estimator(
                    x, mask, times, reward_bins=self.positive_bins[None].expand(x.shape[0], -1), **kwargs
                )
                if self.reward_scale == 0.0:
                    return high
                low = self.estimator(
                    x, mask, times, reward_bins=self.negative_bins[None].expand(x.shape[0], -1), **kwargs
                )
                return (1.0 + self.reward_scale) * high - self.reward_scale * low
            return self.estimator(x, mask, times, **kwargs)

    return Velocity()


def export_bundle(checkpoint, vocos_checkpoint, vocos_config, output):
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    from torch import nn

    from generate_by_metadata import load_momovoice_model
    from momovoice.cli import SAMPLE_RATE
    from momovoice.vocos import load_vocos
    from momovoice.vocos.streaming import validate_streaming_vocoder

    output = Path(output)
    if output.exists():
        raise FileExistsError(f"Bundle destination already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    model = load_momovoice_model(str(checkpoint), "cpu", "vocos", SAMPLE_RATE).eval()
    generator = model.generator
    if not hasattr(generator, "stream_windows"):
        raise ValueError("Export requires a CFM-Forcing checkpoint")
    if not model.spk_emb_dim or not model.style_emb_dim:
        raise ValueError("The preset voice service requires speaker- and style-conditioned checkpoints")
    generator.estimator.checkpoint_activations = False
    vocoder = load_vocos(str(vocos_checkpoint), str(vocos_config), device="cpu").eval()
    padding = validate_streaming_vocoder(vocoder, model.hop_length)
    guidance_supported = all(
        getattr(module.condition_dropout, name) is not None
        for module in (model.frontend, generator)
        for name in ("null_speaker", "null_style")
    )

    class ExportSelfAttention(nn.Module):
        """ONNX-friendly equivalent of the prenet's batch-first self attention.

        The legacy exporter bakes the example sequence length into
        ``nn.MultiheadAttention``'s internal ``view`` operations.  Keeping the
        projection weights but spelling out the self-attention makes batch and
        sequence dimensions come from tensor shapes in the exported graph.
        """

        def __init__(self, attention):
            super().__init__()
            self.in_proj_weight = attention.in_proj_weight
            self.in_proj_bias = attention.in_proj_bias
            self.out_proj = attention.out_proj
            self.num_heads = attention.num_heads
            self.head_dim = attention.head_dim
            self.scale = attention.head_dim**-0.5

        def forward(self, query, _key, _value, key_padding_mask=None, need_weights=False):
            batch = query.size(0)
            sequence = query.size(1)
            projected = nn.functional.linear(query, self.in_proj_weight, self.in_proj_bias)
            query_projection, key_projection, value_projection = projected.chunk(3, dim=-1)

            def heads(value):
                return value.reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)

            query_projection = heads(query_projection)
            key_projection = heads(key_projection)
            value_projection = heads(value_projection)
            scores = torch.matmul(query_projection, key_projection.transpose(-2, -1)) * self.scale
            if key_padding_mask is not None:
                scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
            probabilities = torch.softmax(scores, dim=-1)
            attended = torch.matmul(probabilities, value_projection)
            attended = attended.transpose(1, 2).reshape(batch, sequence, -1)
            return self.out_proj(attended), None

    # ``nn.MultiheadAttention`` is retained for training and normal inference.
    # Replace instances only on the model loaded by this export process.
    for module in model.frontend.modules():
        attention = getattr(module, "self_attn", None)
        if isinstance(attention, nn.MultiheadAttention):
            module.self_attn = ExportSelfAttention(attention)

    class Frontend(nn.Module):
        def __init__(self):
            super().__init__()
            self.frontend = model.frontend
            self.dropout = generator.condition_dropout

        def forward(self, tokens, lengths, speaker, style, drop):
            dropped = drop if guidance_supported else None
            features, logw, mask = self.frontend(tokens, lengths, speaker, style, dropped, dropped)
            speaker, style = self.dropout(speaker, style, dropped, dropped)
            return features, logw, mask, speaker, style

    class Vocoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = vocoder.backbone
            self.projection = vocoder.head.out

        def forward(self, mel):
            spectrum = self.projection(self.backbone(mel)).transpose(1, 2)
            log_magnitude, phase = spectrum.chunk(2, dim=1)
            magnitude = log_magnitude.exp().clamp(max=100)
            return magnitude * phase.cos(), magnitude * phase.sin()

    def examples(batch, text_length, frames):
        speaker = torch.randn(batch, model.spk_emb_dim)
        style = torch.randn(batch, model.style_emb_dim)
        lengths = torch.arange(batch) % 3 + text_length - 2
        tokens = torch.randint(0, model.frontend.embedding.num_embeddings, (batch, text_length))
        mask = torch.ones(batch, 1, frames)
        # Preserve the padding-mask branch in traced SDPA. Validate it later for
        # singleton and differently sized batches, including actual padding.
        mask[0, :, -2:] = 0
        condition = torch.randn(batch, model.frontend.output_channels, frames)
        return {
            "frontend": (tokens, lengths, speaker, style, torch.arange(batch) % 2 == 0),
            "velocity": (
                torch.randn(batch, model.n_feats, frames),
                mask,
                torch.rand(batch, frames),
                condition,
                speaker,
                style,
            ),
            "vocoder": (torch.randn(batch, model.n_feats, frames),),
        }

    networks = {
        "frontend": Frontend().eval(),
        "velocity": build_velocity_model(model).eval(),
        "vocoder": Vocoder().eval(),
    }
    inputs = {
        "frontend": ["tokens", "lengths", "speaker", "style", "drop"],
        "velocity": ["x", "mask", "times", "condition", "speaker", "style"],
        "vocoder": ["mel"],
    }
    outputs = {
        "frontend": ["features", "logw", "mask", "branch_speaker", "branch_style"],
        "velocity": ["velocity"],
        "vocoder": ["real", "imag"],
    }
    axes = {
        "frontend": {
            "tokens": {1: "phonemes"},
            "features": {2: "phonemes"},
            "logw": {2: "phonemes"},
            "mask": {2: "phonemes"},
        },
        "velocity": {
            "x": {2: "frames"},
            "mask": {2: "frames"},
            "times": {1: "frames"},
            "condition": {2: "frames"},
            "velocity": {2: "frames"},
        },
        "vocoder": {"mel": {2: "frames"}, "real": {2: "frames"}, "imag": {2: "frames"}},
    }
    root = Path(tempfile.mkdtemp(prefix=".onnx-export-", dir=output.parent))
    fastpath = torch.backends.mha.get_fastpath_enabled()
    torch.backends.mha.set_fastpath_enabled(False)
    try:
        torch.manual_seed(42)
        with torch.no_grad():
            samples = examples(2, 13, 19)
            for name, network in networks.items():
                dynamic = {key: {0: "batch", **axes[name].get(key, {})} for key in inputs[name] + outputs[name]}
                torch.onnx.export(
                    network,
                    samples[name],
                    str(root / f"{name}.onnx"),
                    input_names=inputs[name],
                    output_names=outputs[name],
                    dynamic_axes=dynamic,
                    opset_version=17,
                    dynamo=False,
                )
                onnx.checker.check_model(str(root / f"{name}.onnx"))
            report = []
            for batch, text_length, frames in ((1, 23, 31), (3, 29, 37)):
                sample = examples(batch, text_length, frames)
                for name, network in networks.items():
                    expected = network(*sample[name])
                    expected = expected if isinstance(expected, tuple) else (expected,)
                    session = ort.InferenceSession(str(root / f"{name}.onnx"), providers=["CPUExecutionProvider"])
                    names = {value.name for value in session.get_inputs()}
                    feed = {key: value.numpy() for key, value in zip(inputs[name], sample[name]) if key in names}
                    actual = session.run(None, feed)
                    for wanted, got in zip(expected, actual):
                        np.testing.assert_allclose(got, wanted.numpy(), rtol=1e-3, atol=1e-4)
                    report.append(
                        {
                            "graph": name,
                            "batch": batch,
                            "phonemes": text_length,
                            "frames": frames,
                            "passed": True,
                        }
                    )
        checkpoint = Path(checkpoint)
        step = re.search(r"step[_=-]?(\d+)", checkpoint.stem)
        manifest = {
            "format_version": 1,
            "checkpoint": checkpoint.name,
            "step": int(step.group(1)) if step else None,
            "sample_rate": SAMPLE_RATE,
            "hop_length": model.hop_length,
            "n_feats": model.n_feats,
            "speaker_dim": model.spk_emb_dim,
            "style_dim": model.style_emb_dim,
            "n_fft": vocoder.head.istft.n_fft,
            "vocoder_padding": padding,
            "sampling_scheduler": generator.sampling_scheduler,
            "sampling_power": generator.sampling_power,
            "guidance_supported": guidance_supported,
            "defaults": {
                "steps": 16,
                "chunk": generator.streaming_chunk_duration,
                "context": generator.streaming_context_duration,
                "lookahead": generator.streaming_lookahead_duration,
                "guidance": 2.0 if guidance_supported else 1.0,
                "speed": 1.0,
                "temperature": 1.0,
            },
        }
        if getattr(model, "reward_conditioning", None) is not None:
            manifest["reward_conditioning"] = {
                "method": "miro",
                "num_bins": model.reward_conditioning.num_bins,
                "positive_bins": model.reward_positive_bins,
                "negative_bins": model.reward_negative_bins,
                "guidance_scale": model.reward_guidance_scale,
                "targets_baked_into_velocity": True,
            }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (root / "verification.json").write_text(json.dumps(report, indent=2) + "\n")
        # The Llama config supplies scheduler geometry only; it does not select
        # Llama inference or replace the custom ONNX model architecture.
        scheduler_config = {
            "model_type": "llama",
            "architectures": ["MoMoVoiceOnnxForCausalLM"],
            "hidden_size": 64,
            "intermediate_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "vocab_size": 258,
            "max_position_embeddings": 131072,
            "bos_token_id": 0,
            "eos_token_id": 1,
            "pad_token_id": 0,
            "torch_dtype": "float32",
            "tie_word_embeddings": False,
        }
        (root / "config.json").write_text(json.dumps(scheduler_config, indent=2) + "\n")
        (root / "generation_config.json").write_text(json.dumps({"eos_token_id": 1, "pad_token_id": 0}) + "\n")
        root.rename(output)
    except BaseException:
        shutil.rmtree(root, ignore_errors=True)
        raise
    finally:
        torch.backends.mha.set_fastpath_enabled(fastpath)
    print(f"Verified ONNX bundle written to {output}")


def main():
    from momovoice.vocos import DEFAULT_VOCOS_CONFIG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--vocos-checkpoint", type=Path, required=True)
    parser.add_argument("--vocos-config", type=Path, default=DEFAULT_VOCOS_CONFIG)
    parser.add_argument("--output", type=Path, default=Path("streaming_app/onnx"))
    args = parser.parse_args()
    export_bundle(args.checkpoint, args.vocos_checkpoint, args.vocos_config, args.output)


if __name__ == "__main__":
    main()
