"""Capture streaming mels and Vocos audio in an isolated, seeded inference run."""

import argparse
import json
from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path

import numpy as np

from streaming_app.service.config import Config, validate_request
from streaming_app.service.onnx_runtime import OnnxRuntime, istft
from streaming_app.service.store import JobStore


def host(value):
    if hasattr(value, "detach"):
        value = value.detach().float().cpu().numpy()
    return np.array(value, dtype=np.float32, copy=True)


class CaptureRuntime(OnnxRuntime):
    """Observe the existing decoder without changing its mels or emitted audio."""

    def __init__(self, *args, **kwargs):
        self.windows = []
        self.capturing = None
        super().__init__(*args, **kwargs)

    def run(self, name, feed):
        result = super().run(name, feed)
        if name == "vocoder" and self.capturing is not None:
            # Include a replicated boundary frame if the decoder added one.
            self.capturing["vocos_input"] = host(feed["mel"])[0]
            self.capturing["spectra"] = [host(value)[0] for value in result]
            self.capturing["vocoder_called"] = True
        return result

    def complete_window(self, state):
        record = {
            "index": state.index,
            "start_frame": state.start,
            "prefix_frames": state.prefix.shape[-1],
            "output_frames": min(self.frame_count(state, "chunk"), state.frames - state.start),
            "frozen_frames": state.frozen_frames,
            "generated_window": host(state.x),
            "vocoder_start_frame": state.audio_buffer.mel_start,
            "vocoder_called": False,
        }
        self.capturing = record
        try:
            finished = super().complete_window(state)
        finally:
            self.capturing = None
        committed = self.store.read_chunks(state.job_id, record["index"])
        if not committed or committed[0][0]["index"] != record["index"]:
            raise RuntimeError("Diagnostic window was not committed")
        record["header"], raw = committed[0]
        record["pcm"] = np.frombuffer(raw, dtype="<f4").copy()
        self.windows.append(record)
        return finished


def audio_mel(audio, manifest):
    """Use Vocos's log-magnitude mel convention, once on the joined PCM."""
    import torch
    import torchaudio

    if not len(audio):
        return np.empty((manifest["n_feats"], 0), np.float32)
    padding = manifest["vocoder_padding"]
    n_fft, hop = manifest["n_fft"], manifest["hop_length"]
    pad = n_fft // 2 if padding == "center" else (n_fft - hop) // 2
    # Reflect padding is undefined for very short final windows. Whole-utterance
    # captures use reflect; only such short windows use constant padding.
    pad_mode = "reflect" if len(audio) > pad else "constant"
    transform = torchaudio.transforms.MelSpectrogram(
        sample_rate=manifest["sample_rate"],
        n_fft=n_fft,
        hop_length=hop,
        n_mels=manifest["n_feats"],
        center=padding == "center",
        power=1,
        pad_mode=pad_mode,
    )
    waveform = torch.from_numpy(np.asarray(audio, dtype=np.float32))[None]
    if padding == "same":
        waveform = torch.nn.functional.pad(waveform, (pad, pad), mode=pad_mode)
    return transform(waveform).clamp_min(1e-7).log()[0].numpy()


def decode_audio(runtime, mel):
    with runtime.cuda.context() if runtime.cuda else nullcontext():
        real, imag = runtime.run("vocoder", {"mel": mel[None]})
        if runtime.cuda:
            audio = runtime.cuda.istft(real[0], imag[0], runtime.manifest["vocoder_padding"])
        else:
            audio = istft(
                real[0],
                imag[0],
                runtime.manifest["n_fft"],
                runtime.manifest["hop_length"],
                runtime.manifest["vocoder_padding"],
            )
        return host(audio)


def rms(value):
    return float(np.sqrt(np.mean(np.square(value, dtype=np.float64)))) if value.size else 0.0


def boundary_metrics(before, streamed, full, windows, hop):
    rows = []
    for previous, current in zip(windows, windows[1:]):
        acoustic_frame = current["start_frame"]
        sample = current["header"]["start"]
        if not current["pcm"].size or sample == 0 or sample >= len(streamed):
            continue
        frame = sample // hop
        previous_end = previous["prefix_frames"] + previous["output_frames"]
        lookahead = previous["generated_window"][:, previous_end:]
        overlap = min(lookahead.shape[-1], before.shape[-1] - acoustic_frame)
        left, right = max(0, sample - 2 * hop), min(len(streamed), sample + 2 * hop)
        rows.append(
            {
                "chunk": current["index"],
                "frame": frame,
                "acoustic_frame": acoustic_frame,
                "sample": sample,
                "mel_step_rms_log": rms(before[:, frame] - before[:, frame - 1]),
                "lookahead_overlap_frames": overlap,
                "regenerated_lookahead_rms_log": (
                    rms(lookahead[:, :overlap] - before[:, acoustic_frame : acoustic_frame + overlap])
                    if overlap
                    else None
                ),
                "streamed_pcm_jump": (
                    float(abs(streamed[sample] - streamed[sample - 1])) if sample < len(streamed) else None
                ),
                "full_pcm_jump": float(abs(full[sample] - full[sample - 1])) if sample < len(full) else None,
                "local_stream_vs_full_rms": rms(streamed[left:right] - full[left:right]),
            }
        )
    return rows


def save_plots(folder, mels, boundaries, manifest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scale = manifest["hop_length"] / manifest["sample_rate"]
    titles = ["Generated mel before Vocos", "Mel from streamed Vocos audio", "Mel from continuous Vocos audio"]
    vmin = min(float(np.quantile(mel, 0.01)) for mel in mels if mel.size)
    vmax = max(float(np.quantile(mel, 0.99)) for mel in mels if mel.size)

    def draw(axis, mel, title):
        if not mel.size:
            axis.set_title(title + " (empty audio)")
            return
        image = axis.imshow(
            mel,
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
            extent=(-scale / 2, (mel.shape[-1] - 0.5) * scale, 0, mel.shape[0]),
        )
        for boundary in boundaries:
            axis.axvline(boundary["frame"] * scale, color="cyan", linewidth=0.7, alpha=0.8)
        axis.set(title=title, xlabel="Time (s); cyan lines mark chunk joins", ylabel="Mel bin")
        return image

    names = ["before_vocos", "after_vocos", "after_vocos_full"]
    for name, mel, title in zip(names, mels, titles):
        fig, axis = plt.subplots(figsize=(14, 4), constrained_layout=True)
        plot = draw(axis, mel, title)
        if plot is not None:
            fig.colorbar(plot, ax=axis, label="Log magnitude")
        fig.savefig(folder / f"{name}.png", dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, constrained_layout=True)
    for axis, mel, title in zip(axes, mels, titles):
        plot = draw(axis, mel, title)
    if plot is not None:
        fig.colorbar(plot, ax=list(axes), label="Log magnitude")
    fig.savefig(folder / "comparison.png", dpi=160)
    plt.close(fig)


def save_artifacts(runtime, folder, request, seed):
    import soundfile as sf

    manifest, windows = runtime.manifest, runtime.windows
    hop, rate = manifest["hop_length"], manifest["sample_rate"]
    before = np.concatenate(
        [w["generated_window"][:, w["prefix_frames"] : w["prefix_frames"] + w["output_frames"]] for w in windows],
        axis=-1,
    )
    streamed = np.concatenate([w["pcm"] for w in windows])
    full = decode_audio(runtime, before) if len(streamed) else streamed.copy()
    if full.shape != streamed.shape:
        raise RuntimeError(f"Continuous and streamed sample counts disagree: {full.shape} / {streamed.shape}")

    # Control: the same assembled mel, decoded with the exact captured window
    # widths. This separates insufficient vocoder context from regenerated mels.
    control = []
    chunks_dir = folder / "chunks"
    chunks_dir.mkdir()
    for w in windows:
        chunk_folder = chunks_dir / f"{w['index']:03d}"
        chunk_folder.mkdir()
        np.save(chunk_folder / "before_vocos.npy", w.get("vocos_input", w["generated_window"]))
        np.save(chunk_folder / "emitted_mel.npy", before[:, w["start_frame"] : w["start_frame"] + w["output_frames"]])
        if "spectra" in w:
            window_audio = istft(*w["spectra"], manifest["n_fft"], hop, manifest["vocoder_padding"])
            np.save(chunk_folder / "after_vocos.npy", audio_mel(window_audio, manifest))
        else:
            np.save(chunk_folder / "after_vocos.npy", np.empty((manifest["n_feats"], 0), np.float32))
        sf.write(chunk_folder / "emitted.wav", w["pcm"], rate, subtype="FLOAT")
        if not len(w["pcm"]):
            control.append(w["pcm"])
            continue
        left = w["vocoder_start_frame"]
        width = w["vocos_input"].shape[-1]
        mel = before[:, left : min(left + width, before.shape[-1])]
        if mel.shape[-1] < width:
            mel = np.pad(mel, ((0, 0), (0, width - mel.shape[-1])), mode="edge")
        audio = decode_audio(runtime, mel)
        start = w["header"]["start"] - left * hop
        control.append(audio[start : start + len(w["pcm"])])
    control = np.concatenate(control)
    if control.shape != full.shape:
        raise RuntimeError("Fixed-mel control does not cover the utterance")

    after, after_full = audio_mel(streamed, manifest), audio_mel(full, manifest)
    for name, value in (("before_vocos", before), ("after_vocos", after), ("after_vocos_full", after_full)):
        np.save(folder / f"{name}.npy", value)
    for name, audio in (("streamed", streamed), ("full_vocos", full), ("fixed_mel_windows", control)):
        sf.write(folder / f"{name}.wav", audio, rate, subtype="FLOAT")
    boundaries = boundary_metrics(before, streamed, full, windows, hop)
    denominator = max(rms(full), 1e-12)
    report = {
        "request": request,
        "seed": seed,
        "streaming_lookahead_policy": "regenerate",
        "vocoder_context_frames": runtime.vocoder_context_frames,
        "manifest": manifest,
        "frames": before.shape[-1],
        "samples": len(streamed),
        "chunks": len(windows),
        "mel_shapes": {
            "before": list(before.shape),
            "after_stream": list(after.shape),
            "after_full": list(after_full.shape),
        },
        "mel_frame_step_rms_log": rms(np.diff(before, axis=-1)),
        "stream_vs_full_relative_rms_percent": 100 * rms(streamed - full) / denominator,
        "fixed_mel_windows_vs_full_relative_rms_percent": 100 * rms(control - full) / denominator,
        "boundaries": boundaries,
        "windows": [
            {
                k: w[k]
                for k in (
                    "index",
                    "start_frame",
                    "prefix_frames",
                    "output_frames",
                    "frozen_frames",
                    "vocoder_start_frame",
                    "vocoder_called",
                    "header",
                )
            }
            for w in windows
        ],
        "notes": [
            "After Vocos means a mel spectrogram re-extracted from waveform audio.",
            "Whole-utterance after mels are extracted from joined float PCM, without clipping or per-chunk STFT padding.",
            "Vocos receives only finalized emitted mels, with bounded past/future buffering separate from model lookahead.",
            "Chunk after mels describe the full vocoded window; emitted.wav is its cropped output interval.",
            "While awaiting enough finalized future mel, a chunk can have empty PCM and vocoder_called=false.",
            "Very short window audio uses constant STFT padding when reflection is undefined.",
            "Continuous and fixed-mel controls reuse the generated mel, rather than generating new speech.",
            "Capture and control overhead makes this a quality diagnostic, not a latency benchmark.",
        ],
    }
    (folder / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    save_plots(folder, [before, after, after_full], boundaries, manifest)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, required=True, help="New directory for captures; never overwrites an existing run."
    )
    parser.add_argument("--text", default="Xin chào, đây là thử nghiệm tốc độ tạo giọng nói trực tuyến.")
    parser.add_argument("--voice", default="narrator")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--cpu", action="store_true")
    for name in ("steps", "chunk", "context", "lookahead", "guidance", "speed", "temperature"):
        parser.add_argument(f"--{name}", type=int if name == "steps" else float)
    args = parser.parse_args()
    config = replace(Config.from_env(), data_dir=args.output / ".jobs", cuda_graphs=False)
    payload = {"text": args.text, "voice": args.voice}
    payload.update(
        {name: getattr(args, name) for name in config.manifest()["defaults"] if getattr(args, name, None) is not None}
    )
    request = validate_request(payload, config, config.manifest(), config.voices())
    args.output.mkdir(parents=True, exist_ok=False)
    store = JobStore(config)
    runtime = CaptureRuntime(config, store, provider="CPUExecutionProvider" if args.cpu else "CUDAExecutionProvider")
    job = store.submit(request)
    state = runtime.prepare(job["id"], job["attempt"])
    state.rng = np.random.default_rng(args.seed)
    runtime.new_window(state)
    for _ in range(request["steps"] * (state.frames // runtime.frame_count(state, "chunk") + 1)):
        if not store.heartbeat(job["id"], job["attempt"]):
            raise RuntimeError("Diagnostic job lost its lease")
        if runtime.step([state]):
            break
    job = store.get(job["id"])
    if job["state"] != "succeeded":
        raise RuntimeError(f"Diagnostic inference failed: {job['state']}: {job['error']}")
    report = save_artifacts(runtime, args.output, request, args.seed)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                **{
                    key: report[key]
                    for key in (
                        "frames",
                        "samples",
                        "chunks",
                        "stream_vs_full_relative_rms_percent",
                        "fixed_mel_windows_vs_full_relative_rms_percent",
                    )
                },
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
