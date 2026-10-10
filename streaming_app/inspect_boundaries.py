"""Replay saved Vocos windows and isolate the cause of streaming join artifacts."""

import argparse
import json
from pathlib import Path

import numpy as np

from streaming_app.diagnose import audio_mel, rms
from streaming_app.service.onnx_runtime import istft


def complex_with_phase(magnitude, phase_source):
    return magnitude * np.exp(1j * np.angle(phase_source))


def seam_rows(audio, reference, windows, manifest):
    rows = []
    mel, reference_mel = audio_mel(audio, manifest), audio_mel(reference, manifest)
    for window in windows[1:]:
        sample, frame = window["header"]["start"], window["start_frame"]
        if sample >= len(audio):
            continue
        columns = slice(max(0, frame - 1), min(mel.shape[-1], frame + 2))
        bands = slice(int(manifest["n_feats"] * 0.8), None)
        energy = np.exp(2 * mel[bands, columns].astype(np.float64)).sum()
        reference_energy = np.exp(2 * reference_mel[bands, columns].astype(np.float64)).sum()
        rows.append(
            {
                "time_seconds": sample / manifest["sample_rate"],
                "pcm_jump": float(abs(audio[sample] - audio[sample - 1])),
                "high_mel_band_excess_db": float(10 * np.log10(max(energy, 1e-20) / max(reference_energy, 1e-20))),
            }
        )
    return rows


def phase_disagreement(first, second):
    weight = np.abs(first).astype(np.float64) * np.abs(second).astype(np.float64)
    delta = np.angle(first * second.conj())
    return float(np.sqrt(np.sum(weight * delta**2) / max(weight.sum(), 1e-20)) * 180 / np.pi)


def inspect(capture, output, model_dir, cpu=False):
    import onnxruntime as ort
    import soundfile as sf

    report = json.loads((capture / "report.json").read_text(encoding="utf-8"))
    manifest, windows = report["manifest"], report["windows"]
    hop, rate, n_fft = manifest["hop_length"], manifest["sample_rate"], manifest["n_fft"]
    before = np.load(capture / "before_vocos.npy", allow_pickle=False)
    stored, stored_rate = sf.read(capture / "streamed.wav", dtype="float32")
    if stored_rate != rate:
        raise ValueError("Capture sample rate differs from its manifest")
    if not any(0 < window["header"]["start"] < len(stored) for window in windows[1:]):
        raise ValueError("Boundary inspection requires at least two nonempty output chunks")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    provider = "CPUExecutionProvider" if cpu else "CUDAExecutionProvider"
    if not cpu:
        ort.preload_dlls()
    if provider not in ort.get_available_providers():
        raise RuntimeError(f"Required provider {provider} is unavailable")
    providers = [provider] if cpu else [(provider, {"device_id": 0, "cudnn_conv_algo_search": "HEURISTIC"})]
    session = ort.InferenceSession(str(model_dir / "vocoder.onnx"), options, providers=providers)
    if provider not in session.get_providers():
        raise RuntimeError("Vocoder could not initialize the requested provider")
    session.disable_fallback()

    def predict(mel):
        real, imag = session.run(None, {"mel": np.ascontiguousarray(mel[None], dtype=np.float32)})
        return real[0] + 1j * imag[0]

    def reconstruct(spectrum):
        return istft(spectrum.real, spectrum.imag, n_fft, hop, manifest["vocoder_padding"])

    output.mkdir(parents=True, exist_ok=False)
    full_spectrum = predict(before)
    full = reconstruct(full_spectrum)
    if len(full) != len(stored):
        raise ValueError("Reference and capture have different sample counts")
    versions = {
        name: []
        for name in (
            "replayed",
            "replace_lookahead_only",
            "continuous_phase",
            "continuous_magnitude",
            "shared_spectra",
        )
    }
    decoded, spectra, mel_checks = [], [], []
    for window in windows:
        chunk = capture / "chunks" / f"{window['index']:03d}"
        mel = np.load(chunk / "before_vocos.npy", allow_pickle=False)
        prefix, count = window["prefix_frames"], window["output_frames"]
        frame, samples = window["start_frame"], window["header"]["samples"]
        if not samples:
            for parts in versions.values():
                parts.append(np.empty(0, np.float32))
            spectra.append(None)
            decoded.append(None)
            continue
        left = window.get("vocoder_start_frame", frame - prefix)
        right = left + mel.shape[-1]
        prefix = frame - left
        audio_start = window["header"]["start"] - left * hop
        if right > before.shape[-1]:
            raise ValueError("This analysis requires captured windows without replicated edge frames")
        same_mel = before[:, left:right]
        mel_checks.append(
            {
                "chunk": window["index"],
                "prefix_max_abs_difference": (
                    float(np.max(np.abs(mel[:, :prefix] - same_mel[:, :prefix]))) if prefix else 0.0
                ),
                "output_max_abs_difference": float(
                    np.max(np.abs(mel[:, prefix : prefix + count] - same_mel[:, prefix : prefix + count]))
                ),
                "lookahead_rms_log": rms(mel[:, prefix + count :] - same_mel[:, prefix + count :]),
            }
        )
        spectrum = predict(mel)
        spectra.append(spectrum)
        decoded.append(reconstruct(spectrum))
        reference_spectrum = full_spectrum[:, left:right]
        corrected_mel = mel.copy()
        corrected_mel[:, prefix + count :] = same_mel[:, prefix + count :]
        candidates = {
            "replayed": spectrum,
            "replace_lookahead_only": predict(corrected_mel),
            "continuous_phase": complex_with_phase(np.abs(spectrum), reference_spectrum),
            "continuous_magnitude": complex_with_phase(np.abs(reference_spectrum), spectrum),
            "shared_spectra": reference_spectrum,
        }
        for name, candidate in candidates.items():
            audio = reconstruct(candidate)
            versions[name].append(audio[audio_start : audio_start + samples])
        np.savez(output / f"spectra_{window['index']:03d}.npz", real=spectrum.real, imag=spectrum.imag)

    versions = {name: np.concatenate(parts) for name, parts in versions.items()}
    replay = versions["replayed"]
    replay_error = float(np.max(np.abs(replay - stored)))
    if replay_error > 1e-4:
        raise RuntimeError(f"Replay differs from saved audio by {replay_error}; check the model bundle")
    overlaps = []
    for i, current in enumerate(windows[1:], start=1):
        if not current["header"]["samples"] or not 0 < current["header"]["start"] < len(replay):
            continue
        previous_index = max(j for j in range(i) if spectra[j] is not None)
        previous = windows[previous_index]
        boundary = current["header"]["start"] // hop
        previous_left = previous.get("vocoder_start_frame", previous["start_frame"] - previous["prefix_frames"])
        current_left = current.get("vocoder_start_frame", current["start_frame"] - current["prefix_frames"])
        low, high = boundary - 1, boundary + 2
        previous_spec = spectra[previous_index][:, low - previous_left : high - previous_left]
        current_spec = spectra[i][:, low - current_left : high - current_left]
        mag_first, mag_second = np.abs(previous_spec), np.abs(current_spec)
        overlaps.append(
            {
                "time_seconds": boundary * hop / rate,
                "phase_disagreement_degrees_weighted_rms": phase_disagreement(previous_spec, current_spec),
                "magnitude_relative_rms_percent": 100 * rms(mag_first - mag_second) / max(rms(mag_second), 1e-12),
            }
        )

    # Local intervention: smooth just 2 ms around each cut. This is an offline
    # probe for the source of the broadband stripe, not a production fix.
    bridge = replay.copy()
    for window in windows[1:]:
        sample = window["header"]["start"]
        radius = max(1, round(rate * 0.001))
        left, right = max(0, sample - radius), min(len(bridge) - 1, sample + radius)
        bridge[left : right + 1] = np.linspace(bridge[left], bridge[right], right - left + 1)
    versions["two_ms_bridge_probe"] = bridge
    result = {
        "capture": str(capture.resolve()),
        "request": report["request"],
        "replay_max_abs_pcm_error": replay_error,
        "mel_window_checks": mel_checks,
        "spectral_overlap_checks": overlaps,
        "experiments": {},
        "notes": [
            "All experiments reuse saved generated mels; no new acoustic generation is performed.",
            "continuous_phase keeps each window's predicted magnitude and substitutes the continuous prediction's phase.",
            "continuous_magnitude keeps each window's predicted phase and substitutes the continuous prediction's magnitude.",
            "replace_lookahead_only changes only discarded future mels, preserving all emitted and prefix mel frames.",
            "shared_spectra reuses a single set of continuous complex spectra to isolate iSTFT cropping and concatenation.",
            "Phase/magnitude substitutions and the 2 ms bridge are diagnostic interventions, not proposed streaming implementations.",
            "High-band excess compares squared mel magnitude in the highest 20% of mel bins, within one frame of each join.",
        ],
    }
    for name, audio in {"continuous": full, **versions}.items():
        if audio.shape != full.shape or not np.isfinite(audio).all():
            raise RuntimeError(f"Invalid reconstruction in {name}")
        sf.write(output / f"{name}.wav", audio, rate, subtype="FLOAT")
        result["experiments"][name] = {
            "relative_rms_percent": 100 * rms(audio - full) / max(rms(full), 1e-12),
            "boundaries": seam_rows(audio, full, windows, manifest),
        }
    (output / "analysis.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    save_figures(output, versions, full, decoded, windows, manifest)
    return result


def save_figures(output, versions, full, decoded, windows, manifest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rate, hop = manifest["sample_rate"], manifest["hop_length"]
    replay = versions["replayed"]
    # Pick the largest recorded discontinuity to inspect its actual samples.
    chosen_index = max(
        (
            i
            for i in range(1, len(windows))
            if windows[i]["header"]["samples"] and 0 < windows[i]["header"]["start"] < len(replay)
        ),
        key=lambda i: abs(replay[windows[i]["header"]["start"]] - replay[windows[i]["header"]["start"] - 1]),
    )
    previous_index = max(i for i in range(chosen_index) if decoded[i] is not None)
    chosen, previous = windows[chosen_index], windows[previous_index]
    sample = chosen["header"]["start"]
    frame = sample // hop
    radius = round(0.008 * rate)
    index = np.arange(sample - radius, sample + radius)
    time = (index - sample) / rate * 1000
    fig, axes = plt.subplots(3, 1, figsize=(13, 10), constrained_layout=True)
    previous_start = previous.get("vocoder_start_frame", previous["start_frame"] - previous["prefix_frames"]) * hop
    current_start = chosen.get("vocoder_start_frame", chosen["start_frame"] - chosen["prefix_frames"]) * hop
    axes[0].plot(
        time,
        decoded[previous_index][index - previous_start],
        label="Previous window reconstruction",
        color="tab:blue",
    )
    axes[0].plot(
        time, decoded[chosen_index][index - current_start], label="Next window reconstruction", color="tab:orange"
    )
    axes[0].plot(time, replay[index], label="Hard-concatenated stream", color="black", linewidth=1.1, alpha=0.8)
    axes[0].set(
        title=f"Two Vocos predictions around the {sample / rate:.2f} s join",
        xlabel="Time from join (ms)",
        ylabel="PCM amplitude",
    )
    axes[0].axvline(0, color="grey", linestyle="--", linewidth=0.8)
    axes[0].legend(loc="upper right")
    for name, label in (
        ("replayed", "Original stream"),
        ("continuous_phase", "Continuous phase + original magnitude"),
        ("continuous_magnitude", "Original phase + continuous magnitude"),
        ("replace_lookahead_only", "Replace only discarded lookahead"),
    ):
        axes[1].plot(time, versions[name][index], label=label, linewidth=1)
    axes[1].set(title="Controlled substitutions", xlabel="Time from join (ms)", ylabel="PCM amplitude", xlim=(-2, 2))
    axes[1].axvline(0, color="grey", linestyle="--", linewidth=0.8)
    axes[1].legend(loc="upper right")
    mel = audio_mel(replay, manifest)
    left_frame, right_frame = max(0, frame - 4), min(mel.shape[-1], frame + 5)
    zoom = mel[:, left_frame:right_frame]
    axes[2].imshow(
        zoom,
        origin="lower",
        aspect="auto",
        cmap="magma",
        extent=(
            (left_frame - frame - 0.5) * hop / rate * 1000,
            (right_frame - frame - 0.5) * hop / rate * 1000,
            0,
            mel.shape[0],
        ),
    )
    axes[2].set(
        title="Actual streamed mel around the join — no boundary annotation",
        xlabel="Time from join (ms)",
        ylabel="Mel bin",
    )
    fig.savefig(output / "waveform_join.png", dpi=170)
    plt.close(fig)

    names = ["replayed", "continuous_phase", "continuous_magnitude", "replace_lookahead_only", "two_ms_bridge_probe"]
    mels = [audio_mel(versions[name], manifest) for name in names] + [audio_mel(full, manifest)]
    fig, axes = plt.subplots(len(mels), 1, figsize=(14, 16), sharex=True, constrained_layout=True)
    for axis, mel, name in zip(axes, mels, names + ["continuous"]):
        axis.imshow(
            mel,
            origin="lower",
            aspect="auto",
            cmap="magma",
            vmin=-9,
            vmax=3,
            extent=(-hop / rate / 2, (mel.shape[-1] - 0.5) * hop / rate, 0, mel.shape[0]),
        )
        axis.set(title=name.replace("_", " "), ylabel="Mel bin")
    axes[-1].set_xlabel("Time (s); no boundary annotation lines")
    fig.savefig(output / "mel_ablation.png", dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--capture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("streaming_app/onnx"))
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    result = inspect(args.capture, args.output, args.model_dir, args.cpu)
    print(
        json.dumps(
            {
                "replay_max_abs_pcm_error": result["replay_max_abs_pcm_error"],
                "experiments": {name: details for name, details in result["experiments"].items()},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
