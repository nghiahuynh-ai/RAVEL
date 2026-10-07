"""ONNX-only learned inference. NumPy handles duration expansion and Euler updates.

Each call to ``step`` advances every active request once, batching compatible
windows even when their sampling steps differ. Vocos is decoded per unpadded
window because its convolutions have no padding mask.
"""

import math
import os
import time
import wave
from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np


def phonemize(text):
    from momovoice.text import text_to_sequence

    sequence, _ = text_to_sequence(text, lang="vi", cleaner_names=["vietnamese_cleaners"])
    if not sequence:
        raise ValueError("Text contains no supported phonemes")
    tokens = np.zeros(2 * len(sequence) + 1, dtype=np.int64)
    tokens[1::2] = sequence
    return tokens


def istft(real, imag, n_fft, hop, padding):
    """Periodic Hann overlap-add, matching the repository's Vocos ISTFT."""
    spectra = real + 1j * imag
    frames = np.fft.irfft(spectra, n=n_fft, axis=0).astype(np.float32)
    window = (0.5 - 0.5 * np.cos(2 * np.pi * np.arange(n_fft) / n_fft)).astype(np.float32)
    frames *= window[:, None]
    size = (frames.shape[1] - 1) * hop + n_fft
    audio = np.zeros(size, np.float32)
    envelope = np.zeros(size, np.float32)
    for index in range(frames.shape[1]):
        offset = index * hop
        audio[offset : offset + n_fft] += frames[:, index]
        envelope[offset : offset + n_fft] += window * window
    pad = n_fft // 2 if padding == "center" else (n_fft - hop) // 2
    stop = size - pad if pad else size
    if np.any(envelope[pad:stop] <= 1e-11):
        raise ValueError("Invalid Vocos overlap-add envelope")
    return audio[pad:stop] / envelope[pad:stop]


@dataclass
class State:
    job_id: str
    attempt: str
    request: dict
    branches: list
    frames: int
    rng: object
    started: float = field(default_factory=time.perf_counter)
    start: int = 0
    step_index: int = 0
    emitted: int = 0
    index: int = 0
    prefix: object = None
    x: object = None
    window_started: float = 0


class OnnxRuntime:
    def __init__(
        self,
        config,
        store,
        *,
        provider="CUDAExecutionProvider",
        device_id=0,
        tokenizer=phonemize,
    ):
        import onnxruntime as ort

        self.config, self.store = config, store
        self.manifest = config.manifest()
        self.tokenizer = tokenizer
        if provider not in ort.get_available_providers():
            raise RuntimeError(
                f"Required ONNX provider {provider} is unavailable; installed: {ort.get_available_providers()}"
            )
        providers = [(provider, {"device_id": device_id})] if provider == "CUDAExecutionProvider" else [provider]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.sessions = {
            name: ort.InferenceSession(
                str(config.model_dir / f"{name}.onnx"),
                sess_options=options,
                providers=providers,
            )
            for name in ("frontend", "velocity", "vocoder")
        }
        for name, session in self.sessions.items():
            if provider not in session.get_providers():
                raise RuntimeError(f"{name} failed to initialize required provider {provider}")
            session.disable_fallback()
        self.voices = {}
        for voice in config.voices():
            vectors = []
            for kind, dimension in (
                ("spks", self.manifest["speaker_dim"]),
                ("styles", self.manifest["style_dim"]),
            ):
                vector = np.load(config.voices_dir / f"{voice['id']}.{kind}.npy", allow_pickle=False)
                vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
                if vector.shape[1] != dimension or not np.isfinite(vector).all():
                    raise ValueError(f"Invalid {kind} vector for {voice['id']}")
                vectors.append(vector)
            self.voices[voice["id"]] = vectors
        (store.root / "results").mkdir(exist_ok=True)

    def run(self, name, feed):
        session = self.sessions[name]
        needed = {x.name for x in session.get_inputs()}
        return session.run(None, {k: np.ascontiguousarray(v) for k, v in feed.items() if k in needed})

    def prepare(self, job_id, attempt):
        job = self.store.get(job_id)
        if not self.store.active(job_id, attempt):
            return None
        started = time.perf_counter()
        request = job["request"]
        tokens = self.tokenizer(request["text"])
        speaker, style = self.voices[request["voice"]]
        branches = []
        # Equal speaker/style scales eliminate the intermediate branch.
        scales = [(request["guidance"], False)]
        if request["guidance"] != 1:
            scales.append((1 - request["guidance"], True))
        counts = None
        frames = None
        for coefficient, dropped in scales:
            features, logw, mask, branch_speaker, branch_style = self.run(
                "frontend",
                {
                    "tokens": tokens[None],
                    "lengths": np.array([len(tokens)], np.int64),
                    "speaker": speaker,
                    "style": style,
                    "drop": np.array([dropped], dtype=bool),
                },
            )
            if counts is None:
                durations = np.ceil(np.exp(logw[0, 0])) * mask[0, 0] / request["speed"]
                total = float(durations.sum())
                maximum = int(
                    self.config.max_audio_seconds * self.manifest["sample_rate"] / self.manifest["hop_length"]
                )
                if not math.isfinite(total) or total > maximum:
                    raise ValueError("Predicted audio exceeds the configured duration limit")
                frames = max(1, int(total))
                counts = durations.astype(np.int64)
            condition = np.repeat(features[0], counts, axis=-1)[:, :frames]
            condition = np.pad(condition, ((0, 0), (0, frames - condition.shape[-1])))
            branches.append((coefficient, condition, branch_speaker[0], branch_style[0]))
        state = State(job_id, attempt, request, branches, frames, np.random.default_rng(), started=started)
        state.prefix = np.empty((self.manifest["n_feats"], 0), np.float32)
        self.new_window(state)
        return state

    def frame_count(self, state, setting):
        return max(
            int(state.request[setting] > 0),
            round(state.request[setting] * self.manifest["sample_rate"] / self.manifest["hop_length"]),
        )

    def new_window(self, state):
        width = min(
            state.frames - state.start,
            self.frame_count(state, "chunk") + self.frame_count(state, "lookahead"),
        )
        noise = state.rng.standard_normal((self.manifest["n_feats"], width), dtype=np.float32)
        state.x = np.concatenate((state.prefix, noise * state.request["temperature"]), axis=-1)
        state.step_index = 0
        state.window_started = time.perf_counter()

    def sampling_time(self, state):
        step, steps = state.step_index, state.request["steps"]
        if self.manifest["sampling_scheduler"] == "tapered":
            power = self.manifest["sampling_power"]
            remaining = np.float32(1 - step / steps) ** np.float32(power)
            next_remaining = np.float32(1 - (step + 1) / steps) ** np.float32(power)
            return np.float32(1 - remaining), np.float32(remaining - next_remaining)
        return np.float32(step / steps), np.float32(1 / steps)

    def step(self, states):
        groups = defaultdict(list)
        finished = set()
        for state in states:
            if self.store.active(state.job_id, state.attempt):
                groups[state.x.shape[-1]].append(state)
            else:
                finished.add(state.job_id)
        for width, group in groups.items():
            try:
                self.store.record_batch(len(group))
                xs, times, conds, speakers, styles, rows = [], [], [], [], [], []
                for state in group:
                    t, dt = self.sampling_time(state)
                    local_time = np.full(width, t, dtype=np.float32)
                    prefix = state.prefix.shape[-1]
                    local_time[:prefix] = 1
                    left = state.start - prefix
                    for coefficient, cond, speaker, style in state.branches:
                        xs.append(state.x)
                        times.append(local_time)
                        conds.append(cond[:, left : left + width])
                        speakers.append(speaker)
                        styles.append(style)
                        rows.append((state, coefficient, dt))
                velocities = self.run(
                    "velocity",
                    {
                        "x": np.stack(xs),
                        "mask": np.ones((len(xs), 1, width), np.float32),
                        "times": np.stack(times),
                        "condition": np.stack(conds),
                        "speaker": np.stack(speakers),
                        "style": np.stack(styles),
                    },
                )[0]
                # Sum before updating x: all CFG branches evaluate the same original state.
                summed = {state.job_id: np.zeros_like(state.x) for state in group}
                for velocity, (state, coefficient, dt) in zip(velocities, rows):
                    summed[state.job_id] += coefficient * velocity
                for state in group:
                    prefix = state.prefix.shape[-1]
                    state.x[:, prefix:] += self.sampling_time(state)[1] * summed[state.job_id][:, prefix:]
                    state.step_index += 1
                    if state.step_index == state.request["steps"] and self.complete_window(state):
                        finished.add(state.job_id)
            except Exception:
                # A session failure affects this compatible group, not unrelated windows.
                import logging

                logging.getLogger(__name__).exception("ONNX inference failed for batch of %d", len(group))
                for state in group:
                    self.store.finish(
                        state.job_id,
                        state.attempt,
                        error="ONNX inference failed; check worker logs",
                    )
                    finished.add(state.job_id)
        return finished

    def complete_window(self, state):
        generated_at = time.perf_counter()
        count = min(self.frame_count(state, "chunk"), state.frames - state.start)
        prefix = state.prefix.shape[-1]
        final = state.start + count == state.frames
        center = self.manifest["vocoder_padding"] == "center"
        samples = max(0, count - int(final and center)) * self.manifest["hop_length"]
        mel = state.x
        stop = prefix * self.manifest["hop_length"] + samples
        if stop > (mel.shape[-1] - int(center)) * self.manifest["hop_length"]:
            mel = np.pad(mel, ((0, 0), (0, 1)), mode="edge")
        if samples:
            real, imag = self.run("vocoder", {"mel": mel[None]})
            pcm = istft(
                real[0],
                imag[0],
                self.manifest["n_fft"],
                self.manifest["hop_length"],
                self.manifest["vocoder_padding"],
            )[prefix * self.manifest["hop_length"] : stop]
        else:
            pcm = np.empty(0, np.float32)
        if len(pcm) != samples or not np.isfinite(pcm).all() or not np.isfinite(state.x).all():
            raise ValueError("Invalid synthesized audio")
        pcm = np.asarray(pcm, dtype="<f4")
        now = time.perf_counter()
        header = {
            "type": "chunk",
            "index": state.index,
            "start": state.emitted,
            "samples": samples,
            "total": max(0, state.frames - int(center)) * self.manifest["hop_length"],
            "n_chunks": math.ceil(state.frames / self.frame_count(state, "chunk")),
            "sample_rate": self.manifest["sample_rate"],
            "gen_ms": round((generated_at - state.window_started) * 1000, 1),
            "step_ms": round((now - state.window_started) * 1000, 1),
            "elapsed_ms": round((now - state.started) * 1000, 1),
        }
        if not self.store.append_chunk(state.job_id, state.attempt, header, pcm.tobytes()):
            return True
        state.emitted += samples
        state.index += 1
        if final:
            elapsed = (now - state.started) * 1000
            relative = f"results/{state.job_id}-{state.attempt}.wav"
            target = self.store.root / relative
            temporary = target.with_suffix(".tmp")
            try:
                with wave.open(str(temporary), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(self.manifest["sample_rate"])
                    after = 0
                    while chunks := self.store.read_chunks(state.job_id, after):
                        for chunk_header, raw in chunks:
                            floats = np.frombuffer(raw, dtype="<f4")
                            handle.writeframes((np.clip(floats, -1, 1) * 32767).astype("<i2").tobytes())
                            after = chunk_header["index"] + 1
                with temporary.open("rb") as handle:
                    os.fsync(handle.fileno())
                os.replace(temporary, target)
                committed = self.store.finish(
                    state.job_id,
                    state.attempt,
                    result_path=relative,
                    elapsed_ms=elapsed,
                    rtf=elapsed / 1000 / (state.emitted / self.manifest["sample_rate"]) if state.emitted else 0,
                )
                if not committed:
                    target.unlink(missing_ok=True)
            finally:
                temporary.unlink(missing_ok=True)
            return True
        output = state.x[:, prefix : prefix + count]
        context = self.frame_count(state, "context")
        state.prefix = output[:, -context:].copy() if context else output[:, :0].copy()
        state.start += count
        self.new_window(state)
        return False
