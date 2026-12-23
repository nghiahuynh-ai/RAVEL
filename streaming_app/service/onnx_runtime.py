"""ONNX-only learned inference with GPU-resident flow state and audio reconstruction.

Each call to ``step`` advances every active request once, batching compatible
windows even when their sampling steps differ. Vocos is decoded per unpadded
window because its convolutions have no padding mask. CPU execution uses NumPy;
CUDA execution uses Torch storage and arithmetic around the ONNX networks.
"""

import math
import os
import time
import wave
from collections import defaultdict
from contextlib import nullcontext
from dataclasses import dataclass, field, replace
from functools import lru_cache

import numpy as np

from momovoice.streaming_audio import StreamingAudioBuffer, onnx_vocoder_context


@lru_cache(maxsize=128)
def phonemize(text):
    from momovoice.text import text_to_sequence

    sequence, _ = text_to_sequence(text, lang="vi", cleaner_names=["vietnamese_cleaners"])
    if not sequence:
        raise ValueError("Text contains no supported phonemes")
    tokens = np.zeros(2 * len(sequence) + 1, dtype=np.int64)
    tokens[1::2] = sequence
    tokens.flags.writeable = False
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
    audio_buffer: object = None
    frozen_frames: int = 0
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
        self.batch_stats = [0, 0, 0, 0]
        self.tokenizer = tokenizer
        if provider not in ort.get_available_providers():
            raise RuntimeError(
                f"Required ONNX provider {provider} is unavailable; installed: {ort.get_available_providers()}"
            )
        self.cuda = None
        if provider == "CUDAExecutionProvider":
            from streaming_app.service.cuda_runtime import CudaRuntime

            ort.preload_dlls()
            cuda_config = config
            optimized = config.model_dir / "cuda"
            if config.cuda_optimized and (optimized / "optimization.json").is_file():
                import hashlib
                import json

                cuda_config = replace(config, model_dir=optimized)
                optimized_manifest = cuda_config.manifest()
                base_manifest = {k: v for k, v in optimized_manifest.items() if k != "optimization"}
                with (config.model_dir / "velocity.onnx").open("rb") as handle:
                    digest = hashlib.file_digest(handle, "sha256").hexdigest()
                report = json.loads((optimized / "optimization.json").read_text())
                if base_manifest != self.manifest or report.get("source_velocity_sha256") != digest:
                    raise ValueError("Optimized CUDA bundle is stale; rebuild with streaming_app.optimize_onnx")
                self.manifest = optimized_manifest
            self.cuda = CudaRuntime(cuda_config, self.manifest, device_id)
        providers = self.cuda.providers if self.cuda else [provider]
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.sessions = {
            name: ort.InferenceSession(
                str(config.model_dir / f"{name}.onnx"),
                sess_options=options,
                providers=providers,
            )
            for name in (("frontend",) if self.cuda else ("frontend", "velocity", "vocoder"))
        }
        if self.cuda:
            self.sessions.update(self.cuda.sessions)
        self.vocoder_context_frames = onnx_vocoder_context(
            config.model_dir / "vocoder.onnx", self.manifest["n_fft"], self.manifest["hop_length"]
        )
        for name, session in self.sessions.items():
            if provider not in session.get_providers():
                raise RuntimeError(f"{name} failed to initialize required provider {provider}")
            session.disable_fallback()
        self.voices = {}
        for voice in config.voices():
            voice_id = voice["id"]
            self.voices[voice_id] = self.voice_vectors(
                np.load(config.voices_dir / f"{voice_id}.spks.npy", allow_pickle=False),
                np.load(config.voices_dir / f"{voice_id}.styles.npy", allow_pickle=False),
                voice_id,
            )
        (store.root / "results").mkdir(exist_ok=True)

    def voice_vectors(self, speaker, style, source):
        def validate(vector, name):
            vector = np.asarray(vector, dtype=np.float32).reshape(1, -1)
            if vector.shape[1] != self.manifest[f"{name}_dim"] or not np.isfinite(vector).all():
                raise ValueError(f"Invalid {name} vector for {source}")
            return vector

        return validate(speaker, "speaker"), validate(style, "style")

    def run(self, name, feed):
        if self.cuda and name in ("velocity", "vocoder"):
            return self.cuda.run(name, feed)
        session = self.sessions[name]
        needed = {x.name for x in session.get_inputs()}
        return session.run(None, {k: np.ascontiguousarray(v) for k, v in feed.items() if k in needed})

    def warmup(self):
        if not self.cuda:
            return
        self.cuda.warmup()
        tokens = self.tokenizer("Xin chào!")
        speaker, style = next(iter(self.voices.values()))
        self.run(
            "frontend",
            {
                "tokens": np.repeat(tokens[None], 2, axis=0),
                "lengths": np.full(2, len(tokens), np.int64),
                "speaker": np.repeat(speaker, 2, axis=0),
                "style": np.repeat(style, 2, axis=0),
                "drop": np.array([False, True]),
            },
        )

    def prepare(self, job_id, attempt):
        with self.cuda.context() if self.cuda else nullcontext():
            return self._prepare(job_id, attempt)

    def _prepare(self, job_id, attempt):
        job = self.store.start(job_id, attempt)
        if job is None:
            return None
        started = time.perf_counter()
        request = job["request"]
        tokens = self.tokenizer(request["text"])
        if request["voice"] is None:
            spk, delivery = job["reference_vectors"]
            speaker, style = self.voice_vectors(
                np.frombuffer(spk, dtype=np.float32), np.frombuffer(delivery, dtype=np.float32), "reference audio"
            )
        else:
            speaker, style = self.voices[request["voice"]]
        branches = []
        # Equal speaker/style scales eliminate the intermediate branch.
        scales = [(request["guidance"], False)]
        if request["guidance"] != 1:
            scales.append((1 - request["guidance"], True))
        counts = None
        frames = None
        batch = len(scales)
        features, logw, mask, branch_speaker, branch_style = self.run(
            "frontend",
            {
                "tokens": np.repeat(tokens[None], batch, axis=0),
                "lengths": np.full(batch, len(tokens), np.int64),
                "speaker": np.repeat(speaker, batch, axis=0),
                "style": np.repeat(style, batch, axis=0),
                "drop": np.array([dropped for _, dropped in scales], dtype=bool),
            },
        )
        for index, (coefficient, _) in enumerate(scales):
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
            condition = np.repeat(features[index], counts, axis=-1)[:, :frames]
            condition = np.pad(condition, ((0, 0), (0, frames - condition.shape[-1])))
            values = (condition, branch_speaker[index], branch_style[index])
            if self.cuda:
                values = tuple(self.cuda.tensor(value) for value in values)
            branches.append((coefficient, *values))
        state = State(job_id, attempt, request, branches, frames, np.random.default_rng(), started=started)
        state.prefix = np.empty((self.manifest["n_feats"], 0), np.float32)
        if self.cuda:
            state.prefix = self.cuda.tensor(state.prefix)
        state.audio_buffer = StreamingAudioBuffer(
            self.vocoder_context_frames, self.manifest["hop_length"], self.manifest["vocoder_padding"]
        )
        self.new_window(state)
        return state

    def frame_count(self, state, setting):
        if not state.request.get("streaming", True):
            # Denoise the full sequence together and flush Vocos once at the end.
            return state.frames if setting == "chunk" else 0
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
        noise *= state.request["temperature"]
        state.x = (
            self.cuda.torch.cat((state.prefix, self.cuda.tensor(noise)), dim=-1)
            if self.cuda
            else np.concatenate((state.prefix, noise), axis=-1)
        )
        state.frozen_frames = state.prefix.shape[-1]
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
        with self.cuda.context() if self.cuda else nullcontext():
            return self._step(states)

    def _step(self, states):
        groups = defaultdict(list)
        finished = set()
        live = self.store.active_attempts([(state.job_id, state.attempt) for state in states])
        for state in states:
            if (state.job_id, state.attempt) in live:
                groups[state.x.shape[-1]].append(state)
            else:
                finished.add(state.job_id)
        for width, group in groups.items():
            try:
                size = len(group)
                self.batch_stats[0] += 1
                self.batch_stats[1] += size
                self.batch_stats[2] = max(self.batch_stats[2], size)
                self.batch_stats[3] += int(size > 1)
                xs, times, conds, speakers, styles, rows = [], [], [], [], [], []
                for state in group:
                    t, dt = self.sampling_time(state)
                    local_time = np.full(width, t, dtype=np.float32)
                    prefix = state.prefix.shape[-1]
                    local_time[: state.frozen_frames] = 1
                    left = state.start - prefix
                    for coefficient, cond, speaker, style in state.branches:
                        xs.append(state.x)
                        times.append(local_time)
                        conds.append(cond[:, left : left + width])
                        speakers.append(speaker)
                        styles.append(style)
                        rows.append((state, coefficient, dt))
                stack = self.cuda.torch.stack if self.cuda else np.stack
                velocities = self.run(
                    "velocity",
                    {
                        "x": stack(xs),
                        "mask": np.ones((len(xs), 1, width), np.float32),
                        "times": np.stack(times),
                        "condition": stack(conds),
                        "speaker": stack(speakers),
                        "style": stack(styles),
                    },
                )[0]
                # Sum before updating x: all CFG branches evaluate the same original state.
                zeros_like = self.cuda.torch.zeros_like if self.cuda else np.zeros_like
                summed = {state.job_id: zeros_like(state.x) for state in group}
                for velocity, (state, coefficient, dt) in zip(velocities, rows):
                    summed[state.job_id] += coefficient * velocity
                for state in group:
                    frozen = state.frozen_frames
                    state.x[:, frozen:] += float(self.sampling_time(state)[1]) * summed[state.job_id][:, frozen:]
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
        if finished:
            self.flush_batch_stats()
        return finished

    def flush_batch_stats(self):
        if self.batch_stats[0]:
            self.store.record_batches(*self.batch_stats)
            self.batch_stats = [0, 0, 0, 0]

    def complete_window(self, state):
        if self.cuda:
            self.cuda.stream.synchronize()
        generated_at = time.perf_counter()
        count = min(self.frame_count(state, "chunk"), state.frames - state.start)
        prefix = state.prefix.shape[-1]
        final = state.start + count == state.frames
        center = self.manifest["vocoder_padding"] == "center"

        def decode_finalized(mel):
            real, imag = self.run("vocoder", {"mel": mel[None]})
            return (
                self.cuda.istft(real[0], imag[0], self.manifest["vocoder_padding"])
                if self.cuda
                else istft(
                    real[0],
                    imag[0],
                    self.manifest["n_fft"],
                    self.manifest["hop_length"],
                    self.manifest["vocoder_padding"],
                )
            )

        pcm = state.audio_buffer.push(state.x[:, prefix : prefix + count], decode_finalized, final=final)
        if self.cuda:
            pcm = pcm.cpu().numpy()
        samples = len(pcm)
        finite_mel = bool(self.cuda.torch.isfinite(state.x).all()) if self.cuda else np.isfinite(state.x).all()
        if len(pcm) != samples or not np.isfinite(pcm).all() or not finite_mel:
            raise ValueError(
                f"Invalid synthesized audio: samples={len(pcm)}/{samples}, "
                f"finite_pcm={bool(np.isfinite(pcm).all())}, finite_mel={bool(finite_mel)}"
            )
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
            # Monotonic and shared by every job on this host, so clients can
            # measure worker busy time across overlapping requests.
            "clock_ms": round(now * 1000, 1),
        }
        self.flush_batch_stats()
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
        context_mel = output[:, -context:] if context else output[:, :0]
        state.prefix = context_mel.clone() if self.cuda else context_mel.copy()
        state.start += count
        self.new_window(state)
        return False
