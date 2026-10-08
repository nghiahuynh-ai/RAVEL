"""Device buffers and shape-specialized CUDA graphs for ONNX learned networks.

Torch supplies tensor storage, flow arithmetic and FFTs, never learned weights.
ONNX and tensor operations share a stream; only completed PCM leaves the GPU.
"""

import logging
from contextlib import contextmanager

import numpy as np

LOG = logging.getLogger(__name__)


class CudaRuntime:
    def __init__(self, config, manifest, device_id):
        import onnxruntime as ort
        import torch

        self.ort, self.torch = ort, torch
        self.config, self.manifest = config, manifest
        self.device = torch.device("cuda", device_id)
        self.stream = torch.cuda.current_stream(self.device)
        self.providers = [
            (
                "CUDAExecutionProvider",
                {
                    "device_id": device_id,
                    "user_compute_stream": str(self.stream.cuda_stream),
                    "cudnn_conv_algo_search": "HEURISTIC",
                },
            )
        ]
        self.graphs = {}
        self.uncaptured = set()
        self.envelopes = {}
        self.sessions = {}
        self.inputs = {}
        for name in ("velocity", "vocoder"):
            self.sessions[name] = self.session(name)
            self.inputs[name] = {x.name for x in self.sessions[name].get_inputs()}
        rate = manifest["sample_rate"] / manifest["hop_length"]
        defaults = manifest["defaults"]
        first = round(defaults["chunk"] * rate) + round(defaults["lookahead"] * rate)
        self.graph_widths = {first, first + round(defaults["context"] * rate)}
        with self.context():
            self.window = torch.hann_window(manifest["n_fft"], device=self.device)

    @contextmanager
    def context(self):
        with self.torch.cuda.device(self.device), self.torch.cuda.stream(self.stream):
            yield

    def tensor(self, value):
        with self.context():
            if isinstance(value, self.torch.Tensor):
                return value.to(self.device).contiguous()
            return self.torch.from_numpy(np.ascontiguousarray(value)).to(self.device)

    def session(self, name, shape=None):
        options = self.ort.SessionOptions()
        options.intra_op_num_threads = 1
        providers = self.providers
        if shape is not None:
            options.add_free_dimension_override_by_name("batch", shape[0])
            options.add_free_dimension_override_by_name("frames", shape[-1])
            providers = [(providers[0][0], {**providers[0][1], "enable_cuda_graph": "1"})]
        session = self.ort.InferenceSession(
            str(self.config.model_dir / f"{name}.onnx"),
            options,
            providers=providers,
        )
        if "CUDAExecutionProvider" not in session.get_providers():
            raise RuntimeError(f"{name} failed to initialize CUDA")
        session.disable_fallback()
        return session

    def run(self, name, feed):
        with self.context():
            tensors = {k: self.tensor(v) for k, v in feed.items() if k in self.inputs[name]}
            shape = tuple(tensors["x" if name == "velocity" else "mel"].shape)
            key = shape
            # Graphs cannot be evicted within an ORT session. Keep a bounded
            # number of specialized sessions; arbitrary tail/custom widths use
            # dynamic I/O binding without adding a graph to the cache.
            capture = (
                name == "velocity"
                and shape[-1] in self.graph_widths
                and self.config.cuda_graphs
                and self.manifest.get("optimization", {}).get("unpadded_velocity")
            )
            if (
                capture
                and key not in self.graphs
                and key not in self.uncaptured
                and len(self.graphs) < self.config.cuda_graph_cache_size
            ):
                try:
                    self.capture(key, tensors)
                except Exception:
                    LOG.warning(
                        "CUDA graph capture unavailable for %s; using dynamic CUDA I/O binding", key, exc_info=True
                    )
                    self.uncaptured.add(key)
            if capture and key in self.graphs:
                session, binding, buffers, outputs = self.graphs[key]
                for k, value in tensors.items():
                    buffers[k].copy_(value)
            else:
                session = self.sessions[name]
                buffers = tensors
                outputs = self.outputs(name, shape)
                binding = self.bind(session, buffers, outputs)
            # Captured buffers have a session-long lifetime. Dynamic bindings
            # own temporary tensors; finish their ORT work before those tensors
            # can return to Torch's allocator (ORT does not record Torch uses).
            options = None
            if capture and key in self.graphs:
                options = self.ort.RunOptions()
                options.add_run_config_entry("disable_synchronize_execution_providers", "1")
            session.run_with_iobinding(binding, options)
            return list(outputs.values())

    def outputs(self, name, shape):
        shapes = (
            {"velocity": shape}
            if name == "velocity"
            else {
                "real": (shape[0], self.manifest["n_fft"] // 2 + 1, shape[-1]),
                "imag": (shape[0], self.manifest["n_fft"] // 2 + 1, shape[-1]),
            }
        )
        return {k: self.torch.empty(v, dtype=self.torch.float32, device=self.device) for k, v in shapes.items()}

    def bind(self, session, inputs, outputs):
        binding = session.io_binding()
        for name, value in inputs.items():
            binding.bind_input(name, "cuda", self.device.index, np.float32, tuple(value.shape), value.data_ptr())
        for name, value in outputs.items():
            binding.bind_output(name, "cuda", self.device.index, np.float32, tuple(value.shape), value.data_ptr())
        return binding

    def capture(self, key, tensors):
        session = self.session("velocity", key)
        buffers = {k: value.clone() for k, value in tensors.items()}
        outputs = self.outputs("velocity", key)
        binding = self.bind(session, buffers, outputs)
        # Initial capture is synchronous and runs before the session is reused.
        session.run_with_iobinding(binding)
        self.graphs[key] = (session, binding, buffers, outputs)
        LOG.info("Captured velocity CUDA graph for shape %s", key)

    def warmup(self):
        """Pay model initialization/capture costs before worker readiness."""
        if not self.config.cuda_graphs or not self.manifest.get("optimization", {}).get("unpadded_velocity"):
            return
        branches = 1 if self.manifest["defaults"]["guidance"] == 1 else 2
        with self.context():
            job_counts = sorted({min(count, self.config.max_running) for count in (1, 2, 4, 8)})
            for jobs in job_counts:
                for width in sorted(self.graph_widths):
                    batch = branches * jobs
                    feed = {
                        "x": self.torch.zeros(batch, self.manifest["n_feats"], width, device=self.device),
                        "mask": self.torch.ones(batch, 1, width, device=self.device),
                        "times": self.torch.zeros(batch, width, device=self.device),
                        "condition": self.torch.zeros(batch, self.manifest["n_feats"], width, device=self.device),
                        "speaker": self.torch.zeros(batch, self.manifest["speaker_dim"], device=self.device),
                        "style": self.torch.zeros(batch, self.manifest["style_dim"], device=self.device),
                    }
                    self.run("velocity", feed)
                    if jobs == 1:
                        self.run("vocoder", {"mel": feed["x"][:1]})
            self.stream.synchronize()

    def istft(self, real, imag, padding):
        torch = self.torch
        n_fft, hop = self.manifest["n_fft"], self.manifest["hop_length"]
        frames = torch.fft.irfft(torch.complex(real, imag), n=n_fft, dim=0) * self.window[:, None]
        size = (frames.shape[1] - 1) * hop + n_fft
        pad = n_fft // 2 if padding == "center" else (n_fft - hop) // 2
        stop = size - pad if pad else size
        # Fold performs overlap-add on the GPU for both Vocos padding modes.
        audio = torch.nn.functional.fold(
            frames[None],
            (1, size),
            (1, n_fft),
            stride=(1, hop),
        ).flatten()[pad:stop]
        key = (frames.shape[1], padding)
        if key not in self.envelopes:
            window = np.hanning(n_fft + 1)[:-1].astype(np.float32)
            envelope = np.zeros(size, np.float32)
            for index in range(frames.shape[1]):
                envelope[index * hop : index * hop + n_fft] += window * window
            envelope = envelope[pad:stop]
            if np.any(envelope <= 1e-11):
                raise ValueError("Invalid Vocos overlap-add envelope")
            # Keep this small cache bounded for arbitrary request geometry.
            if len(self.envelopes) >= 32:
                self.envelopes.pop(next(iter(self.envelopes)))
            self.envelopes[key] = self.tensor(envelope)
        return audio / self.envelopes[key]
