"""Business operations used by the gRPC API."""

import json

from streaming_app.service.config import LIMITS, validate_request
from streaming_app.service.store import JobStore


class Service:
    def __init__(self, config):
        self.config = config
        self.store = JobStore(config)
        self.manifest = config.manifest()
        self.voices = config.voices()

    def submit(self, payload, key=None):
        return self.store.submit(validate_request(payload, self.config, self.manifest, self.voices), key)

    def info(self):
        health = self.store.health()
        optimized = self.config.model_dir / "cuda" / "manifest.json"
        optimization = {}
        if self.config.cuda_optimized and optimized.is_file():
            optimization = json.loads(optimized.read_text()).get("optimization", {})
        return {
            "checkpoint": self.manifest["checkpoint"],
            "step": self.manifest.get("step"),
            "device": "onnxruntime",
            "sample_rate": self.manifest["sample_rate"],
            "hop_length": self.manifest["hop_length"],
            "defaults": self.manifest["defaults"],
            "limits": LIMITS,
            "max_text_chars": self.config.max_text_chars,
            "normalizer_available": False,
            "busy": bool(health["jobs"].get("running")),
            "ready": health["ready"],
            "voices": self.voices,
            "queue": health["jobs"],
            "queue_capacity": self.config.max_pending,
            "serving": "sglang",
            "model_format": "onnx",
            "batching": health["batching"],
            "optimization": optimization,
            "cuda_graphs": self.config.cuda_graphs,
            "solver_steps_per_decode": self.config.solver_steps_per_decode,
        }


def public_job(job):
    return {
        "job_id": job["id"],
        "status": job["state"],
        **{
            k: job[k]
            for k in (
                "created_at",
                "updated_at",
                "deadline",
                "chunks",
                "samples",
                "total_samples",
            )
        },
        "error": job["error"] or "",
        "elapsed_ms": job["elapsed_ms"] or 0,
        "rtf": job["rtf"] or 0,
        "request_json": json.dumps(job["request"], ensure_ascii=False),
    }
