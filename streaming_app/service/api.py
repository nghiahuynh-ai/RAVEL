"""Business operations used by the gRPC API."""

import json
import logging
import time

import grpc

from streaming_app.proto import synthesis_pb2 as pb
from streaming_app.proto import synthesis_pb2_grpc as rpc
from streaming_app.service.config import (
    LIMITS,
    MAX_REFERENCE_BYTES,
    MAX_REFERENCE_SECONDS,
    validate_request,
)
from streaming_app.service.store import JobStore, WorkerUnavailable


class Service:
    def __init__(self, config, *, dispatch=None):
        self.config = config
        self.store = JobStore(config)
        self.manifest = config.manifest()
        self.voices = config.voices()
        self.dispatch = dispatch or self.dispatch_attempt

    def submit(self, payload, key=None):
        job = self.store.submit(validate_request(payload, self.config, self.manifest, self.voices), key)
        if job["state"] == "queued":
            try:
                self.dispatch(job)
            except WorkerUnavailable:
                self.store.finish(job["id"], job["attempt"], error="Inference worker is unavailable; resubmit this job")
                raise
        return self.store.get(job["id"])

    def dispatch_attempt(self, job):
        endpoint = self.store.worker_endpoint(job["id"], job["attempt"], assign=True)
        try:
            with grpc.insecure_channel(endpoint) as channel:
                rpc.InferenceServiceStub(channel).SubmitAttempt(
                    pb.AttemptRequest(job_id=job["id"], attempt=job["attempt"]),
                    metadata=self.worker_metadata(),
                    timeout=max(0.1, min(10, job["deadline"] - time.time())),
                )
        except grpc.RpcError as error:
            raise WorkerUnavailable("Inference worker is unavailable; retry later") from error

    def worker_metadata(self):
        return (("authorization", "Bearer " + self.config.api_key),) if self.config.api_key else ()

    def cancel(self, job_id):
        job = self.store.cancel(job_id)
        if job["state"] == "cancelled" and job["worker_id"]:
            try:
                endpoint = self.store.worker_endpoint(job["id"], job["attempt"])
                with grpc.insecure_channel(endpoint) as channel:
                    rpc.InferenceServiceStub(channel).CancelAttempt(
                        pb.AttemptRequest(job_id=job["id"], attempt=job["attempt"]),
                        metadata=self.worker_metadata(),
                        timeout=2,
                    )
            except (WorkerUnavailable, grpc.RpcError):
                # The durable cancellation already fences any further writes;
                # the worker's maintenance loop also aborts terminal attempts.
                logging.getLogger(__name__).debug("Worker unavailable during cancellation of %s", job_id)
        return job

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
            "defaults": {**self.manifest["defaults"], "streaming": True},
            "limits": LIMITS,
            "max_text_chars": self.config.max_text_chars,
            "max_reference_bytes": MAX_REFERENCE_BYTES,
            "max_reference_seconds": MAX_REFERENCE_SECONDS,
            "normalizer_available": False,
            "busy": bool(health["jobs"].get("running")),
            "ready": health["ready"],
            "voices": self.voices,
            "queue": health["jobs"],
            "queue_capacity": None,
            "max_running": self.config.max_running,
            "queue_backend": "sglang",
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
