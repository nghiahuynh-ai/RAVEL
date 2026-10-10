"""Direct API-to-worker RPCs, with all waiting delegated to SGLang."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import replace
from types import SimpleNamespace

import grpc
import pytest

from streaming_app.proto import synthesis_pb2 as pb
from streaming_app.proto import synthesis_pb2_grpc as rpc
from streaming_app.service.api import Service
from streaming_app.service.config import Config
from streaming_app.service.grpc_server import create_server
from streaming_app.service.store import JobStore
from streaming_app.service.worker import run_worker


@pytest.fixture
def config(tmp_path_factory):
    # Keep the shared path short enough for Linux's Unix socket address limit.
    root = tmp_path_factory.mktemp("dispatch")
    model, voices = root / "model", root / "voices"
    model.mkdir()
    voices.mkdir()
    (model / "manifest.json").write_text(
        json.dumps(
            {
                "format_version": 1,
                "checkpoint": "test",
                "sample_rate": 100,
                "hop_length": 2,
                "guidance_supported": True,
                "defaults": {
                    "steps": 2,
                    "chunk": 0.08,
                    "context": 0.04,
                    "lookahead": 0.04,
                    "guidance": 1,
                    "speed": 1,
                    "temperature": 1,
                },
            }
        )
    )
    (voices / "voices.json").write_text(json.dumps([{"id": "voice"}]))
    return Config(data_dir=root / "data", model_dir=model, voices_dir=voices, max_running=2, api_key="secret")


class HoldingEngine:
    """Receive every request, holding excess requests inside the engine."""

    def __init__(self, config):
        self.config = config
        self.calls, self.events, self.aborted = {}, {}, []
        self.tokenizer_manager = SimpleNamespace(abort_request=self.abort_request)

    async def async_generate(self, **kwargs):
        from streaming_app.sglang_model.model import decode_attempt

        attempt = kwargs["rid"]
        self.calls[attempt] = kwargs
        self.events[attempt] = asyncio.Event()
        if len(self.calls) <= self.config.max_running:
            JobStore(self.config).start(*decode_attempt(kwargs["input_ids"]))
        await self.events[attempt].wait()

    def abort_request(self, attempt):
        self.aborted.append(attempt)
        if attempt in self.events:
            self.events[attempt].set()


@asynccontextmanager
async def worker_service(config):
    engine, stopped = HoldingEngine(config), asyncio.Event()
    worker = asyncio.create_task(run_worker(config, engine, 100, stopped))
    service = Service(config)
    try:
        async with asyncio.timeout(10):
            while not (await asyncio.to_thread(service.store.health))["ready"]:
                if worker.done():
                    await worker
                await asyncio.sleep(0.01)
        yield service, engine
    finally:
        stopped.set()
        await asyncio.wait_for(worker, 10)


@pytest.mark.asyncio
async def test_direct_dispatch_exceeds_running_and_former_admission_limits(config):
    async with worker_service(config) as (service, engine):
        server, _, port = await create_server(service, "127.0.0.1:0")
        try:
            async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
                stub = rpc.SynthesisServiceStub(channel)
                metadata = (("authorization", "Bearer secret"),)
                message = pb.SubmitJobRequest(text="xin chào", voice="voice")
                jobs = await asyncio.gather(*[stub.SubmitJob(message, metadata=metadata) for _ in range(140)])
                assert len(engine.calls) == 140
                assert len({job.job_id for job in jobs}) == 140
                assert service.store.health()["jobs"] == {"queued": 138, "running": 2}
                assert service.info()["queue_capacity"] is None
                assert service.info()["queue_backend"] == "sglang"
                # Concurrent retries must preserve routing and schedule once.
                keyed = pb.SubmitJobRequest(text="xin chào", voice="voice", idempotency_key="same")
                retries = await asyncio.gather(*[stub.SubmitJob(keyed, metadata=metadata) for _ in range(12)])
                assert len({job.job_id for job in retries}) == 1
                assert len(engine.calls) == 141
        finally:
            await server.stop(0)
    assert not service.store.health()["ready"]
    assert service.store.health()["jobs"] == {"failed": 141}
    assert all("shut down" in service.store.get(job.job_id)["error"] for job in jobs)


@pytest.mark.asyncio
async def test_cancel_waiting_and_running_attempts_and_private_rpc_auth(config):
    config = replace(config, max_running=1)
    async with worker_service(config) as (service, engine):
        running, waiting = await asyncio.gather(
            asyncio.to_thread(service.submit, {"text": "first", "voice": "voice"}),
            asyncio.to_thread(service.submit, {"text": "second", "voice": "voice"}),
        )
        jobs = [running, waiting]
        assert {job["state"] for job in jobs} == {"queued", "running"}
        for job in jobs:
            await asyncio.to_thread(service.cancel, job["id"])
            assert job["attempt"] in engine.aborted
            assert not service.store.active(job["id"], job["attempt"])
            assert not service.store.append_chunk(job["id"], job["attempt"], {}, b"")
        endpoint = service.store.worker_endpoint(jobs[0]["id"], jobs[0]["attempt"])
        async with grpc.aio.insecure_channel(endpoint) as channel:
            stub = rpc.InferenceServiceStub(channel)
            attempt = pb.AttemptRequest(job_id=jobs[0]["id"], attempt=jobs[0]["attempt"])
            with pytest.raises(grpc.aio.AioRpcError) as caught:
                await stub.SubmitAttempt(attempt)
            assert caught.value.code() == grpc.StatusCode.UNAUTHENTICATED
            attempt.attempt = "wrong"
            with pytest.raises(grpc.aio.AioRpcError) as caught:
                await stub.SubmitAttempt(attempt, metadata=(("authorization", "Bearer secret"),))
            assert caught.value.code() == grpc.StatusCode.FAILED_PRECONDITION


@pytest.mark.asyncio
async def test_waiting_leases_are_renewed_and_expired_requests_are_aborted(config):
    config = replace(config, max_running=1, lease_seconds=1)
    async with worker_service(config) as (service, engine):
        await asyncio.to_thread(service.submit, {"text": "running", "voice": "voice"})
        waiting = await asyncio.to_thread(service.submit, {"text": "waiting", "voice": "voice"})
        initial_lease = waiting["lease_until"]
        async with asyncio.timeout(5):
            while service.store.get(waiting["id"])["lease_until"] <= initial_lease:
                await asyncio.sleep(0.02)
        assert service.store.get(waiting["id"])["state"] == "queued"
        with service.store.connection(write=True) as db:
            db.execute("UPDATE jobs SET deadline=? WHERE id=?", (time.time() - 1, waiting["id"]))
        async with asyncio.timeout(5):
            while waiting["attempt"] not in engine.aborted:
                await asyncio.sleep(0.02)
        failed = service.store.get(waiting["id"])
        assert failed["state"] == "failed"
        assert failed["error"] == "Job deadline exceeded"


@pytest.mark.asyncio
async def test_unavailable_worker_fails_submission_without_an_external_backlog(config):
    service = Service(config)
    server, _, port = await create_server(service, "127.0.0.1:0")
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = rpc.SynthesisServiceStub(channel)
            with pytest.raises(grpc.aio.AioRpcError) as caught:
                await stub.SubmitJob(
                    pb.SubmitJobRequest(text="test", voice="voice"), metadata=(("authorization", "Bearer secret"),)
                )
            assert caught.value.code() == grpc.StatusCode.UNAVAILABLE
        assert service.store.health()["jobs"] == {"failed": 1}
    finally:
        await server.stop(0)


def test_legacy_external_backlog_is_failed_on_upgrade(config):
    store = JobStore(config)
    job = store.submit({"text": "legacy"})
    with store.connection(write=True) as db:
        db.execute("UPDATE jobs SET attempt=NULL,lease_until=NULL WHERE id=?", (job["id"],))
    upgraded = JobStore(config).get(job["id"])
    assert upgraded["state"] == "failed"
    assert "External queue removed" in upgraded["error"]
