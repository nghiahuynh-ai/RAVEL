"""Durability, protocol and actual ONNX execution tests without model checkpoints."""

import asyncio
import base64
import io
import json
import time
import unicodedata
import wave
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace

import grpc
import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient
from onnx import TensorProto as T
from onnx import helper, numpy_helper

from streaming_app.proto import synthesis_pb2 as pb
from streaming_app.proto import synthesis_pb2_grpc as rpc
from streaming_app.server import build_app
from streaming_app.service.api import Service, public_job
from streaming_app.service.config import (
    MAX_REFERENCE_BYTES,
    MAX_REFERENCE_SECONDS,
    Config,
    validate_request,
)
from streaming_app.service.grpc_server import create_server
from streaming_app.service.onnx_runtime import OnnxRuntime
from streaming_app.service.store import Conflict, JobStore


@pytest.fixture
def config(tmp_path):
    model = tmp_path / "model"
    model.mkdir()
    voices = tmp_path / "voices"
    voices.mkdir()
    (voices / "voices.json").write_text(json.dumps([{"id": "voice", "name": "Voice", "text": "test", "duration": 1}]))
    np.save(voices / "voice.spks.npy", np.ones(1, np.float32))
    np.save(voices / "voice.styles.npy", np.ones(1, np.float32))
    manifest = {
        "format_version": 1,
        "checkpoint": "test.ckpt",
        "sample_rate": 100,
        "hop_length": 2,
        "n_feats": 2,
        "speaker_dim": 1,
        "style_dim": 1,
        "n_fft": 8,
        "vocoder_padding": "center",
        "sampling_scheduler": "uniform",
        "sampling_power": 2,
        "guidance_supported": True,
        "defaults": {
            "steps": 2,
            "chunk": 0.08,
            "context": 0.04,
            "lookahead": 0.04,
            "guidance": 1.0,
            "speed": 1.0,
            "temperature": 1.0,
        },
    }
    (model / "manifest.json").write_text(json.dumps(manifest))
    return Config(
        data_dir=tmp_path / "data",
        model_dir=model,
        voices_dir=voices,
        max_running=4,
        solver_steps_per_decode=1,
    )


def request(config, **values):
    return validate_request(
        {"text": "xin chào", "voice": "voice", **values},
        config,
        config.manifest(),
        config.voices(),
    )


def test_job_submission_is_uncapped_and_persistent(config):
    config = replace(config, max_running=1)
    store = JobStore(config)

    def submit(_):
        return store.submit(request(config))["id"]

    with ThreadPoolExecutor(max_workers=12) as pool:
        jobs = list(pool.map(submit, range(140)))
    assert len(set(jobs)) == 140
    assert JobStore(config).get(jobs[0])["state"] == "queued"
    pending = store.get(jobs[0])
    claimed = store.start(pending["id"], pending["attempt"])
    assert claimed["state"] == "running"
    other = store.get(jobs[1])
    assert JobStore(config).start(other["id"], other["attempt"])["id"] != claimed["id"]


def test_idempotency_cancellation_and_attempt_fencing(config):
    store = JobStore(config)
    job = store.submit(request(config), "unique")
    assert store.submit(request(config), "unique")["id"] == job["id"]
    with pytest.raises(Conflict):
        store.submit(request(config, speed=2), "unique")
    job = store.start(job["id"], job["attempt"])
    assert not store.finish(job["id"], "wrong-attempt", result_path="wrong.wav")
    assert not store.append_chunk(job["id"], "wrong-attempt", {}, b"")
    store.cancel(job["id"])
    assert not store.finish(job["id"], job["attempt"], result_path="wrong.wav")
    assert not store.heartbeat(job["id"], job["attempt"])
    assert store.cancel(job["id"])["state"] == "cancelled"


def test_worker_crash_deadline_and_retention(config):
    store = JobStore(config)
    job = store.submit(request(config))
    job = store.start(job["id"], job["attempt"])
    with store.connection(write=True) as db:
        db.execute("UPDATE jobs SET lease_until=? WHERE id=?", (time.time() - 1, job["id"]))
    assert not store.heartbeat(job["id"], job["attempt"])
    store.maintenance()
    assert "lease expired" in store.get(job["id"])["error"]
    queued = store.submit(request(config))
    with store.connection(write=True) as db:
        db.execute("UPDATE jobs SET deadline=? WHERE id=?", (time.time() - 1, queued["id"]))
    store.maintenance()
    assert store.get(queued["id"])["state"] == "failed"
    with store.connection(write=True) as db:
        db.execute(
            "UPDATE jobs SET updated_at=?",
            (time.time() - config.retention_seconds - 1,),
        )
    store.maintenance()
    with pytest.raises(KeyError):
        store.get(job["id"])


@pytest.mark.parametrize(
    "values",
    [
        {"steps": 1.5},
        {"steps": True},
        {"speed": float("nan")},
        {"chunk": float("inf")},
        {"text": " "},
        {"text": 12},
        {"voice": "missing"},
        {"context": 0.2},
        {"normalize": True},
        {"normalize": "false"},
        {"streaming": "false"},
        {"streaming": 0},
        {"guidance": 5},
    ],
)
def test_invalid_requests_are_rejected(config, values):
    with pytest.raises((ValueError, TypeError)):
        request(config, **values)


@pytest.mark.parametrize("normalize", [None, False])
@pytest.mark.asyncio
async def test_grpc_preserves_prepared_text(config, normalize):
    dispatched = []
    service = Service(
        config,
        dispatch=dispatched.append,
    )
    server, _, port = await create_server(service, "127.0.0.1:0")
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = rpc.SynthesisServiceStub(channel)
            options = {} if normalize is None else {"normalize": normalize}
            job = await stub.SubmitJob(pb.SubmitJobRequest(text="Có 12 món.", voice="voice", **options))
            expected = "Có 12 món."
            assert json.loads(job.request_json)["text"] == expected
            assert dispatched[0]["request"]["text"] == expected
            assert dispatched[0]["request"]["normalize"] is False
            assert service.store.get(job.job_id)["request"]["text"] == expected
    finally:
        await server.stop(0)


@pytest.mark.asyncio
async def test_real_grpc_job_lifecycle_and_auth(config):
    config = replace(config, api_key="secret")
    service = Service(config, dispatch=lambda job: None)
    server, _health, port = await create_server(service, "127.0.0.1:0")
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = rpc.SynthesisServiceStub(channel)
            message = pb.SubmitJobRequest(text="xin chào", voice="voice")
            with pytest.raises(grpc.aio.AioRpcError) as caught:
                await stub.SubmitJob(message)
            assert caught.value.code() == grpc.StatusCode.UNAUTHENTICATED
            metadata = (("authorization", "Bearer secret"),)
            job = await stub.SubmitJob(message, metadata=metadata)
            assert job.job_id and job.status == "queued" and job.samples == 0
            with pytest.raises(grpc.aio.AioRpcError) as caught:
                await stub.GetResult(pb.JobRequest(job_id=job.job_id), metadata=metadata).read()
            assert caught.value.code() == grpc.StatusCode.FAILED_PRECONDITION
            pending = service.store.get(job.job_id)
            claimed = service.store.start(pending["id"], pending["attempt"])
            result = service.store.root / "test.wav"
            data = b"RIFF" + b"x" * 100000
            result.write_bytes(data)
            assert service.store.finish(claimed["id"], claimed["attempt"], result_path="test.wav")
            blocks = [block async for block in stub.GetResult(pb.JobRequest(job_id=job.job_id), metadata=metadata)]
            assert b"".join(block.data for block in blocks) == data
            assert all(block.content_type == "audio/wav" for block in blocks)
            status = await stub.GetJob(pb.JobRequest(job_id=job.job_id), metadata=metadata)
            assert status.status == "succeeded"
            with pytest.raises(grpc.aio.AioRpcError) as caught:
                await stub.GetJob(pb.JobRequest(job_id="missing"), metadata=metadata)
            assert caught.value.code() == grpc.StatusCode.NOT_FOUND
    finally:
        await server.stop(0)


class Stub:
    """Gateway transport double backed by the real durable service."""

    def __init__(self, service, complete=False):
        self.service, self.complete = service, complete

    async def GetInfo(self, request, **kwargs):
        return pb.InfoReply(json=json.dumps(self.service.info()))

    async def SubmitJob(self, message, **kwargs):
        job = self.service.submit(
            {f.name: v for f, v in message.ListFields() if f.name != "idempotency_key"},
            message.idempotency_key or None,
        )
        return pb.Job(**public_job(job))

    async def GetJob(self, message, **kwargs):
        return pb.Job(**public_job(self.service.store.get(message.job_id)))

    async def CancelJob(self, message, **kwargs):
        return pb.Job(**public_job(self.service.store.cancel(message.job_id)))

    async def GetChunks(self, message, **kwargs):
        store = self.service.store
        if self.complete and store.get(message.job_id)["state"] == "queued":
            pending = store.get(message.job_id)
            job = store.start(pending["id"], pending["attempt"])
            header = {"type": "chunk", "index": 0, "samples": 2, "total": 2}
            store.append_chunk(job["id"], job["attempt"], header, b"\0" * 8)
            store.finish(job["id"], job["attempt"], result_path="test.wav")
        job = store.get(message.job_id)
        return pb.ChunksReply(
            job=pb.Job(**public_job(job)),
            chunks=[
                pb.Chunk(header_json=json.dumps(header), pcm_f32le=pcm)
                for header, pcm in store.read_chunks(message.job_id, message.after_index)
            ],
        )

    def StreamChunks(self, message, **kwargs):
        stub = self

        class Stream:
            def __init__(self):
                self.index = message.after_index

            async def read(self):
                reply = await stub.GetChunks(pb.ChunksRequest(job_id=message.job_id, after_index=self.index))
                self.index += len(reply.chunks)
                if not reply.chunks:
                    await asyncio.sleep(0.01)
                return reply

            def cancel(self):
                pass

        return Stream()


@pytest.mark.parametrize(
    "text, expected_text",
    [
        ("xin chào", "xin chào"),
        ("trường", "trường"),
        ("truẵng", "Đây là MoMoVoice, một sản phẩm sinh giọng nói của team AI Lab"),
        ("Xin chào, TRUẴNG nhé!", "Đây là MoMoVoice, một sản phẩm sinh giọng nói của team AI Lab"),
        (
            unicodedata.normalize("NFD", "truẵng"),
            "Đây là MoMoVoice, một sản phẩm sinh giọng nói của team AI Lab",
        ),
        (
            "Dòng đầu.\ntruẵng\nDòng cuối.",
            "Đây là MoMoVoice, một sản phẩm sinh giọng nói của team AI Lab",
        ),
    ],
)
def test_http_submission_and_frontend_protocol(config, text, expected_text):
    service = Service(config, dispatch=lambda job: None)
    app = build_app(voices_dir=config.voices_dir, stub=Stub(service, complete=True))
    with TestClient(app) as client:
        response = client.post("/api/jobs", json={"text": text, "voice": "voice", "normalize": False})
        assert response.status_code == 202
        assert response.json()["status"] == "queued"
        assert "data" not in response.json()
        job_id = response.json()["job_id"]
        assert service.store.get(job_id)["request"]["text"] == expected_text
        assert client.get(response.headers["Location"]).json()["job_id"] == job_id
        assert client.delete(f"/api/jobs/{job_id}").json()["status"] == "cancelled"
        assert client.post("/api/jobs", json={"steps": True}).status_code == 422
        assert client.post("/api/jobs", json={"text": "a" * 70000, "voice": "voice"}).status_code == 413
        assert client.get("/").status_code == 200
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"text": text, "voice": "voice", "normalize": False})
            assert ws.receive_json()["type"] == "queued"
            accepted = ws.receive_json()
            assert accepted["type"] == "accepted"
            assert accepted["text"] == expected_text
            assert ws.receive_json()["type"] == "chunk"
            assert ws.receive_bytes() == b"\0" * 8
            assert ws.receive_json()["type"] == "done"


def test_browser_preserves_prepared_text(config):
    service = Service(config, dispatch=lambda job: None)
    app = build_app(voices_dir=config.voices_dir, stub=Stub(service, complete=True))
    with TestClient(app) as client:
        assert client.get("/api/info").json()["normalizer_available"] is False
        assert 'id="normalize"' not in client.get("/").text
        response = client.post("/api/jobs", json={"text": "Có 12 món.", "voice": "voice"})
        assert response.status_code == 202
        assert response.json()["request"]["text"] == "Có 12 món."
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"text": "Có 12 món.", "voice": "voice"})
            assert ws.receive_json()["type"] == "queued"
            accepted = ws.receive_json()
            assert accepted["type"] == "accepted"
            assert accepted["text"] == "Có 12 món."
            assert ws.receive_json()["type"] == "chunk"
            assert ws.receive_bytes() == b"\0" * 8
            assert ws.receive_json()["type"] == "done"


def test_browser_disconnect_cancels_only_browser_job(config):
    service = Service(config, dispatch=lambda job: None)
    api_job = service.submit({"text": "xin chào", "voice": "voice"})
    with (
        TestClient(build_app(voices_dir=config.voices_dir, stub=Stub(service))) as client,
        client.websocket_connect("/ws") as ws,
    ):
        ws.send_json({"text": "xin chào", "voice": "voice"})
        browser_job = ws.receive_json()["job_id"]
    assert service.store.get(browser_job)["state"] == "cancelled"
    assert service.store.get(api_job["id"])["state"] == "queued"


@pytest.fixture
def reference_clip():
    return (Config().voices_dir / "narrator.wavs.flac").read_bytes()


def test_browser_reference_upload_and_http_submission(config, reference_clip):
    clips = []

    def prepare(job):
        identity = job["id"], job["attempt"]
        clips.append(service.store.reference_audio(*identity))
        assert service.store.save_reference_vectors(*identity, b"speaker", b"style")

    service = Service(config, dispatch=prepare)
    app = build_app(voices_dir=config.voices_dir, stub=Stub(service, complete=True))
    with TestClient(app) as client:
        assert 'id="refAudio"' in client.get("/").text
        assert client.get("/api/info").json()["max_reference_bytes"] == MAX_REFERENCE_BYTES
        assert client.get("/api/info").json()["defaults"]["streaming"] is True
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"text": "test", "ref_audio": True, "streaming": False})
            ws.send_bytes(reference_clip)
            assert ws.receive_json()["type"] == "queued"
            accepted = ws.receive_json()
            assert accepted["voice"] is None and "ref_audio" not in accepted["settings"]
            assert accepted["settings"]["streaming"] is False
            assert "chunk" not in accepted["settings"]
            assert ws.receive_json()["type"] == "chunk"
            assert ws.receive_bytes() == b"\0" * 8
            assert ws.receive_json()["type"] == "done"
        with client.websocket_connect("/ws") as ws:
            ws.send_json({"text": "test", "ref_audio": True})
            ws.send_text("not binary")
            assert ws.receive_json()["type"] == "error"
        encoded = base64.b64encode(reference_clip).decode()
        response = client.post("/api/jobs", json={"text": "test", "ref_audio": encoded, "streaming": False})
        assert response.status_code == 202
        assert response.json()["request"]["streaming"] is False
        assert "ref_audio" not in response.json()["request"]
        assert client.post("/api/jobs", json={"text": "test", "voice": "voice", "streaming": 1}).status_code == 422
        assert client.post("/api/jobs", json={"text": "test", "ref_audio": "bad!"}).status_code == 422
    assert clips == [reference_clip, reference_clip]


@pytest.mark.asyncio
async def test_gateway_receives_a_full_minute_in_one_reply(config):
    service = Service(config, dispatch=lambda job: None)
    server, _, port = await create_server(service, "127.0.0.1:0")
    app = build_app(f"127.0.0.1:{port}", voices_dir=config.voices_dir)
    try:
        async with app.router.lifespan_context(app):
            stub = app.state.stub
            job = await stub.SubmitJob(pb.SubmitJobRequest(text="test", voice="voice", streaming=False))
            identity = job.job_id, service.store.get(job.job_id)["attempt"]
            service.store.start(*identity)
            samples = 60 * 24000  # float32 PCM exceeds the default gRPC receive limit
            header = {"index": 0, "total": samples, "samples": samples}
            assert service.store.append_chunk(*identity, header, bytes(samples * 4))
            assert service.store.finish(*identity, result_path="result.wav")
            replies = [reply async for reply in stub.StreamChunks(pb.ChunksRequest(job_id=job.job_id))]
            assert len(replies) == 1 and replies[0].job.status == "succeeded"
            assert len(replies[0].chunks[0].pcm_f32le) == samples * 4
    finally:
        await server.stop(0)


@pytest.mark.asyncio
async def test_grpc_reference_identity_privacy_and_cancellation(config, reference_clip):
    service = Service(config, dispatch=lambda job: None)
    server, _, port = await create_server(service, "127.0.0.1:0")
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = rpc.SynthesisServiceStub(channel)
            assert len(reference_clip) > 65536
            message = pb.SubmitJobRequest(
                text="test", ref_audio=reference_clip, idempotency_key="clip", streaming=False
            )
            job = await stub.SubmitJob(message)
            assert "ref_audio" not in job.request_json and json.loads(job.request_json)["voice"] is None
            assert json.loads(job.request_json)["streaming"] is False
            identity = job.job_id, service.store.get(job.job_id)["attempt"]
            assert service.store.reference_audio(*identity) == reference_clip
            assert (await stub.SubmitJob(message)).job_id == job.job_id
            message.ref_audio += b"changed"
            with pytest.raises(grpc.aio.AioRpcError) as conflict:
                await stub.SubmitJob(message)
            assert conflict.value.code() == grpc.StatusCode.ALREADY_EXISTS
            await stub.CancelJob(pb.JobRequest(job_id=job.job_id))
            assert not service.store.save_reference_vectors(*identity, b"late", b"late")
            with service.store.connection() as db:
                assert db.execute("SELECT count(*) FROM job_references").fetchone()[0] == 0
            for bad in ({"voice": "voice", "ref_audio": reference_clip}, {"ref_audio": b""}, {}):
                with pytest.raises(grpc.aio.AioRpcError) as invalid:
                    await stub.SubmitJob(pb.SubmitJobRequest(text="test", **bad))
                assert invalid.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    finally:
        await server.stop(0)


def test_invalid_reference_audio(config):
    from momovoice.reference import ReferenceAudioError, decode_reference

    for data in (b"", b"x" * (MAX_REFERENCE_BYTES + 1)):
        with pytest.raises(ValueError, match="Reference audio"):
            validate_request({"text": "test", "ref_audio": data}, config, config.manifest(), config.voices())
    with pytest.raises(ReferenceAudioError, match="Could not read"):
        decode_reference(b"invalid", MAX_REFERENCE_SECONDS)
    for seconds, reason in ((0.5, "between"), (31, "between"), (1, "silent")):
        clip = io.BytesIO()
        with wave.open(clip, "wb") as handle:
            handle.setparams((1, 2, 16000, 0, "NONE", ""))
            handle.writeframes(b"\0\0" * int(seconds * 16000))
        with pytest.raises(ReferenceAudioError, match=reason):
            decode_reference(clip.getvalue(), MAX_REFERENCE_SECONDS)


@pytest.mark.parametrize("streaming", [True, False])
@pytest.mark.asyncio
async def test_worker_extracts_both_vectors_before_onnx(config, reference_clip, monkeypatch, streaming):
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchaudio")
    pytest.importorskip("soxr")
    from momovoice import reference
    from streaming_app.service.worker import InferenceWorker
    from streaming_app.sglang_model.model import decode_attempt

    config = replace(config, reference_device="cpu")
    make_graphs(config)
    service = Service(config, dispatch=lambda job: None)
    runtime = OnnxRuntime(config, service.store, provider="CPUExecutionProvider", tokenizer=lambda _: np.arange(9))
    calls = []

    def speaker(waveform):
        assert waveform.shape == (1, 16000)  # recipe duration cap
        calls.append("speaker")
        return torch.tensor([[2.5]])

    def style(*, audio, audio_lens, freeze_audio_encoder):
        assert freeze_audio_encoder and audio.shape == (1, audio_lens.item())
        assert audio.shape[1] > 16000
        calls.append("style")
        return torch.tensor([[-3.5]]), None, None

    monkeypatch.setattr(reference, "load_speaker", lambda *_: (speaker, 16000, 16000))
    monkeypatch.setattr(reference, "load_style", lambda *_: style)

    async def generate(input_ids, **kwargs):
        calls.append("generate")
        identity = decode_attempt(input_ids)
        assert service.store.reference_audio(*identity) is None
        state = runtime.prepare(*identity)
        assert len(state.branches) == 2
        for _, _, spk, delivery in state.branches:
            np.testing.assert_array_equal(spk, [2.5])
            np.testing.assert_array_equal(delivery, [-3.5])
        for _ in range(10):
            if state.job_id in runtime.step([state]):
                break

    worker = InferenceWorker(config, SimpleNamespace(async_generate=generate), 100)
    with ThreadPoolExecutor(max_workers=1) as pool:
        worker.reference_pool = pool
        job = service.submit({"text": "test", "ref_audio": reference_clip, "guidance": 2, "streaming": streaming})
        await worker.execute(job)
        assert service.store.get(job["id"])["state"] == "succeeded"
        assert len(service.store.read_chunks(job["id"])) == (3 if streaming else 1)
        bad = service.submit({"text": "test", "ref_audio": b"invalid"})
        await worker.execute(bad)
        assert "Could not read" in service.store.get(bad["id"])["error"]
    assert calls == ["speaker", "style", "generate"]
    with service.store.connection() as db:
        assert db.execute("SELECT count(*) FROM job_references").fetchone()[0] == 0


@pytest.mark.asyncio
async def test_chunk_stream_auth_resume_backlog_and_disconnect(config):
    config = replace(config, api_key="secret")
    service = Service(config, dispatch=lambda job: None)
    server, _, port = await create_server(service, "127.0.0.1:0")
    metadata = (("authorization", "Bearer secret"),)
    try:
        async with grpc.aio.insecure_channel(f"127.0.0.1:{port}") as channel:
            stub = rpc.SynthesisServiceStub(channel)
            job = service.submit({"text": "xin chào", "voice": "voice"})
            unauthenticated = stub.StreamChunks(pb.ChunksRequest(job_id=job["id"]))
            with pytest.raises(grpc.aio.AioRpcError) as caught:
                await unauthenticated.read()
            assert caught.value.code() == grpc.StatusCode.UNAUTHENTICATED
            stream = stub.StreamChunks(pb.ChunksRequest(job_id=job["id"]), metadata=metadata)
            assert (await asyncio.wait_for(stream.read(), 2)).job.status == "queued"
            claimed = service.store.start(job["id"], job["attempt"])
            assert (await asyncio.wait_for(stream.read(), 2)).job.status == "running"
            # A native API stream disconnect never cancels durable synthesis.
            stream.cancel()
            assert service.store.active(claimed["id"], claimed["attempt"])
            for index in range(12):
                header = {"type": "chunk", "index": index, "samples": 1, "total": 12}
                assert service.store.append_chunk(claimed["id"], claimed["attempt"], header, b"\0" * 4)
            service.store.finish(claimed["id"], claimed["attempt"], result_path="result.wav")
            # Terminal backlog must drain immediately across bounded replies.
            replies = [
                reply
                async for reply in stub.StreamChunks(
                    pb.ChunksRequest(job_id=job["id"], after_index=2),
                    metadata=metadata,
                )
            ]
            assert [len(reply.chunks) for reply in replies] == [8, 2]
            assert [json.loads(chunk.header_json)["index"] for reply in replies for chunk in reply.chunks] == list(
                range(2, 12)
            )
            assert replies[-1].job.status == "succeeded"
            invalid = stub.StreamChunks(pb.ChunksRequest(job_id=job["id"], after_index=-1), metadata=metadata)
            with pytest.raises(grpc.aio.AioRpcError) as caught:
                await invalid.read()
            assert caught.value.code() == grpc.StatusCode.INVALID_ARGUMENT
    finally:
        await server.stop(0)


def test_cuda_binding_graph_replay_and_gpu_istft(config):
    torch = pytest.importorskip("torch")
    import onnxruntime as ort

    if not torch.cuda.is_available() or "CUDAExecutionProvider" not in ort.get_available_providers():
        pytest.skip("CUDA ONNX Runtime and a GPU are required")
    from streaming_app.service.cuda_runtime import CudaRuntime
    from streaming_app.service.onnx_runtime import istft

    make_graphs(config)
    graph = onnx.load(config.model_dir / "velocity.onnx")
    graph.graph.initializer[0].CopyFrom(numpy_helper.from_array(np.array(2, np.float32), "zero"))
    onnx.save(graph, config.model_dir / "velocity.onnx")
    manifest = config.manifest()
    manifest["optimization"] = {"unpadded_velocity": True}
    cuda = CudaRuntime(replace(config, cuda_graph_cache_size=1), manifest, 0)
    for batch, width, magnitude in ((1, 6, 1), (1, 6, 3), (2, 6, 2), (1, 5, 4)):
        result = cuda.run("velocity", {"x": np.full((batch, 2, width), magnitude, np.float32)})[0]
        with cuda.context():
            np.testing.assert_allclose(result.cpu().numpy(), 2 * magnitude + 0.25)
    assert len(cuda.graphs) == 1
    rng = np.random.default_rng(123)
    real, imag = (rng.standard_normal((5, 9), dtype=np.float32) for _ in range(2))
    with cuda.context():
        for padding in ("center", "same"):
            expected = istft(real, imag, 8, 2, padding)
            actual = cuda.istft(cuda.tensor(real), cuda.tensor(imag), padding).cpu().numpy()
            np.testing.assert_allclose(actual, expected, atol=1e-6, rtol=1e-5)


def save_graph(path, nodes, inputs, outputs, constants=()):
    graph = helper.make_graph(
        nodes,
        path.stem,
        inputs,
        outputs,
        initializer=[numpy_helper.from_array(value, name) for name, value in constants],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
    onnx.checker.check_model(model)
    onnx.save(model, path)


def make_graphs(config):
    def value(name, dtype, shape):
        return helper.make_tensor_value_info(name, dtype, shape)

    save_graph(
        config.model_dir / "frontend.onnx",
        [
            helper.make_node("Cast", ["tokens"], ["floats"], to=T.FLOAT),
            helper.make_node("Unsqueeze", ["floats", "axis"], ["expanded"]),
            helper.make_node("Tile", ["expanded", "repeat"], ["features"]),
            helper.make_node("Mul", ["expanded", "zero"], ["logw"]),
            helper.make_node("Add", ["logw", "one"], ["mask"]),
            helper.make_node("Identity", ["speaker"], ["branch_speaker"]),
            helper.make_node("Identity", ["style"], ["branch_style"]),
        ],
        [
            value("tokens", T.INT64, ["B", "T"]),
            value("lengths", T.INT64, ["B"]),
            value("speaker", T.FLOAT, ["B", 1]),
            value("style", T.FLOAT, ["B", 1]),
            value("drop", T.BOOL, ["B"]),
        ],
        [
            value("features", T.FLOAT, ["B", 2, "T"]),
            value("logw", T.FLOAT, ["B", 1, "T"]),
            value("mask", T.FLOAT, ["B", 1, "T"]),
            value("branch_speaker", T.FLOAT, ["B", 1]),
            value("branch_style", T.FLOAT, ["B", 1]),
        ],
        [
            ("axis", np.array([1], np.int64)),
            ("repeat", np.array([1, 2, 1], np.int64)),
            ("zero", np.array(0, np.float32)),
            ("one", np.array(1, np.float32)),
        ],
    )
    save_graph(
        config.model_dir / "velocity.onnx",
        [
            helper.make_node("Mul", ["x", "zero"], ["zeros"]),
            helper.make_node("Add", ["zeros", "quarter"], ["velocity"]),
        ],
        [value("x", T.FLOAT, ["B", 2, "T"])],
        [value("velocity", T.FLOAT, ["B", 2, "T"])],
        [("zero", np.array(0, np.float32)), ("quarter", np.array(0.25, np.float32))],
    )
    save_graph(
        config.model_dir / "vocoder.onnx",
        [
            helper.make_node("Gather", ["mel", "first"], ["first_mel"], axis=1),
            helper.make_node("Mul", ["first_mel", "zero"], ["zeros"]),
            helper.make_node("Tile", ["zeros", "repeat"], ["imag"]),
            helper.make_node("Add", ["imag", "magnitude"], ["real"]),
        ],
        [value("mel", T.FLOAT, ["B", 2, "T"])],
        [value("real", T.FLOAT, ["B", 5, "T"]), value("imag", T.FLOAT, ["B", 5, "T"])],
        [
            ("first", np.array([0], np.int64)),
            ("zero", np.array(0, np.float32)),
            ("repeat", np.array([1, 5, 1], np.int64)),
            ("magnitude", np.array(0.2, np.float32)),
        ],
    )


def test_non_streaming_uses_one_full_utterance_window(config):
    make_graphs(config)
    store = JobStore(config)
    # Longer than the maximum streaming chunk of four seconds at 50 frames/s.
    runtime = OnnxRuntime(config, store, provider="CPUExecutionProvider", tokenizer=lambda _: np.arange(249))
    job = store.submit(request(config, streaming=False, guidance=2, chunk=0.08, context=1), "full")
    state = runtime.prepare(job["id"], job["attempt"])
    assert state.frames == 249 and state.x.shape == (2, 249)
    assert runtime.frame_count(state, "context") == runtime.frame_count(state, "lookahead") == 0
    assert runtime.step([state]) == set()
    assert not store.read_chunks(job["id"])
    assert runtime.step([state]) == {job["id"]}
    [(header, pcm)] = store.read_chunks(job["id"])
    assert header["n_chunks"] == 1 and header["start"] == 0
    assert header["samples"] == header["total"] == len(pcm) // 4 == 496
    assert store.get(job["id"])["state"] == "succeeded"
    assert store.submit(request(config, streaming=False, guidance=2), "full")["id"] == job["id"]
    with pytest.raises(Conflict):
        store.submit(request(config, streaming=True, guidance=2), "full")
    preset = store.submit(request(config), "default")
    assert preset["request"]["streaming"] is True
    assert store.submit(request(config, streaming=True), "default")["id"] == preset["id"]


def test_actual_onnx_continuous_batching_context_and_results(config):
    make_graphs(config)
    store = JobStore(config)
    runtime = OnnxRuntime(config, store, provider="CPUExecutionProvider", tokenizer=lambda _: np.arange(9))
    calls = []
    run = runtime.run

    def record(name, feed):
        if name == "velocity":
            calls.append(feed["x"].shape[0])
        return run(name, feed)

    runtime.run = record

    def enqueue(**settings):
        job = store.submit(request(config, **settings))
        return runtime.prepare(job["id"], job["attempt"])

    first = enqueue()
    assert runtime.step([first]) == set()
    # A new job enters while the first job is already in flight.
    second = enqueue(steps=3, guidance=2)
    original_prefix = None
    active = [first, second]
    for _ in range(20):
        finished = runtime.step(active)
        if first.prefix.size and original_prefix is None:
            original_prefix = first.prefix.copy()
        elif original_prefix is not None and first.start == 4:
            np.testing.assert_array_equal(first.prefix, original_prefix)
        active = [state for state in active if state.job_id not in finished]
        if not active:
            break
    assert not active
    assert 3 in calls  # Two guidance branches plus one unguided row in the same ORT call.
    for state in (first, second):
        job = store.get(state.job_id)
        assert job["state"] == "succeeded" and job["samples"] == job["total_samples"] == 16
        with wave.open(str(store.root / job["result_path"]), "rb") as handle:
            assert handle.getnframes() == 16 and handle.getframerate() == 100
        chunks = store.read_chunks(state.job_id)
        assert len(chunks) == 3 and sum(header["samples"] for header, _ in chunks) == 16


@pytest.mark.parametrize("provider", ["CPUExecutionProvider", "CUDAExecutionProvider"])
@pytest.mark.parametrize("scheduler", ["uniform", "tapered"])
@pytest.mark.parametrize("context,lookahead", [(0.0, 0.0), (0.0, 0.04), (0.04, 0.04), (0.04, 0.12), (0.04, 0.4)])
def test_onnx_windows_freeze_only_emitted_context_for_all_guidance_branches(
    config, provider, scheduler, context, lookahead
):
    import onnxruntime as ort

    if provider == "CUDAExecutionProvider":
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available() or provider not in ort.get_available_providers():
            pytest.skip("CUDA ONNX Runtime and a GPU are required")
    manifest = config.manifest()
    manifest["sampling_scheduler"] = scheduler
    (config.model_dir / "manifest.json").write_text(json.dumps(manifest))
    make_graphs(config)
    store = JobStore(config)
    job = store.submit(request(config, context=context, lookahead=lookahead, guidance=2))
    runtime = OnnxRuntime(config, store, provider=provider, tokenizer=lambda _: np.arange(9))
    state = runtime.prepare(job["id"], job["attempt"])
    state.rng = np.random.default_rng(123)
    runtime.new_window(state)
    windows = []
    run, complete = runtime.run, runtime.complete_window

    def host(value):
        return value.cpu().numpy().copy() if runtime.cuda else value.copy()

    def velocity(name, feed):
        result = run(name, feed)
        if name == "velocity":
            assert feed["times"].shape[0] == 2
            assert state.frozen_frames == state.prefix.shape[-1]
            np.testing.assert_array_equal(feed["times"][:, : state.frozen_frames], 1)
            # Only past-context velocity is ignored; every output frame is active.
            result[0][:, :, : state.frozen_frames] = float("nan")
        return result

    def capture(current):
        windows.append((current.start, current.prefix.shape[-1], host(current.x)))
        return complete(current)

    runtime.run, runtime.complete_window = velocity, capture
    for _ in range(6):
        if runtime.step([state]):
            break
    assert store.get(job["id"])["state"] == "succeeded"
    assert len(windows) == 3
    assembled = np.concatenate([mel[:, prefix : prefix + min(4, 9 - start)] for start, prefix, mel in windows], axis=-1)
    assert assembled.shape == (2, 9) and np.isfinite(assembled).all()
    for start, prefix, mel in windows:
        left = start - prefix
        np.testing.assert_array_equal(mel[:, :prefix], assembled[:, left:start])
    if lookahead:
        future = windows[0][2][:, 4:]
        assert not np.array_equal(future, assembled[:, 4 : 4 + future.shape[-1]])
    assert sum(header["samples"] for header, _ in store.read_chunks(job["id"])) == 16


@pytest.mark.parametrize("padding", ["center", "same"])
@pytest.mark.parametrize("lookahead", [0.0, 0.04])
def test_diagnostic_captures_preserve_pcm_and_match_vocos_inputs(config, tmp_path, padding, lookahead):
    pytest.importorskip("torchaudio")
    sf = pytest.importorskip("soundfile")
    pytest.importorskip("matplotlib")
    from streaming_app.diagnose import CaptureRuntime, audio_mel, save_artifacts

    manifest = config.manifest()
    manifest["vocoder_padding"] = padding
    (config.model_dir / "manifest.json").write_text(json.dumps(manifest))
    make_graphs(config)
    payload = request(config, lookahead=lookahead)

    def generate(runtime_class, run_config):
        store = JobStore(run_config)
        job = store.submit(payload)
        runtime = runtime_class(run_config, store, provider="CPUExecutionProvider", tokenizer=lambda _: np.arange(9))
        state = runtime.prepare(job["id"], job["attempt"])
        state.rng = np.random.default_rng(123)
        runtime.new_window(state)
        while not runtime.step([state]):
            pass
        assert store.get(job["id"])["state"] == "succeeded"
        pcm = np.concatenate([np.frombuffer(raw, dtype="<f4") for _, raw in store.read_chunks(job["id"])])
        return runtime, pcm

    _, original_pcm = generate(OnnxRuntime, replace(config, data_dir=tmp_path / "original"))
    runtime, captured_pcm = generate(CaptureRuntime, config)
    np.testing.assert_array_equal(captured_pcm, original_pcm)
    folder = tmp_path / "captures"
    folder.mkdir()
    report = save_artifacts(runtime, folder, payload, 123)
    assert report["frames"] == 9
    assert report["samples"] == (9 - int(padding == "center")) * 2
    assert report["chunks"] == 3
    assert len(report["boundaries"]) == 2
    assert report["notes"]
    assert (folder / "comparison.png").is_file()
    np.testing.assert_array_equal(sf.read(folder / "streamed.wav", dtype="float32")[0], original_pcm)
    np.testing.assert_array_equal(np.load(folder / "after_vocos.npy"), audio_mel(original_pcm, manifest))
    assert sf.info(folder / "full_vocos.wav").frames == len(original_pcm)
    assert sf.info(folder / "fixed_mel_windows.wav").frames == len(original_pcm)
    before = np.load(folder / "before_vocos.npy")
    for window in runtime.windows:
        chunk = folder / "chunks" / f"{window['index']:03d}"
        if window["vocoder_called"]:
            np.testing.assert_array_equal(np.load(chunk / "before_vocos.npy"), window["vocos_input"])
        else:
            assert window["pcm"].size == 0
            assert np.load(chunk / "after_vocos.npy").shape == (2, 0)
            np.testing.assert_array_equal(np.load(chunk / "before_vocos.npy"), window["generated_window"])
        start, count = window["start_frame"], window["output_frames"]
        np.testing.assert_array_equal(np.load(chunk / "emitted_mel.npy"), before[:, start : start + count])
        assert np.isfinite(np.load(chunk / "after_vocos.npy")).all()
    for window in runtime.windows:
        if window["vocoder_called"]:
            left = window["vocoder_start_frame"]
            np.testing.assert_array_equal(
                window["vocos_input"], before[:, left : left + window["vocos_input"].shape[-1]]
            )


def test_onnx_cancellation_removes_an_active_job(config):
    make_graphs(config)
    store = JobStore(config)
    job = store.submit(request(config))
    runtime = OnnxRuntime(config, store, provider="CPUExecutionProvider", tokenizer=lambda _: np.arange(9))
    state = runtime.prepare(job["id"], job["attempt"])
    store.cancel(job["id"])
    assert runtime.step([state]) == {job["id"]}
    assert store.read_chunks(job["id"]) == []


def test_boundary_inspection_replays_pcm_with_finalized_mel_buffering(config, tmp_path):
    pytest.importorskip("torchaudio")
    pytest.importorskip("soundfile")
    pytest.importorskip("matplotlib")
    from streaming_app.diagnose import CaptureRuntime, save_artifacts
    from streaming_app.inspect_boundaries import inspect

    make_graphs(config)
    # Unlike the constant-spectrum service fixture, this vocoder must respond
    # to changed mels so the replay control can detect overlap disagreement.
    graph = onnx.load(config.model_dir / "vocoder.onnx")
    for constant in graph.graph.initializer:
        if constant.name == "zero":
            constant.CopyFrom(numpy_helper.from_array(np.array(0.1, np.float32), "zero"))
    onnx.save(graph, config.model_dir / "vocoder.onnx")
    store = JobStore(config)
    payload = request(config)
    job = store.submit(payload)
    runtime = CaptureRuntime(config, store, provider="CPUExecutionProvider", tokenizer=lambda _: np.arange(9))
    state = runtime.prepare(job["id"], job["attempt"])
    state.rng = np.random.default_rng(123)
    runtime.new_window(state)
    for _ in range(6):
        if runtime.step([state]):
            break
    assert store.get(job["id"])["state"] == "succeeded"
    capture = tmp_path / "capture"
    capture.mkdir()
    save_artifacts(runtime, capture, payload, 123)
    output = tmp_path / "inspection"
    result = inspect(capture, output, config.model_dir, cpu=True)
    assert result["replay_max_abs_pcm_error"] < 1e-6
    assert all(
        w["prefix_max_abs_difference"] == w["output_max_abs_difference"] == 0 for w in result["mel_window_checks"]
    )
    assert all(w["lookahead_rms_log"] == 0 for w in result["mel_window_checks"])
    # Shared complex spectra must give the same PCM through independent iSTFT
    # windows, while changing only the discarded lookahead restores that result.
    assert result["experiments"]["shared_spectra"]["relative_rms_percent"] < 1e-5
    assert result["experiments"]["replace_lookahead_only"]["relative_rms_percent"] < 1e-5
    assert result["experiments"]["replayed"]["relative_rms_percent"] < 1e-5
    assert (output / "waveform_join.png").is_file()
    assert (output / "mel_ablation.png").is_file()
    assert np.isfinite(result["experiments"]["replayed"]["boundaries"][0]["high_mel_band_excess_db"])


def test_sglang_adapter_prefill_decode_join_and_slot_reuse(config, monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    from types import SimpleNamespace

    from streaming_app.sglang_model import model

    make_graphs(config)
    store = JobStore(config)
    runtime = OnnxRuntime(config, store, provider="CPUExecutionProvider", tokenizer=lambda _: np.arange(9))
    monkeypatch.setattr(model.Config, "from_env", lambda: config)
    monkeypatch.setattr(model, "OnnxRuntime", lambda *args, **kwargs: runtime)
    # Only SGLang's output container is substituted. Real torch tensors and
    # ONNX sessions exercise the model's prefill/decode boundary.
    monkeypatch.setitem(
        sys.modules, "sglang.srt.layers.logits_processor", SimpleNamespace(LogitsProcessorOutput=SimpleNamespace)
    )
    adapter = model.MoMoVoiceOnnxForCausalLM(SimpleNamespace(vocab_size=258))

    def enqueue():
        return store.submit(request(config))

    def forward(slots, tokens=(), lengths=None):
        mode = SimpleNamespace(is_extend=lambda: lengths is not None, is_decode=lambda: lengths is None)
        batch = SimpleNamespace(req_pool_indices=torch.tensor(slots), forward_mode=mode, extend_seq_lens_cpu=lengths)
        output = adapter(torch.tensor(tokens, dtype=torch.long), None, batch)
        return output.next_token_logits.argmax(-1).tolist()

    first = enqueue()
    tokens = model.encode_attempt(first["id"], first["attempt"])
    assert model.decode_attempt(tokens + [0, 0]) == (first["id"], first["attempt"])
    assert forward([1], tokens, [len(tokens)]) == [0]
    assert forward([1]) == [0]
    second = enqueue()
    second_tokens = model.encode_attempt(second["id"], second["attempt"])
    assert forward([2], second_tokens, [len(second_tokens)]) == [0]
    assert forward([1, 2]) == [0, 0]
    assert store.health()["batching"]["max_jobs"] == 2
    # A retracted prefill must retain its original flow state rather than restart.
    first_identity = (first["id"], first["attempt"])
    before = adapter.states[first_identity].start
    assert forward([1], tokens + [0, 0], [len(tokens) + 2]) == [0]
    assert adapter.states[first_identity].start == before
    store.cancel(first["id"])
    assert forward([1, 2]) == [1, 0]
    for _ in range(12):
        if forward([2]) == [1]:
            break
    assert store.get(second["id"])["state"] == "succeeded"
    third = enqueue()
    third_tokens = model.encode_attempt(third["id"], third["attempt"])
    assert forward([1], third_tokens, [len(third_tokens)]) == [0]
    assert adapter.slots[1] == (third["id"], third["attempt"])


def test_sglang_microsteps_cross_windows_and_cancel_at_next_step(config, monkeypatch):
    torch = pytest.importorskip("torch")
    import sys
    from types import SimpleNamespace

    from streaming_app.sglang_model import model

    config = replace(config, solver_steps_per_decode=4)
    make_graphs(config)
    store = JobStore(config)
    runtime = OnnxRuntime(config, store, provider="CPUExecutionProvider", tokenizer=lambda _: np.arange(9))
    monkeypatch.setattr(model.Config, "from_env", lambda: config)
    monkeypatch.setattr(model, "OnnxRuntime", lambda *args, **kwargs: runtime)
    monkeypatch.setitem(
        sys.modules, "sglang.srt.layers.logits_processor", SimpleNamespace(LogitsProcessorOutput=SimpleNamespace)
    )
    adapter = model.MoMoVoiceOnnxForCausalLM(SimpleNamespace(vocab_size=258))

    def forward(tokens=None):
        extend = tokens is not None
        batch = SimpleNamespace(
            req_pool_indices=torch.tensor([0]),
            forward_mode=SimpleNamespace(is_extend=lambda: extend, is_decode=lambda: not extend),
            extend_seq_lens_cpu=[len(tokens)] if extend else None,
        )
        return adapter(torch.tensor(tokens or [], dtype=torch.long), None, batch).next_token_logits.argmax(-1).item()

    job = store.submit(request(config, steps=5))
    assert forward(model.encode_attempt(job["id"], job["attempt"])) == 0
    identity = (job["id"], job["attempt"])
    assert forward() == 0
    assert adapter.states[identity].step_index == 4
    assert forward() == 0
    assert adapter.states[identity].index == 1
    assert adapter.states[identity].step_index == 3
    assert forward() == 0
    assert forward() == 1
    assert store.get(job["id"])["state"] == "succeeded"
    assert store.health()["batching"]["job_steps"] == 15
    cancelled = store.submit(request(config, steps=5))
    assert forward(model.encode_attempt(cancelled["id"], cancelled["attempt"])) == 0
    store.cancel(cancelled["id"])
    assert forward() == 1
    assert not store.read_chunks(cancelled["id"])
