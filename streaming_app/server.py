"""HTTP/WebSocket gateway. Run: python -m streaming_app.server --grpc-target localhost:50051."""

import argparse
import asyncio
import base64
import hashlib
import hmac
import json
import os
import re
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import anyio
import grpc
import uvicorn
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import (
    FileResponse,
    HTMLResponse,
    JSONResponse,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
from google.protobuf.json_format import MessageToDict

APP_ROOT = Path(__file__).resolve().parent
if str(APP_ROOT.parent) not in sys.path:
    sys.path.insert(0, str(APP_ROOT.parent))

from streaming_app.proto import synthesis_pb2 as pb
from streaming_app.proto import synthesis_pb2_grpc as rpc
from streaming_app.service.config import MAX_CHUNK_REPLY_BYTES, MAX_REFERENCE_BYTES, MAX_REQUEST_BYTES

HTTP_CODES = {
    grpc.StatusCode.NOT_FOUND: 404,
    grpc.StatusCode.INVALID_ARGUMENT: 422,
    grpc.StatusCode.RESOURCE_EXHAUSTED: 429,
    grpc.StatusCode.ALREADY_EXISTS: 409,
    grpc.StatusCode.FAILED_PRECONDITION: 409,
    grpc.StatusCode.UNAUTHENTICATED: 401,
    grpc.StatusCode.UNAVAILABLE: 503,
    grpc.StatusCode.DEADLINE_EXCEEDED: 504,
}


def json_job(job):
    data = MessageToDict(job, preserving_proto_field_name=True, always_print_fields_with_no_presence=True)
    data["request"] = json.loads(data.pop("request_json"))
    for name in ("samples", "total_samples"):
        data[name] = int(data[name])
    return data


def submit_message(payload, key=""):
    if not isinstance(payload, dict):
        raise TypeError("Request must be an object")
    allowed = {field.name for field in pb.SubmitJobRequest.DESCRIPTOR.fields} - {"idempotency_key"}
    if set(payload) - allowed:
        raise ValueError("Unknown synthesis request fields")
    for name, value in payload.items():
        if name in ("text", "voice"):
            valid = isinstance(value, str)
        elif name == "ref_audio":
            valid = isinstance(value, bytes) and 0 < len(value) <= MAX_REFERENCE_BYTES
        elif name in ("normalize", "streaming"):
            valid = isinstance(value, bool)
        else:
            valid = not isinstance(value, bool) and isinstance(value, (int, float))
        if not valid:
            raise ValueError(f"Invalid {name}")
    return pb.SubmitJobRequest(**payload, idempotency_key=key)


async def browser_submission(websocket):
    # Keep the metadata limit independent of the optional binary frame. Drop the
    # file and metadata buffers as soon as the gateway submits the job.
    async def receive(field):
        try:
            frame = await asyncio.wait_for(websocket.receive(), timeout=30)
        except asyncio.TimeoutError as error:
            raise ValueError("Timed out waiting for synthesis input") from error
        if frame["type"] == "websocket.disconnect":
            raise WebSocketDisconnect()
        if frame.get(field) is None:
            raise ValueError("Expected JSON metadata" if field == "text" else "Expected a binary reference clip")
        return frame[field]

    raw = await receive("text")
    if len(raw.encode()) > MAX_REQUEST_BYTES:
        raise ValueError("Synthesis metadata exceeds 64 KiB")
    payload = json.loads(raw)
    if isinstance(payload, dict) and payload.get("ref_audio") is True:
        if payload.get("voice"):
            raise ValueError("Choose either a preset voice or reference audio")
        payload["ref_audio"] = await receive("bytes")
    return submit_message(payload)


def build_app(target="localhost:50051", *, voices_dir=APP_ROOT / "voices", api_key="", stub=None):
    metadata = (("authorization", "Bearer " + api_key),) if api_key else ()

    @asynccontextmanager
    async def lifespan(app):
        channel = None
        if stub is None:
            ca = os.getenv("MOMOVOICE_GRPC_CA")
            options = [("grpc.max_receive_message_length", MAX_CHUNK_REPLY_BYTES)]
            channel = (
                grpc.aio.secure_channel(target, grpc.ssl_channel_credentials(Path(ca).read_bytes()), options=options)
                if ca
                else grpc.aio.insecure_channel(target, options=options)
            )
            app.state.stub = rpc.SynthesisServiceStub(channel)
        else:
            app.state.stub = stub
        try:
            yield
        finally:
            if channel:
                await channel.close()

    app = FastAPI(title="MoMoVoice Job Gateway", version="1.0.0", lifespan=lifespan)
    app.mount("/static", StaticFiles(directory=APP_ROOT / "static"), name="static")

    @app.middleware("http")
    async def revalidate_frontend(request, call_next):
        response = await call_next(request)
        # Without this, browsers heuristically cache style.css/app.js and pair a
        # new index.html with stale assets. ETags keep revalidation to a 304.
        if request.url.path == "/" or request.url.path.startswith("/static/"):
            response.headers.setdefault("Cache-Control", "no-cache")
        return response

    voices = {v["id"]: v for v in json.loads((voices_dir / "voices.json").read_text(encoding="utf-8"))}

    async def call(method, request):
        try:
            return await getattr(app.state.stub, method)(request, metadata=metadata, timeout=10)
        except grpc.aio.AioRpcError as error:
            raise HTTPException(HTTP_CODES.get(error.code(), 500), error.details()) from error

    def authorize(request):
        if api_key and not hmac.compare_digest(request.headers.get("authorization", ""), "Bearer " + api_key):
            raise HTTPException(401, "Valid bearer token required")

    def asset_url(match):
        name = match[1]
        digest = hashlib.sha256((APP_ROOT / "static" / name).read_bytes()).hexdigest()[:12]
        return f'static/{name}?v={digest}"'

    @app.get("/")
    async def index():
        # Stamp asset URLs with their content hash so a new page never runs
        # against a browser's stale copy of style.css or app.js.
        html = (APP_ROOT / "static" / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(re.sub(r'static/([\w.-]+\.(?:css|js))(?:\?v=[\w-]*)?"', asset_url, html))

    @app.get("/api/info")
    async def info():
        return json.loads((await call("GetInfo", pb.Empty())).json)

    @app.get("/health/live")
    async def live():
        return {"status": "ok"}

    @app.get("/health/ready")
    async def ready():
        data = await info()
        return JSONResponse({"ready": data["ready"]}, status_code=200 if data["ready"] else 503)

    @app.get("/voices/{voice_id}.flac")
    async def voice_audio(voice_id: str):
        if voice_id not in voices:
            raise HTTPException(404, "Unknown voice")
        return FileResponse(voices_dir / f"{voice_id}.wavs.flac", media_type="audio/flac")

    @app.post("/api/jobs", status_code=202)
    async def submit(request: Request):
        authorize(request)
        try:
            body = bytearray()
            async for chunk in request.stream():
                body.extend(chunk)
                if len(body) > MAX_REQUEST_BYTES + 4 * ((MAX_REFERENCE_BYTES + 2) // 3):
                    raise HTTPException(413, "Synthesis request exceeds the upload limit")
            payload = json.loads(body)
            if isinstance(payload, dict) and "ref_audio" in payload:
                encoded = payload["ref_audio"]
                if not isinstance(encoded, str):
                    raise ValueError("ref_audio must be base64-encoded audio")
                if len(body) - len(encoded) > MAX_REQUEST_BYTES:
                    raise HTTPException(413, "Synthesis metadata exceeds 64 KiB")
                payload["ref_audio"] = base64.b64decode(encoded, validate=True)
            elif len(body) > MAX_REQUEST_BYTES:
                raise HTTPException(413, "Synthesis request exceeds 64 KiB")
            message = submit_message(payload, request.headers.get("idempotency-key", ""))
        except (TypeError, ValueError, OverflowError) as error:
            raise HTTPException(422, str(error)) from error
        job = await call("SubmitJob", message)
        return JSONResponse(
            json_job(job),
            status_code=202,
            headers={"Location": f"/api/jobs/{job.job_id}"},
        )

    @app.get("/api/jobs/{job_id}")
    async def get_job(job_id: str, request: Request):
        authorize(request)
        return json_job(await call("GetJob", pb.JobRequest(job_id=job_id)))

    @app.delete("/api/jobs/{job_id}")
    async def cancel_job(job_id: str, request: Request):
        authorize(request)
        return json_job(await call("CancelJob", pb.JobRequest(job_id=job_id)))

    @app.get("/api/jobs/{job_id}/result")
    async def result(job_id: str, request: Request):
        authorize(request)
        stream = app.state.stub.GetResult(pb.JobRequest(job_id=job_id), metadata=metadata, timeout=30)
        try:
            first = await stream.read()
        except grpc.aio.AioRpcError as error:
            raise HTTPException(HTTP_CODES.get(error.code(), 500), error.details()) from error

        async def blocks():
            try:
                if first is not grpc.aio.EOF:
                    yield first.data
                while (block := await stream.read()) is not grpc.aio.EOF:
                    yield block.data
            finally:
                stream.cancel()

        return StreamingResponse(
            blocks(),
            media_type="audio/wav",
            headers={
                "Content-Disposition": f'attachment; filename="{job_id}.wav"',
            },
        )

    @app.websocket("/ws")
    async def browser(websocket: WebSocket):
        origin = websocket.headers.get("origin")
        if origin and urlparse(origin).netloc != websocket.headers.get("host"):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        job_id, completed, receiver, stream, pending = None, False, None, None, None
        try:
            job = await call("SubmitJob", await browser_submission(websocket))
            job_id = job.job_id

            async def disconnected():
                while True:
                    if (await websocket.receive())["type"] == "websocket.disconnect":
                        return

            receiver = asyncio.create_task(disconnected())
            index, accepted = 0, False
            if job.status == "queued":
                await websocket.send_json({"type": "queued", "job_id": job_id})
            stream = app.state.stub.StreamChunks(pb.ChunksRequest(job_id=job_id), metadata=metadata)
            while not receiver.done():
                pending = asyncio.create_task(stream.read())
                done, _ = await asyncio.wait((pending, receiver), return_when=asyncio.FIRST_COMPLETED)
                if receiver in done:
                    break
                reply = pending.result()
                pending = None
                if reply is grpc.aio.EOF:
                    break
                job = reply.job
                if not accepted and job.status != "queued":
                    request = json.loads(job.request_json)
                    await websocket.send_json(
                        {
                            "type": "accepted",
                            "job_id": job_id,
                            "text": request["text"],
                            "voice": request["voice"],
                            "settings": {k: v for k, v in request.items() if k not in ("text", "voice", "normalize")},
                        }
                    )
                    accepted = True
                for chunk in reply.chunks:
                    await websocket.send_text(chunk.header_json)
                    await websocket.send_bytes(chunk.pcm_f32le)
                    index += 1
                if job.status in ("failed", "cancelled"):
                    await websocket.send_json(
                        {
                            "type": "error",
                            "message": job.error or "Generation cancelled",
                        }
                    )
                    completed = True
                    break
                if job.status == "succeeded" and index >= job.chunks:
                    await websocket.send_json(
                        {
                            "type": "done",
                            "chunks": job.chunks,
                            "samples": job.samples,
                            "elapsed_ms": job.elapsed_ms,
                            "rtf": job.rtf,
                        }
                    )
                    completed = True
                    break
        except (WebSocketDisconnect, RuntimeError):
            pass
        except (
            ValueError,
            TypeError,
            OverflowError,
            asyncio.TimeoutError,
            HTTPException,
            grpc.aio.AioRpcError,
        ) as error:
            try:
                detail = error.details() if isinstance(error, grpc.aio.AioRpcError) else getattr(error, "detail", error)
                await websocket.send_json({"type": "error", "message": str(detail)})
            except (WebSocketDisconnect, RuntimeError):
                pass
        finally:
            # ASGI teardown cancels the surrounding AnyIO scope. Shield the
            # durable cancellation and transport cleanup from that teardown.
            with anyio.CancelScope(shield=True):
                if stream:
                    stream.cancel()
                if pending:
                    pending.cancel()
                    await asyncio.gather(pending, return_exceptions=True)
                if receiver:
                    receiver.cancel()
                    await asyncio.gather(receiver, return_exceptions=True)
                if job_id and not completed:
                    try:
                        await call("CancelJob", pb.JobRequest(job_id=job_id))
                    except HTTPException:
                        pass
            try:
                await websocket.close()
            except (RuntimeError, WebSocketDisconnect):
                pass

    return app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--grpc-target", default=os.getenv("MOMOVOICE_GRPC_TARGET", "localhost:50051"))
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", default=7860, type=int)
    parser.add_argument(
        "--voices",
        default=Path(os.getenv("MOMOVOICE_VOICES_DIR", str(APP_ROOT / "voices"))),
        type=Path,
    )
    args = parser.parse_args()
    uvicorn.run(
        build_app(
            args.grpc_target,
            voices_dir=args.voices,
            api_key=os.getenv("MOMOVOICE_API_KEY", ""),
        ),
        host=args.host,
        port=args.port,
        ws_max_size=MAX_REFERENCE_BYTES,
        ws_per_message_deflate=False,
    )


if __name__ == "__main__":
    main()
