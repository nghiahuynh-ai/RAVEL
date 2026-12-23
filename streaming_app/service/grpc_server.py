"""Async gRPC transport, health/reflection, authentication and job maintenance."""

import argparse
import asyncio
import hmac
import json
import logging
import signal

import grpc
from grpc_health.v1 import health_pb2, health_pb2_grpc
from grpc_health.v1._async import HealthServicer
from grpc_reflection.v1alpha import reflection

from streaming_app.proto import synthesis_pb2 as pb
from streaming_app.proto import synthesis_pb2_grpc as rpc
from streaming_app.service.api import Service, public_job
from streaming_app.service.config import MAX_CHUNK_REPLY_BYTES, MAX_REFERENCE_BYTES, MAX_REQUEST_BYTES, Config
from streaming_app.service.store import TERMINAL, Conflict, WorkerUnavailable

LOG = logging.getLogger(__name__)
SERVICE_NAME = "momovoice.v1.SynthesisService"


class SynthesisService(rpc.SynthesisServiceServicer):
    def __init__(self, service):
        self.service = service

    async def authorize(self, context):
        key = self.service.config.api_key
        supplied = dict(context.invocation_metadata()).get("authorization", "")
        if key and not hmac.compare_digest(supplied, "Bearer " + key):
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "Valid bearer token required")

    async def call(self, context, function, *args):
        await self.authorize(context)
        try:
            return await asyncio.to_thread(function, *args)
        except KeyError:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Job not found or expired")
        except (ValueError, TypeError) as error:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))
        except WorkerUnavailable as error:
            await context.abort(grpc.StatusCode.UNAVAILABLE, str(error))
        except Conflict as error:
            await context.abort(grpc.StatusCode.ALREADY_EXISTS, str(error))
        except Exception:
            LOG.exception("Service operation failed")
            await context.abort(grpc.StatusCode.INTERNAL, "Service operation failed")

    async def SubmitJob(self, request, context):
        if request.ByteSize() - len(request.ref_audio) > MAX_REQUEST_BYTES:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "Synthesis metadata exceeds 64 KiB")
        payload = {field.name: value for field, value in request.ListFields() if field.name != "idempotency_key"}
        job = await self.call(context, self.service.submit, payload, request.idempotency_key or None)
        return pb.Job(**public_job(job))

    async def GetJob(self, request, context):
        return pb.Job(**public_job(await self.call(context, self.service.store.get, request.job_id)))

    async def CancelJob(self, request, context):
        return pb.Job(**public_job(await self.call(context, self.service.cancel, request.job_id)))

    async def GetResult(self, request, context):
        job = await self.call(context, self.service.store.get, request.job_id)
        if job["state"] != "succeeded":
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, f"Job is {job['state']}")
        path = self.service.store.root / job["result_path"]
        try:
            with path.open("rb") as handle:
                while data := await asyncio.to_thread(handle.read, 65536):
                    yield pb.AudioBlock(
                        data=data,
                        content_type="audio/wav",
                        sample_rate=self.service.manifest["sample_rate"],
                    )
        except FileNotFoundError:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Result expired")

    async def GetChunks(self, request, context):
        if request.after_index < 0:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "after_index must be non-negative")
        job, chunks = await self.call(context, self.service.store.chunk_snapshot, request.job_id, request.after_index)
        return self.chunks_reply(job, chunks)

    @staticmethod
    def chunks_reply(job, chunks):
        return pb.ChunksReply(
            job=pb.Job(**public_job(job)),
            chunks=[pb.Chunk(header_json=json.dumps(header), pcm_f32le=pcm) for header, pcm in chunks],
        )

    async def StreamChunks(self, request, context):
        if request.after_index < 0:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, "after_index must be non-negative")
        await self.authorize(context)
        index, previous = request.after_index, None
        while True:
            job, chunks = await self.call(context, self.service.store.chunk_snapshot, request.job_id, index)
            if chunks or job["state"] != previous:
                yield self.chunks_reply(job, chunks)
                previous = job["state"]
            if chunks:
                index = chunks[-1][0]["index"] + 1
                # Drain backlog immediately, including terminal jobs with more
                # than one bounded reply of audio still to deliver.
                if index < job["chunks"]:
                    continue
            if job["state"] in TERMINAL and index >= job["chunks"]:
                return
            await asyncio.sleep(0.01)

    async def GetInfo(self, request, context):
        return pb.InfoReply(json=json.dumps(await self.call(context, self.service.info)))


async def create_server(service, address):
    server = grpc.aio.server(
        options=[
            ("grpc.max_receive_message_length", MAX_REFERENCE_BYTES + MAX_REQUEST_BYTES),
            ("grpc.max_send_message_length", MAX_CHUNK_REPLY_BYTES),
        ]
    )
    rpc.add_SynthesisServiceServicer_to_server(SynthesisService(service), server)
    health = HealthServicer()
    health_pb2_grpc.add_HealthServicer_to_server(health, server)
    reflection.enable_server_reflection(
        (
            SERVICE_NAME,
            health_pb2.DESCRIPTOR.services_by_name["Health"].full_name,
            reflection.SERVICE_NAME,
        ),
        server,
    )
    # Terminate TLS at an ingress, or provide the optional native TLS certificates.
    import os
    from pathlib import Path

    cert, key = os.getenv("MOMOVOICE_TLS_CERT"), os.getenv("MOMOVOICE_TLS_KEY")
    if bool(cert) != bool(key):
        raise ValueError("Set both MOMOVOICE_TLS_CERT and MOMOVOICE_TLS_KEY")
    if cert:
        port = server.add_secure_port(
            address,
            grpc.ssl_server_credentials([(Path(key).read_bytes(), Path(cert).read_bytes())]),
        )
    else:
        port = server.add_insecure_port(address)
    if not port:
        raise RuntimeError(f"Could not bind {address}")
    await server.start()
    return server, health, port


async def serve(address):
    service = Service(Config.from_env())
    server, health, _ = await create_server(service, address)
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stopped.set)
    LOG.info("gRPC listening on %s", address)
    try:
        while not stopped.is_set():
            await asyncio.to_thread(service.store.maintenance)
            ready = (await asyncio.to_thread(service.store.health))["ready"]
            status = health_pb2.HealthCheckResponse.SERVING if ready else health_pb2.HealthCheckResponse.NOT_SERVING
            await health.set(SERVICE_NAME, status)
            await health.set("", status)
            try:
                await asyncio.wait_for(stopped.wait(), timeout=1)
            except asyncio.TimeoutError:
                pass
    finally:
        await health.enter_graceful_shutdown()
        await server.stop(10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--listen", default="127.0.0.1:50051")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    asyncio.run(serve(args.listen))


if __name__ == "__main__":
    main()
