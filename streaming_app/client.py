"""Submit jobs, poll by ID and download WAVs; optionally qualify live GPU batching."""

import argparse
import asyncio
import io
import json
import os
import time
import wave
from pathlib import Path

import grpc

from streaming_app.proto import synthesis_pb2 as pb
from streaming_app.proto import synthesis_pb2_grpc as rpc


async def run(args):
    key = os.getenv("MOMOVOICE_API_KEY", "")
    metadata = (("authorization", "Bearer " + key),) if key else ()
    ca = os.getenv("MOMOVOICE_GRPC_CA")
    channel = (
        grpc.aio.secure_channel(args.target, grpc.ssl_channel_credentials(Path(ca).read_bytes()))
        if ca
        else grpc.aio.insecure_channel(args.target)
    )
    async with channel:
        stub = rpc.SynthesisServiceStub(channel)
        info = json.loads((await stub.GetInfo(pb.Empty(), metadata=metadata, timeout=10)).json)
        if not info["ready"]:
            raise RuntimeError("Inference worker is not ready")
        source = {"ref_audio": args.ref_audio.read_bytes()} if args.ref_audio else {"voice": args.voice}
        before = info["batching"]["multi_job_batches"]
        jobs = await asyncio.gather(
            *[
                stub.SubmitJob(
                    pb.SubmitJobRequest(text=args.text, steps=args.steps, streaming=args.streaming, **source),
                    metadata=metadata,
                    timeout=10,
                )
                for _ in range(args.concurrency)
            ]
        )
        print("Submitted job IDs:", ", ".join(job.job_id for job in jobs))
        deadline = time.monotonic() + args.timeout

        async def retrieve(job):
            request = pb.JobRequest(job_id=job.job_id)
            while True:
                status = await stub.GetJob(request, metadata=metadata, timeout=10)
                if status.status == "succeeded":
                    break
                if status.status in ("failed", "cancelled"):
                    raise RuntimeError(f"Job {job.job_id}: {status.status}: {status.error}")
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Polling timed out; job {job.job_id} remains available")
                await asyncio.sleep(0.1)
            data = bytearray()
            async for block in stub.GetResult(request, metadata=metadata, timeout=30):
                data.extend(block.data)
            with wave.open(io.BytesIO(data), "rb") as handle:
                if handle.getnframes() != status.samples:
                    raise RuntimeError("Result length does not match job status")
            args.output.mkdir(parents=True, exist_ok=True)
            path = args.output / f"{job.job_id}.wav"
            path.write_bytes(data)
            print(f"Completed {job.job_id}: {status.chunks} chunks, RTF {status.rtf:.4f}, {path}")

        await asyncio.gather(*(retrieve(job) for job in jobs))
        after = json.loads((await stub.GetInfo(pb.Empty(), metadata=metadata, timeout=10)).json)["batching"]
        print("Batching:", after)
        if args.verify_batching and after["multi_job_batches"] <= before:
            raise RuntimeError("No multi-job inference batch observed; use longer text and concurrency >= 2")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", default="localhost:50051")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--voice", default="narrator")
    source.add_argument("--ref-audio", type=Path, help="Extract speaker and style from this WAV, FLAC or MP3 clip")
    parser.add_argument(
        "--streaming",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Generate in windows (default) or synthesize the entire utterance with --no-streaming",
    )
    parser.add_argument("--text", default="Xin chào. Đây là dịch vụ tổng hợp giọng nói MoMoVoice. " * 5)
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--output", type=Path, default=Path("outputs/service"))
    parser.add_argument("--verify-batching", action="store_true")
    args = parser.parse_args()
    if args.concurrency < 1:
        parser.error("--concurrency must be positive")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
