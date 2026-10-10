"""Measure actual browser chunk latency through the HTTP/WebSocket gateway."""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path


async def measure(url, payload):
    from websockets.asyncio.client import connect

    started = time.perf_counter()
    headers, arrivals, first = [], [], None
    async with connect(url, compression=None, max_size=8 * 1024 * 1024) as websocket:
        await websocket.send(json.dumps(payload, ensure_ascii=False))
        while True:
            message = await websocket.recv()
            if isinstance(message, bytes):
                if not headers or len(message) != headers[-1]["samples"] * 4:
                    raise RuntimeError("Invalid chunk PCM length")
                now = (time.perf_counter() - started) * 1000
                arrivals.append(now)
                if first is None and message:
                    first = now
                continue
            message = json.loads(message)
            if message["type"] == "chunk":
                if message["index"] != len(headers):
                    raise RuntimeError("Out-of-order audio chunk")
                headers.append(message)
            elif message["type"] == "error":
                raise RuntimeError(message["message"])
            elif message["type"] == "done":
                if len(arrivals) != message["chunks"] or sum(h["samples"] for h in headers) != message["samples"]:
                    raise RuntimeError("Incomplete audio stream")
                return {
                    "first_chunk_ms": first,
                    "total_ms": (time.perf_counter() - started) * 1000,
                    "rtf": message["rtf"],
                    "chunks": len(headers),
                    "samples": message["samples"],
                    "arrival_ms": arrivals,
                    "generation_ms": [h["gen_ms"] for h in headers],
                    "chunk_ms": [h["step_ms"] for h in headers],
                }


async def run(args):
    payload = {"text": args.text, "voice": args.voice, "steps": args.steps}
    warmup = []
    for _ in range(args.warmup):
        warmup.extend(await asyncio.gather(*(measure(args.url, payload) for _ in range(args.concurrency))))
    trials = []
    for _ in range(args.runs):
        trials.extend(await asyncio.gather(*(measure(args.url, payload) for _ in range(args.concurrency))))
    result = {
        "url": args.url,
        "request": payload,
        "concurrency": args.concurrency,
        "warmup": warmup,
        "trials": trials,
        "median_first_chunk_ms": statistics.median(t["first_chunk_ms"] for t in trials),
        "median_total_ms": statistics.median(t["total_ms"] for t in trials),
        "median_rtf": statistics.median(t["rtf"] for t in trials),
        "median_chunk_ms": statistics.median(ms for t in trials for ms in t["chunk_ms"]),
    }
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k not in ("warmup", "trials")}, indent=2, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="ws://127.0.0.1:7860/ws")
    parser.add_argument("--text", default="Xin chào, đây là thử nghiệm tốc độ tạo giọng nói trực tuyến.")
    parser.add_argument("--voice", default="narrator")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--concurrency", type=int, default=1)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.runs < 1 or args.concurrency < 1 or args.warmup < 0:
        parser.error("runs/concurrency must be positive; warmup must be non-negative")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
