"""Run one SGLang engine per GPU and dispatch leased jobs concurrently."""

import argparse
import asyncio
import importlib.metadata
import importlib.util
import logging
import math
import os
import shutil
import signal
import time
import uuid
from pathlib import Path

from streaming_app.service.config import LIMITS, Config
from streaming_app.service.store import JobStore

LOG = logging.getLogger(__name__)
SGLANG_VERSION = "0.5.9"


def configure_cuda_environment():
    # All learned inference is ONNX; the scheduler never needs DeepGEMM JIT.
    os.environ["SGLANG_ENABLE_JIT_DEEPGEMM"] = "0"
    if os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH"):
        return
    if shutil.which("nvcc") or Path("/usr/local/cuda").exists():
        return
    # SGLang 0.5.9 imports its bundled DeepGEMM before checking the flag above.
    # Its import-time initialization requires a CUDA root even with JIT off.
    # Use the real wheel's headers/runtime; no compiler is used by this adapter.
    try:
        runtime = importlib.util.find_spec("nvidia.cuda_runtime")
    except ModuleNotFoundError:
        runtime = None
    if runtime is not None:
        for location in runtime.submodule_search_locations or ():
            root = Path(location)
            if (root / "include" / "cuda.h").is_file() and (root / "lib" / "libcudart.so.12").is_file():
                os.environ["CUDA_HOME"] = str(root)
                return


def build_engine(config):
    if importlib.metadata.version("sglang") != SGLANG_VERSION:
        raise RuntimeError(f"This adapter requires sglang=={SGLANG_VERSION}; install requirements-worker.txt")
    configure_cuda_environment()
    os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "streaming_app.sglang_model"
    # Ensure children see the same absolute model and data directories.
    for name in ("data_dir", "model_dir", "voices_dir"):
        os.environ["MOMOVOICE_" + name.upper()] = str(getattr(config, name).resolve())
    from sglang import Engine

    manifest = config.manifest()
    frames = math.ceil(config.max_audio_seconds * manifest["sample_rate"] / manifest["hop_length"])
    min_chunk = max(1, round(LIMITS["chunk"][0] * manifest["sample_rate"] / manifest["hop_length"]))
    max_steps = math.ceil(frames / min_chunk) * LIMITS["steps"][1] + 2
    context = max_steps + 256
    return (
        Engine(
            model_path=str(config.model_dir.resolve()),
            skip_tokenizer_init=True,
            # This disables HF weight discovery only. The adapter has no PyTorch
            # parameters to randomize; all real weights are loaded from ONNX files.
            load_format="dummy",
            dtype="float32",
            tp_size=1,
            context_length=context,
            max_running_requests=config.max_running,
            max_total_tokens=context * config.max_running,
            mem_fraction_static=0.8,
            attention_backend="triton",
            sampling_backend="pytorch",
            disable_cuda_graph=True,
            disable_overlap_schedule=True,
            disable_radix_cache=True,
            chunked_prefill_size=-1,
            enable_mixed_chunk=False,
            log_level="info",
        ),
        max_steps,
    )


async def run_worker(config, engine, max_steps, stopped):
    from streaming_app.sglang_model.model import encode_attempt

    store = JobStore(config)
    worker_id = str(uuid.uuid4())
    tasks = set()
    claimed = {}

    async def execute(job):
        identity = (job["id"], job["attempt"])
        claimed[identity] = job
        try:
            # Native SGLang scheduling admits new prefills between decode steps.
            await asyncio.wait_for(
                engine.async_generate(
                    input_ids=encode_attempt(*identity),
                    rid=job["attempt"],
                    sampling_params={
                        "temperature": 0,
                        "max_new_tokens": max_steps,
                        "stop_token_ids": [1],
                    },
                ),
                timeout=max(0.1, job["deadline"] - time.time()),
            )
            if store.active(*identity):
                store.finish(
                    *identity,
                    error="Serving engine ended before publishing a complete result",
                )
        except asyncio.CancelledError:
            store.finish(*identity, error="Inference worker shut down")
            raise
        except Exception:
            LOG.exception("SGLang failed for job %s", job["id"])
            store.finish(*identity, error="Serving engine failed; check worker logs")
        finally:
            claimed.pop(identity, None)

    async def maintain():
        while not stopped.is_set():
            heartbeat = asyncio.create_task(asyncio.to_thread(store.worker_heartbeat, worker_id))
            try:
                await asyncio.shield(heartbeat)
            except asyncio.CancelledError:
                # A cancelled to_thread await does not stop its SQLite write.
                # Drain it before shutdown removes the readiness record.
                await heartbeat
                raise
            await asyncio.to_thread(store.maintenance)
            for identity in list(claimed):
                await asyncio.to_thread(store.heartbeat, *identity)
            try:
                await asyncio.wait_for(stopped.wait(), timeout=min(1, config.lease_seconds / 3))
            except asyncio.TimeoutError:
                pass

    maintenance = asyncio.create_task(maintain())
    try:
        while not stopped.is_set():
            if maintenance.done():
                maintenance.result()
                raise RuntimeError("Worker maintenance stopped unexpectedly")
            if len(tasks) < config.max_running:
                job = await asyncio.to_thread(store.claim)
                if job:
                    task = asyncio.create_task(execute(job))
                    tasks.add(task)
                    task.add_done_callback(tasks.discard)
                    continue
            try:
                await asyncio.wait_for(stopped.wait(), timeout=0.02)
            except asyncio.TimeoutError:
                pass
    finally:
        for task in list(tasks):
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        maintenance.cancel()
        await asyncio.gather(maintenance, return_exceptions=True)
        with store.connection(write=True) as db:
            db.execute("DELETE FROM workers WHERE id=?", (worker_id,))


async def serve(config, engine, max_steps):
    stopped = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stopped.set)
    await run_worker(config, engine, max_steps, stopped)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    config = Config.from_env()
    engine, max_steps = build_engine(config)
    try:
        # SGLang installs its event loop policy; construct its engine before asyncio.run.
        asyncio.run(serve(config, engine, max_steps))
    finally:
        engine.shutdown()


if __name__ == "__main__":
    main()
