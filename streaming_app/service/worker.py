"""Accept direct job submissions; SGLang owns the waiting queue and batching."""

import argparse
import asyncio
import hmac
import importlib.metadata
import importlib.util
import logging
import math
import multiprocessing
import os
import shutil
import signal
import uuid
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import grpc

from momovoice.reference import ReferenceAudioError, encode_reference
from streaming_app.proto import synthesis_pb2 as pb
from streaming_app.proto import synthesis_pb2_grpc as rpc
from streaming_app.service.config import LIMITS, MAX_REFERENCE_SECONDS, Config
from streaming_app.service.store import JobStore

LOG = logging.getLogger(__name__)
SGLANG_VERSION = "0.5.9"


def configure_cuda_environment():
    # Synthesis uses ONNX, so the scheduler never needs DeepGEMM JIT.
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


class InferenceWorker(rpc.InferenceServiceServicer):
    def __init__(self, config, engine, max_steps):
        self.config, self.engine, self.max_steps = config, engine, max_steps
        self.store = JobStore(config)
        self.worker_id = uuid.uuid4().hex[:12]
        self.tasks = {}
        self.reference_pool = None
        self.reference_lock = asyncio.Lock()

    async def authorize(self, context):
        supplied = dict(context.invocation_metadata()).get("authorization", "")
        if self.config.api_key and not hmac.compare_digest(supplied, "Bearer " + self.config.api_key):
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "Valid bearer token required")

    async def SubmitAttempt(self, request, context):
        await self.authorize(context)
        try:
            # These short WAL reads do not compete with the API's executor,
            # whose threads may all be waiting for this RPC to acknowledge.
            job = self.store.get(request.job_id)
        except KeyError:
            await context.abort(grpc.StatusCode.NOT_FOUND, "Job not found or expired")
        if job["attempt"] != request.attempt or job["worker_id"] != self.worker_id:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "Attempt belongs to another worker")
        identity = (job["id"], job["attempt"])
        if self.store.active(*identity) and identity not in self.tasks:
            # Presets enter SGLang immediately. Uploaded clips first need both
            # conditioning vectors, with their lease renewed like any other job.
            task = asyncio.create_task(self.execute(job))
            self.tasks[identity] = task
            task.add_done_callback(lambda done: self.tasks.pop(identity, None))
            await asyncio.sleep(0)
        return pb.Empty()

    async def CancelAttempt(self, request, context):
        await self.authorize(context)
        identity = (request.job_id, request.attempt)
        if identity in self.tasks and not self.store.active(*identity):
            self.abort(request.attempt)
        return pb.Empty()

    def abort(self, attempt):
        # SGLang 0.5.9 exposes cancellation on its tokenizer manager. This
        # removes waiting requests as well as currently decoding requests.
        self.engine.tokenizer_manager.abort_request(attempt)

    async def prepare_reference(self, job_id, attempt):
        # Spawn lazily and isolate the speaker recipe's patched Transformers from
        # SGLang. Only one clip at a time is read into memory per worker.
        async with self.reference_lock:
            if not self.store.active(job_id, attempt):
                return False
            data = await asyncio.to_thread(self.store.reference_audio, job_id, attempt)
            if data is None:
                return False
            if self.reference_pool is None:
                self.reference_pool = ProcessPoolExecutor(
                    max_workers=1, mp_context=multiprocessing.get_context("spawn")
                )
            try:
                speaker, style = await asyncio.get_running_loop().run_in_executor(
                    self.reference_pool, encode_reference, data, self.config, MAX_REFERENCE_SECONDS
                )
            except BrokenProcessPool:
                self.reference_pool.shutdown(wait=False)
                self.reference_pool = None
                raise
            return await asyncio.to_thread(
                self.store.save_reference_vectors, job_id, attempt, speaker.tobytes(), style.tobytes()
            )

    async def execute(self, job):
        from streaming_app.sglang_model.model import encode_attempt

        identity = (job["id"], job["attempt"])
        try:
            if job["request"]["voice"] is None:
                try:
                    if not await self.prepare_reference(*identity):
                        return
                except ReferenceAudioError as error:
                    self.store.finish(*identity, error=str(error))
                    return
                except Exception:
                    LOG.exception("Reference encoding failed for job %s", job["id"])
                    self.store.finish(*identity, error="Could not extract speaker and style. Check worker logs.")
                    return
            await self.engine.async_generate(
                input_ids=encode_attempt(*identity),
                rid=job["attempt"],
                sampling_params={"temperature": 0, "max_new_tokens": self.max_steps, "stop_token_ids": [1]},
            )
            if self.store.active(*identity):
                self.store.finish(
                    *identity,
                    error="Serving engine ended before publishing a complete result",
                )
        except asyncio.CancelledError:
            self.abort(job["attempt"])
            self.store.finish(*identity, error="Inference worker shut down")
            raise
        except Exception:
            if self.store.active(*identity):
                LOG.exception("SGLang failed for job %s", job["id"])
                self.abort(job["attempt"])
                self.store.finish(*identity, error="Serving engine failed; check worker logs")

    async def maintain(self, stopped, endpoint):
        while not stopped.is_set():
            heartbeat = asyncio.create_task(asyncio.to_thread(self.store.worker_heartbeat, self.worker_id, endpoint))
            try:
                await asyncio.shield(heartbeat)
            except asyncio.CancelledError:
                # A cancelled to_thread await does not stop its SQLite write.
                # Drain it before shutdown removes the readiness record.
                await heartbeat
                raise
            await asyncio.to_thread(self.store.maintenance)
            identities = list(self.tasks)
            live = await asyncio.to_thread(self.store.heartbeat_attempts, identities)
            for identity in identities:
                if identity not in live:
                    self.abort(identity[1])
            try:
                await asyncio.wait_for(stopped.wait(), timeout=min(1, self.config.lease_seconds / 3))
            except asyncio.TimeoutError:
                pass


async def run_worker(config, engine, max_steps, stopped):
    worker = InferenceWorker(config, engine, max_steps)
    # The shared local data directory also carries private API-to-worker RPCs,
    # including between the API and worker containers. No extra port is needed.
    socket_path = worker.store.root / f"w-{worker.worker_id}.sock"
    endpoint = "unix:" + str(socket_path)
    server = grpc.aio.server(options=[("grpc.max_receive_message_length", 65536)])
    rpc.add_InferenceServiceServicer_to_server(worker, server)
    if not server.add_insecure_port(endpoint):
        raise RuntimeError(f"Could not bind worker socket {socket_path}")
    await server.start()
    maintenance = asyncio.create_task(worker.maintain(stopped, endpoint))
    stop = asyncio.create_task(stopped.wait())
    try:
        await asyncio.wait((stop, maintenance), return_when=asyncio.FIRST_COMPLETED)
        if maintenance.done() and not stopped.is_set():
            maintenance.result()
            raise RuntimeError("Worker maintenance stopped unexpectedly")
    finally:
        await server.stop(0)
        tasks = list(worker.tasks.values())
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        if worker.reference_pool is not None:
            worker.reference_pool.shutdown(wait=False, cancel_futures=True)
        maintenance.cancel()
        await asyncio.gather(maintenance, return_exceptions=True)
        stop.cancel()
        await asyncio.gather(stop, return_exceptions=True)
        with worker.store.connection(write=True) as db:
            db.execute("DELETE FROM workers WHERE id=?", (worker.worker_id,))
        socket_path.unlink(missing_ok=True)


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
