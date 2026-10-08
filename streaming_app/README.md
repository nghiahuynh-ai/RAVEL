# MoMoVoice streaming_app

Asynchronous, job-based synthesis with **ONNX models**, **gRPC**, a durable queue,
and a custom **SGLang continuous-batching adapter**. The browser assets in
`static/` are unchanged. `server.py` is a lightweight compatibility gateway.

```mermaid
flowchart LR
    Clients[gRPC clients] --> API[gRPC job API]
    Browser[Existing frontend] --> Gateway[HTTP / WebSocket gateway]
    Gateway --> API
    API --> Queue[(SQLite WAL queue and job status)]
    Worker[SGLang worker] --> Queue
    Worker --> Scheduler[SGLang continuous scheduler]
    Scheduler --> ONNX[ONNX frontend / velocity / Vocos]
    ONNX --> Results[(Persisted chunks and WAV results)]
    Results --> API
```

Submission returns a job ID without waiting for inference. Clients call
`GetJob` and `GetResult` separately. An API client's disconnection does not
cancel its job. The old browser's **Stop** button still cancels its browser job.

## Run locally

Use Python 3.12. Run these commands from the repository root. The GPU worker
needs Linux x86_64, an NVIDIA GPU, and a driver compatible with CUDA 12.9. Keep the
serving environment separate from the training environment: SGLang pins its own
PyTorch version. SGLang is pinned to **0.5.9**; the adapter uses its external-model
registry and prefill/decode interfaces.

### Deploy with Make

After exporting the model and activating the Python 3.12 serving environment,
start the gRPC API, GPU worker and browser gateway with one command:

```bash
conda activate serve
make optimize  # Once per exported bundle, on the target GPU
make deploy
```

`make deploy` starts the services in the background and waits up to 180 seconds
for `/health/ready`. The browser opens at `http://127.0.0.1:7860/`; gRPC listens
on `127.0.0.1:50051`. GPU 0 is selected by default. Repeating the command keeps
healthy managed processes running. Startup failure stops only processes started
by that invocation. Logs and process records are under `streaming_app/run/`.

```bash
make status
make logs          # Ctrl-C exits log viewing; services continue running
make smoke         # Synthesize "Xin chào!" through gRPC
make restart
make stop          # Keeps ONNX models, jobs, results and logs
make help
```

To override the interpreter, GPU or ports:

```bash
make deploy PYTHON=/path/to/serve/bin/python GPU=0 HTTP_PORT=7861 GRPC_PORT=50052
```

Use the same overrides for subsequent commands, including `restart`, `status`
and `smoke`. `RUN_DIR`, `MOMOVOICE_DATA_DIR`, `MOMOVOICE_MODEL_DIR` and
`MOMOVOICE_VOICES_DIR` are also configurable. Existing `MOMOVOICE_*` environment
settings, including the API key, are passed to all three services. Stop any
manually launched processes using the selected ports before `make deploy`;
`make stop` only signals processes recorded by this manager. Configuration
changes to a running managed stack require `make restart`.

For a fresh machine, create a separate Python 3.12 environment and run
`make setup` to install the system libraries and pinned serving dependencies.
The default interpreter is `.venv-serving/bin/python` when that environment
exists, otherwise `python` from the active environment. Model export can use
the training environment independently:

```bash
make export EXPORT_PYTHON=/path/to/training/bin/python \
  CHECKPOINT=/path/to/model.ckpt VOCOS_CHECKPOINT=/path/to/pytorch_model.bin
make deploy
```

The exporter requires a new output directory. To re-export, select a new
`MOMOVOICE_MODEL_DIR` for both export and deployment. `make check` checks the
environment and model files without starting services. `make install-test test-services`
installs test tools and runs the service, worker and deployment tests.

### Low-latency CUDA inference

`make optimize` creates a verified `cuda/` bundle inside the exported model
directory. The worker selects it automatically while retaining the original
FP32 export. The optimizer fuses all velocity attention blocks into ONNX
`MultiHeadAttention`, casts only attention Q/K/V to FP16 to enable FlashAttention,
and fuses residual LayerNorm and GELU. Durations, conditioning, flow updates and
Vocos stay FP32. Full-network FP16 was rejected after numerical checks produced
NaNs. Optimization verifies different batch sizes, window widths and frozen-prefix
times against the original graph, rejecting relative RMS error above 0.5%.
The CUDA bundle is intended only for the service's equal-width, unpadded windows;
the original export retains its general padding semantics. Unsupported attention
layouts, including extra QK normalization or rotary transforms, are rejected.

Frontend outputs are expanded into duration conditioning on the host once per
job. Flow state, conditioning, velocity outputs, vocoder spectra and iSTFT then
remain on the GPU through ONNX I/O binding. Torch provides storage, arithmetic
and FFTs; all learned networks execute in ONNX. Generation windows transfer
completed PCM to the host. The worker warms the frontend and common guided batch/window shapes before
readiness, uses heuristic convolution tuning, and caches up to eight specialized
velocity CUDA graph sessions. Other shapes use dynamic CUDA I/O binding.
Captured sessions own persistent buffers; dynamic calls synchronize before
temporary buffers are released. Each cached session keeps its own weights and
workspace, so reduce the cache size when GPU memory is limited.

The scheduler advances four solver steps per turn by default, checking
cancellation at each step. This amortizes control-token sampling and IPC while
admitting new jobs between bounded turns. Guidance branches share one frontend
call; phonemization has a bounded cache. Diagnostic batching counters persist
once per completed window, while job and audio chunk writes retain their durable
transactions. The gateway follows a gRPC chunk stream instead of polling every
50 ms, and WebSocket PCM compression is disabled.

Run the actual browser transport benchmark at the desired concurrency:

```bash
python -m streaming_app.benchmark --runs 5 --output /tmp/latency.json
python -m streaming_app.benchmark --concurrency 4 --runs 5 --output /tmp/latency-c4.json
```

These measurements include WebSocket connection, queue admission and PCM arrival.
They keep the checkpoint, sampling steps, guidance and chunk geometry fixed.
Recorded H100 results and numerical comparisons are in
[`benchmarks/h100-2026-10-08.json`](benchmarks/h100-2026-10-08.json).

On this H100, five warm timed rounds with the same 16-step request produced:

| Concurrent requests | First PCM before → after | Total time before → after |
| --- | --- | --- |
| 1 | 377 → 139 ms | 1.70 → 0.78 s |
| 4 | 445 → 180 ms | 2.23 → 1.03 s |

All 36 service tests passed, including GPU binding/replay and iSTFT parity.
Forty staggered runtime jobs and native gRPC runs at four and eight simultaneous
jobs completed. Seeded mel comparisons against the original service differed by
at most 0.035% in relative L2 across three checked requests and matched sample
counts. These numerical checks do not replace perceptual MOS/WER evaluation.

Optimizing requires a new destination. To rebuild an existing CUDA bundle, move
`cuda/` aside before running `make optimize` again, then restart the services.
The worker verifies the original velocity graph's SHA256 and manifest before
loading the accelerated bundle. A stale bundle fails startup with a rebuild
instruction. To use the original FP32 graph, set
`MOMOVOICE_CUDA_OPTIMIZED=false`; to disable graph caching, set
`MOMOVOICE_CUDA_GRAPHS=false`. Apply settings with `make restart`.

For Docker deployment, use `make docker-deploy`, `make docker-status`,
`make docker-logs` and `make docker-stop`. This requires Docker Compose
[2.30+](https://docs.docker.com/reference/compose-file/services/#gpus)
and NVIDIA Container Toolkit. The same `GPU`, port and model-directory
overrides apply. Compose selects one GPU and waits for gateway readiness;
containers use `restart: unless-stopped`. Local background processes require
`make deploy` again after a host reboot.

First export the model **in the existing training environment**:

```bash
pip install -r streaming_app/requirements-export.txt
python -m streaming_app.export_onnx \
  --checkpoint /path/to/step_1059999.ckpt \
  --vocos-checkpoint /path/to/vocos/pytorch_model.bin \
  --output streaming_app/onnx
```

Export supports CFM-Forcing checkpoints with speaker and style conditioning and
an ISTFT Vocos head. It creates `frontend.onnx`, `velocity.onnx`, `vocoder.onnx`,
a manifest, scheduler configuration, and `verification.json`. It compares each
graph with PyTorch at batch sizes 1 and 3 and different sequence lengths, with
padding and condition dropout. A failed check aborts the export. The destination
must be new, so an existing bundle cannot be accidentally replaced.

Create the serving environment on the GPU machine:

```bash
sudo apt-get update
sudo apt-get install -y espeak-ng libgomp1 libnuma1
python3.12 -m venv .venv-serving
source .venv-serving/bin/activate
pip install -r streaming_app/requirements-worker.lock.txt
```

The worker disables DeepGEMM JIT, since learned inference runs through ONNX.
When no CUDA toolkit is configured, it locates the CUDA runtime installed by
the NVIDIA Python wheel for SGLang 0.5.9's import-time initialization. An existing
`CUDA_HOME`, `CUDA_PATH`, or toolkit discovered through `nvcc` is respected.
`libnuma1` supplies the `libnuma.so.1` dependency required by `sgl-kernel`.

Start the three processes in separate terminals with that environment active:

```bash
python -m streaming_app.service.grpc_server --listen 127.0.0.1:50051
```

```bash
CUDA_VISIBLE_DEVICES=0 python -m streaming_app.service.worker
```

```bash
python -m streaming_app.server --grpc-target localhost:50051 --port 7860
```

Open `http://localhost:7860/`. An API-only environment needs just
`requirements-api.txt`; it never imports PyTorch or ONNX Runtime.

To use containers after exporting the bundle:

```bash
docker compose -f streaming_app/compose.yaml up --build
```

The Compose stack uses NVIDIA Container Toolkit for the worker, a persistent
`jobs` volume, and a read-only model mount. Host ports bind to loopback. To select
a different model bundle, set `MOMOVOICE_MODEL_DIR` to its absolute path before
starting Compose. Images run as UID 10001.

## APIs

The versioned contract is [`proto/synthesis.proto`](proto/synthesis.proto).
Generated Python bindings are checked in. Other languages can generate clients
from the same contract.

| gRPC method | Behavior |
| --- | --- |
| `SubmitJob` | Validate and enqueue; return `job_id`, status and metadata |
| `GetJob` | Get status, progress, deadline, timings and failure reason by ID |
| `GetResult` | Download a completed mono PCM16 WAV in bounded 64 KiB blocks |
| `CancelJob` | Cancel queued or running work; safe to repeat |
| `GetChunks` | Fetch at most eight persisted float32 chunks from an index |
| `StreamChunks` | Follow chunk/state updates; at most eight chunks per reply; resume with `after_index` |
| `GetInfo` | Voice catalog, defaults, readiness, queue and batching counters |

Statuses are `queued`, `running`, `succeeded`, `failed`, and `cancelled`.
Times are Unix seconds. `GetResult` returns `FAILED_PRECONDITION` before success,
`NOT_FOUND` for expired or unknown jobs. Queue overflow returns
`RESOURCE_EXHAUSTED`; invalid requests return `INVALID_ARGUMENT`.

`SubmitJob` accepts `text`, `voice`, and optional `steps`, `chunk`, `context`,
`lookahead`, `guidance`, `speed`, `temperature`, and `idempotency_key`. Omitted
options use the exported manifest defaults. Numbers must be finite and in range;
context must not exceed chunk. Reusing an idempotency key with the same request
returns the original job; different input returns `ALREADY_EXISTS`. The key is
retained for the lifetime of the job. Normalization is currently unavailable;
submit normalized text. The existing UI disables its normalization toggle.

The gateway also provides:

| HTTP endpoint | Behavior |
| --- | --- |
| `POST /api/jobs` | Return HTTP 202 with job ID and `Location` header |
| `GET /api/jobs/{job_id}` | Retrieve status and progress |
| `GET /api/jobs/{job_id}/result` | Download completed WAV; HTTP 409 while pending |
| `DELETE /api/jobs/{job_id}` | Cancel work |
| `GET /health/live` | Gateway process liveness |
| `GET /health/ready` | HTTP 200 with a live worker; otherwise HTTP 503 |

HTTP submission accepts an `Idempotency-Key` header. Example:

```bash
curl -i http://localhost:7860/api/jobs \
  -H 'Content-Type: application/json' \
  -d '{"text":"Xin chào!","voice":"narrator"}'
curl http://localhost:7860/api/jobs/JOB_ID
curl http://localhost:7860/api/jobs/JOB_ID/result -o speech.wav
```

A complete gRPC client is included:

```bash
python -m streaming_app.client --voice narrator --text 'Xin chào!'
# Qualify the real GPU deployment with simultaneous, multi-window jobs:
python -m streaming_app.client --concurrency 4 --verify-batching
```

The browser gateway internally submits a job, then follows its persisted
chunks through `StreamChunks`. The API checks for changes at 10 ms intervals,
drains existing backlog without waiting, and ends after terminal state and all
remaining chunks. Disconnecting a native gRPC stream leaves the job running.
The gateway translates replies into the existing
`queued / accepted / chunk / done / error` WebSocket protocol. No model executes
inside a browser connection.

## Batching and queue behavior

SGLang does not provide a stock MoMoVoice ONNX model. Our external model adapter
encodes only the job and attempt IDs into its prompt. Each SGLang decode iteration
advances a bounded number of Euler integration steps per active job through ONNX Runtime. Internal
control tokens indicate continuation or completion; clients receive audio through
the result API. SGLang admits new prefills between decode iterations and removes
finished requests. Jobs with equal current window widths share a velocity call,
including their guidance branches; step counts may differ. Vocos decodes each
unpadded window independently. Context is frozen during integration and discarded
lookahead is resampled in the next window, matching the existing flow generator.

`config.json` supplies scheduler geometry. `load_format="dummy"` skips HF weight
discovery for this parameterless adapter; ONNX Runtime loads all learned weights
from the exported graphs. There is no dummy synthesis or PyTorch model fallback.
SGLang CUDA graph capture, overlap scheduling, prefix caching and split prefill are
disabled because the adapter holds per-request flow state outside the KV cache.
The velocity network captures separate ONNX CUDA graphs with fixed shapes and
buffer addresses. Request bookkeeping and flow updates remain outside those graphs.

The queue uses atomic transactions and worker leases. Admission includes both
queued and running jobs. Deadlines start at submission, including queue time.
Each attempt has a unique token that fences chunk and result writes. A dead
worker's jobs become failed after lease expiry; they are not automatically retried
because partial audio may have been consumed. Clients can explicitly resubmit.
Cancellation stops further writes and removes a request at the next model step.
Completed WAVs are atomically published before success becomes visible. Jobs,
partial chunks and results expire after the configured retention period.

This queue is designed for **one host**, with API and worker processes sharing
the same local disk. Use separate worker processes and `CUDA_VISIBLE_DEVICES`
for multiple GPUs on that host. SQLite WAL should not be placed on a network
filesystem. A multi-host deployment needs a shared queue/database and object
storage implementation.

## Configuration and access

Configuration is read from environment variables by API and worker processes.
Use the same values in both:

| Variable | Default |
| --- | --- |
| `MOMOVOICE_MODEL_DIR` | `streaming_app/onnx` |
| `MOMOVOICE_DATA_DIR` | `streaming_app/data` |
| `MOMOVOICE_VOICES_DIR` | Packaged `voices/` |
| `MOMOVOICE_MAX_PENDING` | 128 admitted jobs |
| `MOMOVOICE_MAX_RUNNING` | 8 jobs across workers |
| `MOMOVOICE_JOB_TIMEOUT` | 300 seconds, including queue time |
| `MOMOVOICE_LEASE_SECONDS` | 30 seconds |
| `MOMOVOICE_RETENTION_SECONDS` | 86400 seconds |
| `MOMOVOICE_MAX_AUDIO_SECONDS` | 60 seconds per job |
| `MOMOVOICE_MAX_TEXT_CHARS` | 1200 |
| `MOMOVOICE_API_KEY` | Empty for local development |
| `MOMOVOICE_CUDA_OPTIMIZED` | `true`; select verified `cuda/` bundle when present |
| `MOMOVOICE_CUDA_GRAPHS` | `true`; cache common velocity shapes |
| `MOMOVOICE_CUDA_GRAPH_CACHE_SIZE` | 8 specialized sessions |
| `MOMOVOICE_SOLVER_STEPS_PER_DECODE` | 4, configurable from 1 to 8 |

Set `MOMOVOICE_API_KEY` to require `authorization: Bearer <key>` on synthesis RPCs
and HTTP job endpoints. The gateway passes this key to gRPC. The unchanged browser
does not send API tokens, so `/ws`, static files, voice previews and `/api/info`
remain available through the private gateway. Put the browser gateway behind an
authenticated ingress before exposing it publicly. WebSockets reject mismatched
browser origins. gRPC health and reflection are available for operational tooling.

For native gRPC TLS, set both `MOMOVOICE_TLS_CERT` and `MOMOVOICE_TLS_KEY` on the
API. Set `MOMOVOICE_GRPC_CA` on clients and the gateway to use a secure channel.
Alternatively terminate TLS at a gRPC-capable ingress.

`GetInfo` exposes queue state counts and cumulative `batching` counters:
`batches`, `job_steps`, `multi_job_batches`, and `max_jobs` per compatible velocity batch. Readiness
depends on fresh worker heartbeats. Worker errors are logged with job IDs; the
public API returns a concise failure reason.

## Verification

```bash
pip install -r streaming_app/requirements-test.txt
python -m pytest tests/test_streaming_service.py -o addopts='' -q
python -m grpc_tools.protoc -I . --python_out=. --grpc_python_out=. \
  streaming_app/proto/synthesis.proto
```

Tests exercise actual ONNX sessions with small dynamic graphs, concurrent queue
admission, persistence, lease expiry, cancellation, idempotency, gRPC authentication
and result retrieval, and the browser protocol. Full model parity is checked by
the exporter when checkpoint weights are supplied. Worker startup and a real
synthesis job have been verified on an H100 with the CUDA ONNX provider.
Validate concurrent jobs on the target GPU with the client smoke test above.
Docker deployment also requires a running Docker daemon and NVIDIA Container
Toolkit.

Optimization choices follow ONNX Runtime's
[CUDA graph and shared stream requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html),
[I/O binding guidance](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html),
and the pinned runtime's
[FlashAttention dispatch constraints](https://github.com/microsoft/onnxruntime/blob/rel-1.26.0/onnxruntime/contrib_ops/cuda/bert/multihead_attention.cc).
The [FlashAttention implementation](https://github.com/Dao-AILab/flash-attention)
also provides Hopper-specific FlashAttention-3 and newer GPU kernels; this service
uses the implementation bundled with its pinned ONNX Runtime. `torch.compile`
applies to Torch learned networks and does not optimize this ONNX serving path.

The adapter follows SGLang's [external model registry](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/models/registry.py)
and [engine API](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/entrypoints/engine.py).
GPU packages must match the [ONNX Runtime CUDA/cuDNN requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

`voices/` contains twelve presets with speaker/style vectors and preview clips.
Run `build_voices.py` to regenerate the catalog from dolly-audio.
