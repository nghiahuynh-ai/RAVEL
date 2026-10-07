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
python3.12 -m venv .venv-serving
source .venv-serving/bin/activate
pip install -r streaming_app/requirements-worker.lock.txt
```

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

The browser gateway internally submits a job, then retrieves its persisted
chunks through `GetChunks`. It translates them into the existing
`queued / accepted / chunk / done / error` WebSocket protocol. No model executes
inside a browser connection.

## Batching and queue behavior

SGLang does not provide a stock MoMoVoice ONNX model. Our external model adapter
encodes only the job and attempt IDs into its prompt. Each SGLang decode iteration
advances one Euler integration step per active job through ONNX Runtime. Internal
control tokens indicate continuation or completion; clients receive audio through
the result API. SGLang admits new prefills between decode iterations and removes
finished requests. Jobs with equal current window widths share a velocity call,
including their guidance branches; step counts may differ. Vocos decodes each
unpadded window independently. Context is frozen during integration and discarded
lookahead is resampled in the next window, matching the existing flow generator.

`config.json` supplies scheduler geometry. `load_format="dummy"` skips HF weight
discovery for this parameterless adapter; ONNX Runtime loads all learned weights
from the exported graphs. There is no dummy synthesis or PyTorch model fallback.
CUDA graph capture, overlap scheduling, prefix caching and split prefill are
disabled because the adapter holds per-request flow state outside the KV cache.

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
the exporter when checkpoint weights are supplied. Full SGLang/CUDA qualification
requires running the client smoke test on the target GPU; it has not been executed
in the current macOS workspace. Docker deployment also requires a running Docker
daemon and NVIDIA Container Toolkit.

The adapter follows SGLang's [external model registry](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/models/registry.py)
and [engine API](https://github.com/sgl-project/sglang/blob/v0.5.9/python/sglang/srt/entrypoints/engine.py).
GPU packages must match the [ONNX Runtime CUDA/cuDNN requirements](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html).

`voices/` contains twelve presets with speaker/style vectors and preview clips.
Run `build_voices.py` to regenerate the catalog from dolly-audio.
