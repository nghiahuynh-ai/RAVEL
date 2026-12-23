# MoMoVoice streaming_app

Asynchronous, job-based synthesis with **ONNX models**, **gRPC**, persisted job results,
and a custom **SGLang continuous-batching adapter**. `server.py` is a lightweight
browser gateway. Submitted text goes directly to Vietnamese phonemization before
ONNX inference.

```mermaid
flowchart LR
    Clients[gRPC clients] --> API[gRPC job API]
    Browser[Existing frontend] --> Gateway[HTTP / WebSocket gateway]
    Gateway --> API
    API --> Worker[SGLang worker]
    API --> Store[(SQLite WAL job status)]
    Worker --> Store
    Worker --> Scheduler[SGLang waiting queue and continuous scheduler]
    Scheduler --> ONNX[ONNX frontend / velocity / Vocos]
    ONNX --> Results[(Persisted chunks and WAV results)]
    Results --> API
```

Submission returns a job ID without waiting for inference. Clients call
`GetJob` and `GetResult` separately. An API client's disconnection does not
cancel its job. The browser's **Stop** button cancels the current job.

## Streaming mode

**Streaming mode** is on by default. Leave it on for early playback, or switch
it off to generate the entire utterance in one pass and play it when ready.
The switch applies to the next generation with either a preset or an upload.
The batch demo follows the same setting and uses a different preset per listener.

With streaming off, MoMoVoice ignores chunk, context and lookahead settings.
It denoises all frames together and runs Vocos once. Long utterances can require
more GPU memory. The job API still supports cancellation and WAV downloads.

Use `--no-streaming` in the CLI, `streaming=False` in a Python gRPC request,
or `"streaming": false` in HTTP or WebSocket JSON. For example, run

```bash
python -m streaming_app.client --voice narrator --text 'Xin chào!' --no-streaming
```

## Reference audio

Under **Pick a voice**, choose **Upload reference audio**, preview the clip if
desired, then press **Generate**. Selecting a preset clears the upload. Removing
the clip restores the previous preset. Use a clear recording of one speaker in
WAV, FLAC or MP3 format, 1–30 seconds, up to 8 MiB, mono or stereo at 8–96 kHz.
The browser sends the clip only when you generate.

MoMoVoice uses [w2v-BERT-2.0_SV](https://github.com/ZXHY-82/w2v-BERT-2.0_SV)
for speaker identity and [CLSP](https://huggingface.co/yfyeung/CLSP) for style.
The worker loads these encoders on the first upload in a separate process and
reuses them for subsequent jobs. Preset jobs bypass extraction. The existing
ONNX bundle needs no changes.

Install the updated worker dependencies with `make install`. If you already use
`generate.py` on `main`, the same speaker repository, checkpoint and YAML work
here. For a new checkout, run the following from the repository root.

```bash
export MOMOVOICE_SPEAKER_REPOSITORY="$PWD/../w2v-BERT-2.0_SV"
git clone https://github.com/ZXHY-82/w2v-BERT-2.0_SV.git "$MOMOVOICE_SPEAKER_REPOSITORY"
git -C "$MOMOVOICE_SPEAKER_REPOSITORY" checkout 98ff0e29c41d22f8164f4ac5bff7f21cc5d9a95d
weights=https://huggingface.co/zl389/w2v-bert-2.0_SV/resolve/4e7b92e88f69b6a0aa5a6fdd3dfdb458ed615967
curl -fL "$weights/config/v1/s3.yaml" -o "$MOMOVOICE_SPEAKER_REPOSITORY/s3.yaml"
curl -fL "$weights/model_lmft_0.14.pth" -o "$MOMOVOICE_SPEAKER_REPOSITORY/model_lmft_0.14.pth"
```

The worker needs access to the CLSP model and the `roberta-base` tokenizer
and configuration through Hugging Face or a populated cache. To avoid spending
the first job's timeout downloading weights, prefetch CLSP as the worker user.

```bash
hf download yfyeung/CLSP --revision 30355ce67960e4cc1562e4e5fa154baf86a21430
```

For Docker Compose,
place the speaker checkout with both files under `$MOMOVOICE_MODEL_DIR/w2v-BERT-2.0_SV`
on the host. The worker sees it at `/models/w2v-BERT-2.0_SV`. Use only trusted
encoder repositories and configuration files, as they contain executable code.

After deploying, test the entire path with a packaged clip.

```bash
python -m streaming_app.client --ref-audio streaming_app/voices/narrator.wavs.flac --text 'Xin chào!'
```

The API stores the clip in a private SQLite row while waiting for extraction.
The two vectors replace the clip, and the row is deleted on success, failure,
cancellation or expiry. Job metadata exposes `voice: null` for these requests.
Neither the recording nor its vectors are returned by the job API or added to
the voice catalog. The first upload can take longer while the models load.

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
exists, otherwise `python` from the active environment. This branch only serves
exported bundles; export them from `main` (see below) and point
`MOMOVOICE_MODEL_DIR` at the result. `make check` checks the
environment and model files without starting services. `make install-test test-services`
installs test tools and runs the service, worker and deployment tests.

### Inspect chunk transitions

Run the streaming tests before capturing a seeded synthesis with the exported
models and voice catalog:

```bash
make test-services PYTHON=/path/to/serve/bin/python
python -m streaming_app.diagnose \
  --output streaming_app/data/diagnostics/my-run \
  --voice narrator --seed 123 \
  --text 'Xin chào, đây là thử nghiệm tốc độ tạo giọng nói trực tuyến.'
```

Use a new output directory for each run. The diagnostic uses its own job store under
that directory and the same ONNX decoder as the service. It requires Torch,
torchaudio, soundfile and matplotlib; it also works with `--cpu`. Options such as
`--steps`, `--chunk`, `--context`, `--lookahead`, and `--guidance` override the
manifest defaults. Capture overhead makes its timings unsuitable for latency
comparisons; use `streaming_app.benchmark` to measure transport latency.

`before_vocos.npy` contains the emitted generated mel, and `after_vocos.npy`
contains the mel re-extracted from joined, unclipped float PCM. Their PNGs and
`comparison.png` share a color scale and mark chunk joins in cyan. The audio is
joined before mel extraction to avoid adding artificial STFT boundaries at each
chunk. `chunks/NNN/` saves the exact mel window supplied to Vocos, its reconstructed
mel, the emitted mel interval, and its cropped audio.

`full_vocos.wav` and `after_vocos_full.npy` decode the same assembled mel in one
Vocos call. `fixed_mel_windows.wav` decodes that assembled mel with the captured
window geometry. The acoustic sampler regenerates provisional lookahead, while
Vocos consumes only finalized output through a bounded context buffer. Actual
Vocos input windows therefore match the assembled mel exactly, and the fixed-mel
control and actual stream should agree. Historical captures expose the former
hard-splice or frozen-lookahead behavior.
`report.json` includes sample counts, per-join PCM
jumps, lookahead disagreement and the control's relative RMS difference.

Replay a saved capture to inspect complex-spectrum and waveform disagreements:

```bash
python -m streaming_app.inspect_boundaries \
  --capture streaming_app/data/diagnostics/my-run \
  --output streaming_app/data/diagnostics/my-run/root-cause
```

This verifies PCM replay, then changes only discarded lookahead, phase, or
magnitude in separate offline controls. `waveform_join.png` shows the two window
reconstructions around the largest discontinuity. `mel_ablation.png` compares
their effects on the broadband stripes without drawing boundary annotations.
`analysis.json` records waveform jumps, spectral overlap disagreements and
high-band energy excess. `shared_spectra.wav` checks iSTFT cropping using one
consistent set of complex spectra. The controls use a complete saved utterance
to establish causality and require a separate design for incremental playback.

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
and FFTs. The synthesis networks execute in ONNX. Generation windows transfer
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

First export the model from the `main` branch **in the training environment**;
the exporter needs the training code, so it is not part of this branch:

```bash
git checkout main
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
| `SubmitJob` | Validate and submit directly to SGLang; return `job_id`, status and metadata |
| `GetJob` | Get status, progress, deadline, timings and failure reason by ID |
| `GetResult` | Download a completed mono PCM16 WAV in bounded 64 KiB blocks |
| `CancelJob` | Cancel queued or running work; safe to repeat |
| `GetChunks` | Fetch at most eight persisted float32 chunks from an index |
| `StreamChunks` | Follow chunk/state updates; at most eight chunks per reply; resume with `after_index` |
| `GetInfo` | Voice catalog, defaults, readiness, queue and batching counters |

Statuses are `queued`, `running`, `succeeded`, `failed`, and `cancelled`.
Times are Unix seconds. `GetResult` returns `FAILED_PRECONDITION` before success,
`NOT_FOUND` for expired or unknown jobs. Submissions return `UNAVAILABLE` when
the inference worker cannot be reached; invalid requests return `INVALID_ARGUMENT`.

`SubmitJob` accepts `text`, exactly one of `voice` (preset ID) or `ref_audio`
(raw file bytes), and optional `streaming`, `steps`, `chunk`, `context`,
`lookahead`, `guidance`, `speed`, `temperature`, and `idempotency_key`. Streaming
defaults to true. Omitted synthesis parameters use the exported manifest defaults.
Numbers must be finite and in range. When streaming, context must not exceed
chunk. Reusing an idempotency key with the same request
returns the original job; different input returns `ALREADY_EXISTS`. The key is
retained for the lifetime of the job. Submit prepared text: the streaming service
does not run `TextNormalizer` or VnCoreNLP and does not require Java. Requests with
`normalize: true` are rejected; the browser has no normalization toggle.

Vietnamese input containing `truẵng` is replaced in full with
`Đây là MoMoVoice, một sản phẩm sinh giọng nói của team AI Lab` before the job is
stored and dispatched. This match ignores
case and accepts both composed and decomposed Unicode accents.

The gateway also provides:

| HTTP endpoint | Behavior |
| --- | --- |
| `POST /api/jobs` | Return HTTP 202 with job ID and `Location` header |
| `GET /api/jobs/{job_id}` | Retrieve status and progress |
| `GET /api/jobs/{job_id}/result` | Download completed WAV; HTTP 409 while pending |
| `DELETE /api/jobs/{job_id}` | Cancel work |
| `GET /health/live` | Gateway process liveness |
| `GET /health/ready` | HTTP 200 with a live worker; otherwise HTTP 503 |

HTTP submission accepts an `Idempotency-Key` header. For a reference job, omit
`voice` and set `ref_audio` to the base64-encoded file without a data URL prefix.
The WebSocket equivalent sends `"ref_audio": true` in the initial JSON followed
by one binary frame containing the file. Metadata is limited to 64 KiB. The
idempotency check includes the clip contents. Audio decoding errors appear as
failed jobs and as error messages in the browser.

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
remaining chunks. With streaming disabled, one chunk carries all the audio.
Native clients using `StreamChunks` or `GetChunks` should allow 16 MiB replies
for long recordings, or use `GetResult` to download the WAV in smaller blocks.
Disconnecting a native gRPC stream leaves the job running.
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
unpadded window independently. Only emitted left context is frozen at flow time 1;
the current chunk and lookahead receive fresh noise and are denoised, matching
training and the Torch flow generator. Vocoding has its own bounded buffer of
finalized output mel, with context inferred from the exported Vocos convolutions.
For the shipped model, it holds 29 future frames (~310 ms), emits about 331 ms
of audio after the first 640 ms acoustic chunk, and flushes the held tail at the
utterance end. Sample offsets describe emitted PCM rather than model windows.
Small acoustic chunks can yield empty PCM while the vocoder awaits context;
first-playable-audio metrics exclude those empty chunks.

`config.json` supplies scheduler geometry. `load_format="dummy"` skips HF weight
discovery for this parameterless adapter. ONNX Runtime loads synthesis weights
from the exported graphs. There is no dummy synthesis or PyTorch model fallback.
SGLang CUDA graph capture, overlap scheduling, prefix caching and split prefill are
disabled because the adapter holds per-request flow state outside the KV cache.
The velocity network captures separate ONNX CUDA graphs with fixed shapes and
buffer addresses. Request bookkeeping and flow updates remain outside those graphs.

The API submits each job directly to a live worker over a private gRPC Unix
socket in the shared data directory. Presets enter SGLang immediately. Each worker
encodes one reference at a time before submitting those jobs to SGLang. SGLang's
`max_queued_requests` remains unset (no configured waiting-request limit).
`MOMOVOICE_MAX_RUNNING` limits active synthesis requests per engine.
`queued` includes reference preparation and time waiting inside SGLang, and
`running` begins when the adapter prepares its prefill. Deadlines start at
submission, including SGLang queue time. Worker leases cover waiting and running jobs.
Each attempt has a unique token that fences chunk and result writes. A dead
worker's jobs become failed after lease expiry; they are not automatically retried
because partial audio may have been consumed. Clients can explicitly resubmit.
Cancellation stops further writes and sends an abort to SGLang, including for
requests still waiting for their first prefill. Worker shutdown fails its waiting
and running attempts. Old queued records without an attempt are marked failed
when upgrading from the external-queue implementation; clients can resubmit them.
Completed WAVs are atomically published before success becomes visible. Jobs,
partial chunks and results expire after the configured retention period.

This job store is designed for **one host**, with API and worker processes sharing
the same local disk. Use separate worker processes and `CUDA_VISIBLE_DEVICES`
for multiple GPUs on that host. SQLite WAL should not be placed on a network
filesystem. Each worker registers its own socket; new jobs are distributed among
live workers and remain assigned to the same engine. A multi-host deployment
needs network worker endpoints, a shared database and object storage.

## Configuration and access

Configuration is read from environment variables by API and worker processes.
Use the same values in both:

| Variable | Default |
| --- | --- |
| `MOMOVOICE_MODEL_DIR` | `streaming_app/onnx` |
| `MOMOVOICE_DATA_DIR` | `streaming_app/data` |
| `MOMOVOICE_VOICES_DIR` | Packaged `voices/` |
| `MOMOVOICE_SPEAKER_REPOSITORY` | Sibling `../w2v-BERT-2.0_SV` checkout for local workers |
| `MOMOVOICE_SPEAKER_ENCODER_CHECKPOINT` | `model_lmft_0.14.pth` in the speaker checkout |
| `MOMOVOICE_SPEAKER_ENCODER_CONFIG` | `s3.yaml` in the speaker checkout |
| `MOMOVOICE_CLSP_MODEL_ID` | `yfyeung/CLSP` or a trusted local snapshot path |
| `MOMOVOICE_REFERENCE_DEVICE` | `cuda` for both encoders. Set to `cpu` to conserve GPU memory |
| `MOMOVOICE_MAX_RUNNING` | 8 active jobs per SGLang engine |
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

`GetInfo` exposes job state counts, `queue_backend="sglang"`,
`queue_capacity=null` (no configured waiting limit), and cumulative `batching` counters:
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

Tests exercise actual ONNX sessions with small dynamic graphs, uncapped direct
dispatch, persistence, lease expiry, cancellation, idempotency, gRPC authentication
and result retrieval, and the browser protocol. Full model parity is checked by
the exporter on `main` when checkpoint weights are supplied. Worker startup and a real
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
