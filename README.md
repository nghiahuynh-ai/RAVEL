# MoMoVoice streaming service

The `serve` branch contains only the asynchronous speech service in
[`streaming_app/`](streaming_app/README.md): a gRPC job API, a browser HTTP/WebSocket
gateway, a durable SQLite queue, and an SGLang worker running exported ONNX models.

Training, dataset preparation, offline generation, text normalization and
checkpoint-to-ONNX export live on `main`. Export a model bundle there in the
training environment, then serve it from this branch. Synthesis runs on ONNX.
For [reference audio uploads](streaming_app/README.md#reference-audio), the
worker also runs two PyTorch encoders to extract speaker and style. Preset voices
use their packaged vectors and require no additional models.

[Streaming mode](streaming_app/README.md#streaming-mode) is on by default.
Switch it off to generate the full recording in one pass with either voice source.

See the [streaming app guide](streaming_app/README.md) for local setup, Docker
Compose, API contracts, configuration, and GPU verification.

## Quick start

Use a separate Python 3.12 serving environment on a Linux GPU host:

```bash
make setup               # espeak-ng, libgomp1, libnuma1 + pinned worker dependencies
make optimize            # Once per exported bundle, on the target GPU
make deploy              # gRPC API, GPU worker and browser gateway; waits for readiness
```

Use `make status`, `make logs`, `make smoke`, `make restart` and `make stop` to
manage the services, or `make docker-deploy` for the Docker Compose stack. Set
`MOMOVOICE_MODEL_DIR` to the exported bundle (default `streaming_app/onnx`).
`make help` lists all commands.

## Repository contents

- `streaming_app/`: service, clients, browser assets, voice presets, and ONNX optimization.
- `momovoice/text/`: the worker's phoneme vocabulary and Vietnamese cleaners.
- `momovoice/reference.py`: reference decoding and speaker and style extraction.
- `momovoice/streaming_audio.py`: bounded vocoding of finalized mel windows for the worker.
- `tests/`: streaming service, worker, deployment, and text frontend tests.

## Development

Install `streaming_app/requirements-test.txt` (text tests also need eSpeak NG), then:

```bash
make test-services
```

## License

This repository is distributed under the [MIT License](LICENSE).
