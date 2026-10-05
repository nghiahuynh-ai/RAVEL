"""MoMoVoice streaming demo: chunk-by-chunk synthesis pushed to the browser over a WebSocket.

Run from anywhere with the ``tts`` environment:

    python streaming_demo/server.py --checkpoint <step_XXXX.ckpt> --device cuda:1 --port 7860

Each generation opens one WebSocket on ``/ws``. The client sends a single JSON
request; the server answers with ``accepted``, then for every streaming window a
JSON ``chunk`` header immediately followed by a binary frame of float32 PCM, and
finally ``done`` (or ``error``). Closing the socket cancels the generation.
"""

import argparse
import asyncio
import json
import math
import re
import sys
import threading
import time
from pathlib import Path

import numpy as np
import torch
import uvicorn
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

DEMO_ROOT = Path(__file__).resolve().parent
PROJECT_ROOT = DEMO_ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import generate_by_metadata as gbm  # noqa: E402
from momovoice.cli import SAMPLE_RATE, load_speaker_vector, load_style_vector  # noqa: E402
from momovoice.vocos import DEFAULT_VOCOS_CONFIG, load_vocos  # noqa: E402
from momovoice.vocos.streaming import decode_stream, validate_streaming_vocoder  # noqa: E402

MAX_TEXT_CHARS = 1200
# (minimum, maximum) accepted from the browser; anything outside is clamped.
LIMITS = {
    "steps": (1, 64),
    "chunk": (0.08, 4.0),
    "context": (0.0, 4.0),
    "lookahead": (0.0, 2.0),
    "guidance": (1.0, 4.0),
    "speed": (0.5, 2.0),
    "temperature": (0.1, 1.5),
}


def clamp(name, value):
    low, high = LIMITS[name]
    return min(high, max(low, float(value)))


class Engine:
    """Owns the model and vocoder; one generation runs on the GPU at a time."""

    def __init__(self, args):
        self.device = gbm.resolve_device(args.device)
        self.checkpoint = Path(args.checkpoint)
        self.model = gbm.load_momovoice_model(str(self.checkpoint), self.device, "vocos", SAMPLE_RATE)
        if not hasattr(self.model.generator, "configure_streaming"):
            raise SystemExit("The streaming demo needs a CFM-Forcing checkpoint.")
        self.vocoder = load_vocos(args.vocos_checkpoint, args.vocos_config, device=self.device)
        self.hop_length = self.model.hop_length
        self.center_padding = validate_streaming_vocoder(self.vocoder, self.hop_length) == "center"
        generator = self.model.generator
        self.defaults = {
            "steps": args.default_steps,
            "chunk": generator.streaming_chunk_duration,
            "context": generator.streaming_context_duration,
            "lookahead": generator.streaming_lookahead_duration,
            "guidance": args.default_guidance,
            "speed": 1.0,
            "temperature": 1.0,
        }
        self.voices = self._load_voices(args.voices)
        self.lock = threading.Lock()
        self.normalizer_available = self._probe_normalizer()

    def _load_voices(self, voices_dir):
        voices_dir = Path(voices_dir)
        presets = json.loads((voices_dir / "voices.json").read_text(encoding="utf-8"))
        for preset in presets:
            stem = voices_dir / preset["id"]
            preset["speaker"] = load_speaker_vector(f"{stem}.spks.npy", self.device, self.model.spk_emb_dim)
            preset["style"] = load_style_vector(f"{stem}.styles.npy", self.device, self.model.style_emb_dim)
            preset["audio_path"] = Path(f"{stem}.wavs.flac")
        return {preset["id"]: preset for preset in presets}

    @staticmethod
    def _probe_normalizer():
        try:
            gbm.text_normalize("1")
            return True
        except Exception as error:  # VnCoreNLP needs a JDK; the demo works without it.
            print(f"Text normalization unavailable: {error}")
            return False

    def info(self):
        step = re.search(r"step[_=-]?(\d+)", self.checkpoint.stem)
        return {
            "checkpoint": self.checkpoint.name,
            "step": int(step.group(1)) if step else None,
            "device": self.device,
            "sample_rate": SAMPLE_RATE,
            "hop_length": self.hop_length,
            "defaults": self.defaults,
            "limits": LIMITS,
            "max_text_chars": MAX_TEXT_CHARS,
            "normalizer_available": self.normalizer_available,
            "busy": self.lock.locked(),
            "voices": [
                {key: preset[key] for key in ("id", "name", "text", "duration")} for preset in self.voices.values()
            ],
        }

    def parse_request(self, payload):
        text = str(payload.get("text", "")).strip()
        if not text:
            raise ValueError("Please enter some text.")
        if len(text) > MAX_TEXT_CHARS:
            raise ValueError(f"Text is limited to {MAX_TEXT_CHARS} characters.")
        voice = self.voices.get(payload.get("voice"))
        if voice is None:
            raise ValueError("Unknown voice.")
        settings = {name: clamp(name, payload.get(name, default)) for name, default in self.defaults.items()}
        settings["steps"] = int(round(settings["steps"]))
        settings["context"] = min(settings["context"], settings["chunk"])
        normalize = bool(payload.get("normalize")) and self.normalizer_available
        return text, voice, settings, normalize

    def total_samples(self, frames):
        return max(0, frames - int(self.center_padding)) * self.hop_length

    def generate(self, text, voice, settings, normalize, emit, cancelled):
        """Run one streaming synthesis, calling ``emit(header, pcm_bytes)`` per window."""
        with self.lock:
            generator = self.model.generator
            saved = (
                generator.streaming_chunk_duration,
                generator.streaming_context_duration,
                generator.streaming_lookahead_duration,
            )
            started = time.perf_counter()
            try:
                generator.configure_streaming(settings["chunk"], settings["context"], settings["lookahead"])
                if normalize:
                    text = gbm.text_normalize(text)
                emit({"type": "accepted", "text": text, "voice": voice["id"], "settings": settings}, None)
                with torch.inference_mode():
                    batch = gbm.process_text(text, self.device, "vi")
                    stream = self.model.synthesise_stream(
                        batch["x"],
                        batch["x_lengths"],
                        n_timesteps=settings["steps"],
                        temperature=settings["temperature"],
                        spk_vectors=voice["speaker"],
                        style_vectors=voice["style"],
                        length_scale=1.0 / settings["speed"],
                        spk_guidance_scale=settings["guidance"],
                        style_guidance_scale=settings["guidance"],
                    )
                    # decode_stream drops the utterance length; tap it on the way through.
                    frames = {}

                    def tap(windows):
                        for window in windows:
                            frames.setdefault("total", int(window["utterance_lengths"][0]))
                            yield window

                    emitted = 0
                    index = 0
                    decode_started = time.perf_counter()
                    for chunk in decode_stream(tap(stream), self.vocoder):
                        if cancelled.is_set():
                            return
                        pcm = chunk["waveforms"][0].float().cpu().numpy().astype(np.float32, copy=False)
                        now = time.perf_counter()
                        total = self.total_samples(frames["total"])
                        header = {
                            "type": "chunk",
                            "index": index,
                            "start": emitted,
                            "samples": int(pcm.shape[0]),
                            "total": total,
                            "n_chunks": math.ceil(frames["total"] / generator.streaming_chunk_size),
                            "sample_rate": SAMPLE_RATE,
                            "gen_ms": round(chunk["cgl_ms"], 1),
                            "step_ms": round((now - decode_started) * 1000, 1),
                            "elapsed_ms": round((now - started) * 1000, 1),
                        }
                        emit(header, pcm.tobytes())
                        emitted += int(pcm.shape[0])
                        index += 1
                        decode_started = time.perf_counter()
                elapsed = time.perf_counter() - started
                audio_seconds = emitted / SAMPLE_RATE
                emit(
                    {
                        "type": "done",
                        "chunks": index,
                        "samples": emitted,
                        "elapsed_ms": round(elapsed * 1000, 1),
                        "rtf": round(elapsed / audio_seconds, 4) if audio_seconds else None,
                    },
                    None,
                )
            finally:
                generator.configure_streaming(*saved)
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()

    def warmup(self):
        voice = next(iter(self.voices.values()))
        settings = dict(self.defaults, steps=2)
        self.generate("xin chào.", voice, settings, False, lambda *_: None, threading.Event())


def build_app(engine: Engine) -> FastAPI:
    app = FastAPI(title="MoMoVoice Streaming Demo")
    app.mount("/static", StaticFiles(directory=DEMO_ROOT / "static"), name="static")

    @app.get("/")
    async def index():
        return FileResponse(DEMO_ROOT / "static" / "index.html")

    @app.get("/api/info")
    async def info():
        return JSONResponse(engine.info())

    @app.get("/voices/{voice_id}.flac")
    async def voice_audio(voice_id: str):
        voice = engine.voices.get(voice_id)
        if voice is None:
            raise HTTPException(status_code=404)
        return FileResponse(voice["audio_path"], media_type="audio/flac")

    @app.websocket("/ws")
    async def generate(websocket: WebSocket):
        await websocket.accept()
        cancelled = threading.Event()
        try:
            payload = await websocket.receive_json()
            try:
                request = engine.parse_request(payload)
            except ValueError as error:
                await websocket.send_json({"type": "error", "message": str(error)})
                await websocket.close()
                return
            if engine.lock.locked():
                await websocket.send_json({"type": "queued"})

            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()

            def emit(header, pcm):
                loop.call_soon_threadsafe(queue.put_nowait, (header, pcm))

            def worker():
                try:
                    engine.generate(*request, emit, cancelled)
                except Exception as error:  # surface model errors in the UI
                    emit({"type": "error", "message": f"{type(error).__name__}: {error}"}, None)
                finally:
                    emit(None, None)

            threading.Thread(target=worker, daemon=True).start()
            while True:
                header, pcm = await queue.get()
                if header is None:
                    break
                await websocket.send_text(json.dumps(header))
                if pcm is not None:
                    await websocket.send_bytes(pcm)
            await websocket.close()
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            cancelled.set()

    return app


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", required=True, help="CFM-Forcing MoMoVoice checkpoint.")
    parser.add_argument("--vocos-checkpoint", default="/home/user/workspace/vocos/pytorch_model.bin")
    parser.add_argument("--vocos-config", default=DEFAULT_VOCOS_CONFIG)
    parser.add_argument("--voices", default=DEMO_ROOT / "voices", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--default-steps", type=int, default=16)
    parser.add_argument("--default-guidance", type=float, default=2.0)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    return parser.parse_args()


def main():
    args = parse_args()
    engine = Engine(args)
    print("Warming up...")
    engine.warmup()
    print(f"Ready on http://{args.host}:{args.port}  ({engine.device}, {engine.checkpoint.name})")
    uvicorn.run(build_app(engine), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
