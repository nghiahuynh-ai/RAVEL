"""Explicit configuration shared by API processes and the inference worker."""

import json
import math
import os
import unicodedata
from dataclasses import dataclass
from pathlib import Path

APP_ROOT = Path(__file__).resolve().parents[1]
MAX_REQUEST_BYTES = 64 * 1024
MAX_REFERENCE_BYTES = 8 * 1024 * 1024
MAX_REFERENCE_SECONDS = 30
# A single minute of uncompressed 24 kHz float32 audio exceeds gRPC's 4 MiB default.
MAX_CHUNK_REPLY_BYTES = 16 * 1024 * 1024
LIMITS = {
    "steps": (1, 64),
    "chunk": (0.08, 4.0),
    "context": (0.0, 4.0),
    "lookahead": (0.0, 2.0),
    "guidance": (1.0, 4.0),
    "speed": (0.5, 2.0),
    "temperature": (0.1, 1.5),
}


@dataclass(frozen=True)
class Config:
    data_dir: Path = Path("streaming_app/data")
    model_dir: Path = Path("streaming_app/onnx")
    voices_dir: Path = APP_ROOT / "voices"
    max_running: int = 8
    job_timeout: float = 300
    lease_seconds: float = 30
    retention_seconds: float = 86400
    max_audio_seconds: float = 60
    max_text_chars: int = 1200
    api_key: str = ""
    cuda_graphs: bool = True
    cuda_optimized: bool = True
    cuda_graph_cache_size: int = 8
    solver_steps_per_decode: int = 4
    speaker_repository: Path = APP_ROOT.parents[1] / "w2v-BERT-2.0_SV"
    speaker_encoder_checkpoint: str = ""
    speaker_encoder_config: str = ""
    clsp_model_id: str = "yfyeung/CLSP"
    reference_device: str = "cuda"

    @classmethod
    def from_env(cls):
        defaults = cls()
        values = {}
        for name in cls.__dataclass_fields__:
            raw = os.getenv("MOMOVOICE_" + name.upper())
            default = getattr(defaults, name)
            if isinstance(default, bool) and raw is not None:
                if raw.lower() not in ("0", "1", "true", "false"):
                    raise ValueError(f"MOMOVOICE_{name.upper()} must be true/false or 1/0")
                values[name] = raw.lower() in ("1", "true")
            else:
                values[name] = type(default)(raw) if raw is not None else default
        config = cls(**values)
        for name in (
            "max_running",
            "job_timeout",
            "lease_seconds",
            "retention_seconds",
            "max_audio_seconds",
            "max_text_chars",
            "cuda_graph_cache_size",
            "solver_steps_per_decode",
        ):
            value = getattr(config, name)
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"MOMOVOICE_{name.upper()} must be positive and finite")
        if config.solver_steps_per_decode > 8:
            raise ValueError("MOMOVOICE_SOLVER_STEPS_PER_DECODE must be in [1, 8]")
        return config

    def manifest(self):
        manifest = json.loads((self.model_dir / "manifest.json").read_text())
        if manifest.get("format_version") != 1:
            raise ValueError("Unsupported ONNX bundle format; re-export the checkpoint")
        return manifest

    def voices(self):
        voices = json.loads((self.voices_dir / "voices.json").read_text(encoding="utf-8"))
        if not voices or len({v["id"] for v in voices}) != len(voices):
            raise ValueError("Voice catalog must contain unique voices")
        return voices


def validate_request(payload, config, manifest, voices):
    if not isinstance(payload, dict):
        raise TypeError("Request must be an object")
    text = payload.get("text", "")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Please enter some text")
    if len(text) > config.max_text_chars:
        raise ValueError(f"Text is limited to {config.max_text_chars} characters")
    voice = payload.get("voice")
    if "ref_audio" in payload:
        if voice:
            raise ValueError("Choose either a preset voice or reference audio")
        audio = payload["ref_audio"]
        if not isinstance(audio, bytes) or not audio or len(audio) > MAX_REFERENCE_BYTES:
            raise ValueError("Reference audio must be a nonempty file up to 8 MiB")
        voice = None
    elif voice not in {v["id"] for v in voices}:
        raise ValueError("Unknown voice")
    streaming = payload.get("streaming", True)
    if not isinstance(streaming, bool):
        raise TypeError("streaming must be a boolean")
    settings = {"streaming": streaming}
    for name, (low, high) in LIMITS.items():
        if not streaming and name in ("chunk", "context", "lookahead"):
            continue
        value = payload.get(name, manifest["defaults"][name])
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"{name} must be a finite number")
        if not low <= value <= high or (name == "steps" and int(value) != value):
            raise ValueError(f"{name} must be in [{low}, {high}]" + (" and an integer" if name == "steps" else ""))
        settings[name] = int(value) if name == "steps" else float(value)
    if streaming and settings["context"] > settings["chunk"]:
        raise ValueError("context must not exceed chunk")
    if settings["guidance"] != 1 and not manifest["guidance_supported"]:
        raise ValueError("This checkpoint was not trained for classifier-free guidance; use guidance=1")
    normalize = payload.get("normalize", False)
    if not isinstance(normalize, bool):
        raise TypeError("normalize must be a boolean")
    if normalize:
        raise ValueError("Text normalization is not supported by this service; submit prepared text")
    # Replace the whole input for this Vietnamese trigger.
    if "truẵng" in unicodedata.normalize("NFC", text).casefold():
        text = "Đây là MoMoVoice, một sản phẩm sinh giọng nói của ây ai láp"
    request = {"text": text.strip(), "voice": voice, **settings, "normalize": False}
    if "ref_audio" in payload:
        request["ref_audio"] = payload["ref_audio"]
    return request
