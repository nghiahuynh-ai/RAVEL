"""Adapt CFM integration to SGLang's continuous prefill/decode scheduler.

Prompt bytes identify a durable inference attempt. Token 0 means more solver
work, token 1 means finished. These are internal control tokens, never speech
tokens or public results. The learned frontend, velocity and vocoder execute
exclusively through ONNX Runtime. This model has no PyTorch learned weights.
"""

import json
import logging
import os

import torch
from torch import nn

from streaming_app.service.config import Config
from streaming_app.service.onnx_runtime import OnnxRuntime
from streaming_app.service.store import JobStore

LOG = logging.getLogger(__name__)
CONTINUE_TOKEN = 0
EOS_TOKEN = 1


def encode_attempt(job_id, attempt):
    return [byte + 2 for byte in json.dumps([job_id, attempt], separators=(",", ":")).encode()]


def decode_attempt(tokens):
    # SGLang may prefill a retracted request together with its generated control tokens.
    raw = bytes(token - 2 for token in tokens if token >= 2)
    job_id, attempt = json.loads(raw)
    return job_id, attempt


class MoMoVoiceOnnxForCausalLM(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.service_config = Config.from_env()
        self.store = JobStore(self.service_config)
        # CUDA_VISIBLE_DEVICES establishes the device namespace for both runtimes.
        provider = os.getenv("MOMOVOICE_ONNX_PROVIDER", "CUDAExecutionProvider")
        self.runtime = OnnxRuntime(self.service_config, self.store, provider=provider)
        self.runtime.warmup()
        self.states = {}
        self.slots = {}

    @torch.no_grad()
    def forward(self, input_ids, positions, forward_batch, **kwargs):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        slots = forward_batch.req_pool_indices.cpu().tolist()
        if forward_batch.forward_mode.is_extend():
            ids = input_ids.cpu().tolist()
            offset = 0
            for slot, length in zip(slots, forward_batch.extend_seq_lens_cpu):
                tokens = ids[offset : offset + length]
                offset += length
                try:
                    job_id, attempt = decode_attempt(tokens)
                except (ValueError, TypeError):
                    # Profiling batches do not carry real durable job identities.
                    self.slots.pop(slot, None)
                    continue
                identity = (job_id, attempt)
                self.slots[slot] = identity
                if identity not in self.states:
                    try:
                        state = self.runtime.prepare(job_id, attempt)
                        if state is not None:
                            self.states[identity] = state
                    except Exception:
                        LOG.exception("Failed to prepare synthesis job %s", job_id)
                        self.store.finish(
                            job_id,
                            attempt,
                            error="Text or voice preparation failed; check worker logs",
                        )
        elif forward_batch.forward_mode.is_decode():
            active = [
                self.states[self.slots[slot]]
                for slot in slots
                if slot in self.slots and self.slots[slot] in self.states
            ]
            # The solver is not autoregressive token decoding. Amortize
            # SGLang's sampling/IPC overhead over a bounded number of Euler
            # steps while still admitting new prefills between short turns.
            for _ in range(self.service_config.solver_steps_per_decode):
                if not active:
                    break
                finished = self.runtime.step(active)
                for identity in list(self.states):
                    if identity[0] in finished:
                        del self.states[identity]
                active = [state for state in active if state.job_id not in finished]
        # Drop cancelled/expired states even when a request has been retracted.
        live = self.store.active_attempts(self.states)
        for identity in list(self.states):
            if identity not in live:
                del self.states[identity]
        logits = torch.full(
            (len(slots), self.config.vocab_size),
            -float("inf"),
            dtype=torch.float32,
            device=input_ids.device,
        )
        for row, slot in enumerate(slots):
            token = CONTINUE_TOKEN if self.slots.get(slot) in self.states else EOS_TOKEN
            logits[row, token] = 0
        return LogitsProcessorOutput(next_token_logits=logits)

    def load_weights(self, weights):
        # The constructor loads ONNX graph weights. SGLang has no HF tensors to load.
        return set()


EntryClass = MoMoVoiceOnnxForCausalLM
