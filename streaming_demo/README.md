# MoMoVoice Live — streaming demo

A browser demo of CFM-Forcing streaming synthesis. The FastAPI server generates
one window at a time, vocodes it with Vocos, and pushes each chunk to the page
over a WebSocket. The page starts playing as soon as the first chunk arrives.

```bash
# tts env; needs a CFM-Forcing checkpoint
python streaming_demo/server.py \
  --checkpoint logs/train/spk00-spk01-v1.0.0/runs/2026-10-03_16-11-33/step_1059999.ckpt \
  --device cuda:1 --port 7860
```

Open `http://<host>:7860/`. On the Coder workspace, forward port 7860, for example
with VS Code's *Ports* panel or `coder port-forward <workspace> --tcp 7860:7860`.

## What's on screen

- **Progress bar**: grey means not generated yet. Each arriving chunk animates in
  as a translucent red segment sized to its audio length. Played audio is solid
  red. Click or drag to seek within the generated part, and hover to see the time.
- **Waveform**: bars grow in chunk by chunk and turn red as they play.
- **Mel-spectrogram**: off by default; turn on **Show mel-spectrogram** below the
  waveform to enable it. Turning it off stops analysis. You can enable it during
  or after generation to visualize audio already received. When enabled, a
  heatmap of the generated PCM appears as chunks arrive,
  including when playback is paused. Low frequencies are at the bottom; brighter
  colors mean more energy. The white cursor follows playback; click the plot to
  seek. Analysis runs in a browser worker using a 1024-sample Hann window, the
  model's hop length, and 100 triangular HTK mel bands up to Nyquist. The fixed
  color range spans −80 to 0 dB relative to a full-scale sinusoid. Overlapping
  windows span chunk boundaries, and the final window is zero-padded.
- **Stats**: time to first chunk, chunks received, speed compared with real time,
  and compute time per window, where green means faster than real time.
- **Streaming settings**: chunk, context, lookahead, steps per window, voice
  guidance and speed. These apply to that request only. The diagram shows the
  window layout.

Keys: `space` plays or pauses, `←`/`→` skip 5 s. **Stop** cancels generation on
the server.

## Protocol (`/ws`)

The client sends one JSON request:
`{text, voice, chunk, context, lookahead, steps, guidance, speed, normalize}`.
The server replies with `accepted`, then a JSON `chunk` header followed by a
binary float32 PCM frame for each window, then `done` or `error`. If the GPU is
busy it sends `queued` first. Closing the socket cancels the generation.

## Voices

`voices/` holds 12 dolly-audio presets: speaker and style vectors plus the
reference clip. Run `build_voices.py` to regenerate them or to pick other voices
from `VOICES`.

Vietnamese text normalization needs a JDK (VnCoreNLP). Without one, the toggle is
shown as unavailable and text is synthesised as typed.
