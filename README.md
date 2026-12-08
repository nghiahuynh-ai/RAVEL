# MoMoVoice

MoMoVoice is a research-oriented text-to-speech toolkit for training and running conditional flow-matching acoustic models. It combines text conditioning with optional speaker and style vectors, then renders mel spectrograms to 24 kHz audio with Vocos.

The repository includes configurations for Vietnamese speech synthesis as well as English and multi-speaker experiments. It is intended for model development, controlled local inference, and reproducible experimentation—not as a hosted model service.

## What is included

- A conditional flow-matching TTS model implemented with PyTorch and Lightning.
- Optional speaker (256-dimensional by default) and style (512-dimensional by default) conditioning.
- Hydra configurations for training, evaluation, data preparation, and experiment tracking.
- A command-line interface for checkpoint-based synthesis.
- A Vietnamese-oriented generation script with text normalization support.
- Tools for speaker/style-vector extraction, mel-statistics calculation, duration extraction, and ONNX export.
- A vendored Vocos implementation for waveform generation.

## Requirements

- Python 3.10 or newer
- A C/C++ build toolchain for the Cython monotonic-alignment extension
- PyTorch compatible with the target CPU, CUDA, or Apple Silicon environment

The project selects CUDA when available, then Apple Metal Performance Shaders (MPS), and otherwise the CPU. For GPU installations, install the PyTorch wheel appropriate for the platform before installing this package. The pinned requirements target CUDA 12.8-compatible PyTorch wheels.

## Installation

Clone the repository and install it in an isolated environment:

```bash
git clone git@gitlab.com:momo-nlp-research/momovoice.git
cd momovoice

python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
```

On Windows, activate the virtual environment with `.venv\Scripts\activate` instead.

The editable installation compiles the local monotonic-alignment extension. If that step fails, first verify that a C/C++ compiler and the Python development headers are installed.

## Model artifacts

Checkpoints, datasets, speaker vectors, style vectors, and Vocos weights are deliberately not stored in this repository. Before inference, obtain:

1. A MoMoVoice Lightning checkpoint (`.ckpt`).
2. Compatible Vocos weights (`pytorch_model.bin`).
3. When the checkpoint uses conditioning, a speaker vector and/or style vector stored as one-dimensional `.npy` arrays.

The default Vocos configuration is included at `momovoice/vocos/configs/vocos-mel-24khz.yaml`. Supply another configuration with `--vocos-config` when the weights require it.

## Synthesis

Use `momovoice-tts` to synthesize English text with a locally available checkpoint and Vocos weights:

```bash
momovoice-tts \
  --checkpoint-path checkpoints/momovoice.ckpt \
  --vocos-checkpoint checkpoints/pytorch_model.bin \
  --text "Hello from MoMoVoice." \
  --output-folder outputs
```

Each request writes a WAV file, mel-spectrogram NumPy array, and spectrogram image to the output folder. Use `--file prompts.txt` to process one utterance per non-empty line.

### Conditioned synthesis

If the loaded checkpoint expects speaker or style conditioning, provide vectors that match its configured dimensions:

```bash
momovoice-tts \
  --checkpoint-path checkpoints/momovoice.ckpt \
  --vocos-checkpoint checkpoints/pytorch_model.bin \
  --speaker-vector vectors/speaker.npy \
  --style-vector vectors/style.npy \
  --text "A conditioned synthesis example." \
  --output-folder outputs
```

The CLI reports an actionable error when a required vector is missing or has an incompatible shape. The main synthesis controls are:

| Option | Default | Description |
| --- | ---: | --- |
| `--steps` | `10` | Number of ODE integration steps. |
| `--temperature` | `0.667` | Sampling temperature; must be non-negative. |
| `--speaking-rate` | `1.0` | Length scale; larger values produce slower speech. |
| `--cpu` | off | Disable CUDA/MPS and force CPU inference. |

Run `momovoice-tts --help` for the complete interface.

### Vietnamese generation

`generate_by_metadata.py` is the repository’s configurable Vietnamese synthesis entry point. It conditions on speaker and style vectors that were extracted beforehand:

```bash
python generate_by_metadata.py \
  --momovoice-checkpoint checkpoints/momovoice-vi.ckpt \
  --vocos-checkpoint checkpoints/pytorch_model.bin \
  --output-dir outputs/vi \
  --text "Xin chào, đây là MoMoVoice."
```

Pass `--text-file prompts.txt` to synthesise a whole file. Each non-empty line may be plain text, `source_path|text`, or `audio_path|speaker.npy|style.npy|text`; metadata rows use their own vectors and save under a dataset/split subfolder of `--output-dir`. Text is preserved by default; pass `--text-normalize` to normalize Vietnamese text before synthesis. Use `--device cuda:0`, `--device mps`, or `--device cpu` to choose a device explicitly.

`--batch-size N` synthesises N items per forward pass, which is worth roughly 2x on a mixed English filelist. Items are ordered by length first so each batch holds utterances of similar duration — every item in a batch is padded out to the longest one in it, so an unsorted batch spends most of its compute on padding. Pass `--no-length-bucketing` to keep file order instead. Output names come from the row, never from position, so batching changes only the order in which files appear. A batch that does not fit on the GPU is halved and retried rather than failed, so `--batch-size` can be set optimistically; the run reports how many batches had to be split. Note that the generator is batched but the vocoder still runs one item at a time, because Vocos takes no padding mask and would bleed a padded batch's fill value into the end of every shorter clip.

Batched output is close to, but not identical with, one-at-a-time output. The prenet's feed-forward convolutions are not padding-invariant — LayerNorm turns the zeroed padding into its own bias and a kernel-9 convolution mixes that into the last real phonemes, which self-attention then spreads over the whole utterance — so an item's features depend slightly on what is batched with it. Measured on the emilia length distribution at batch 12: phoneme features move 0.7% of RMS, total sentence duration 0.48% (worst case 2.5%), and the generated mel about 0.7 dB. Length bucketing shrinks this further by keeping padding small, and it is zero for the longest item in each batch. Keep the batch size fixed across runs whose numbers you intend to compare, and generate a baseline and its comparison the same way.

For paragraphs or other long inputs, use `generate_long_by_metadata.py` with the same model and conditioning arguments:

```bash
python generate_long_by_metadata.py \
  --momovoice-checkpoint checkpoints/momovoice-vi.ckpt \
  --vocos-checkpoint checkpoints/pytorch_model.bin \
  --output-dir outputs/vi-long \
  --speaker-vector vectors/speaker-000000010.npy \
  --style-vector vectors/style-000000000.npy \
  --text "Một đoạn văn dài cần được chia thành nhiều phần để tổng hợp..."
```

The script uses the current F5-TTS/Amphion punctuation-aware chunker with a configurable UTF-8 byte limit (`--max-chars`, default `135`), synthesizes each chunk, then writes one WAV per original input using a linear cross-fade (`--cross-fade-duration`, default `0.15`). Pass `--save-chunks` to retain the individual chunk WAVs. A plain `--text-file` is read as one continuous document and named after the file; pipe-delimited filelists keep the same per-row formats and output naming as `generate_by_metadata.py`.

### End-to-end generation from a reference prompt

`generate.py` takes the prompt itself rather than vectors extracted beforehand. Reference speech is
embedded with [w2v-BERT-2.0_SV](https://github.com/ZXHY-82/w2v-BERT-2.0_SV) for the speaker vector,
and reference speech *or* a written description of the delivery is embedded with CLSP for the style
vector:

```bash
python generate.py \
  --momovoice-checkpoint checkpoints/momovoice-vi.ckpt \
  --output-dir outputs/demo \
  --ref-audio prompts/speaker.wav \
  --text "Xin chào, đây là MoMoVoice."
```

`--ref-audio` conditions both the voice and the delivery. Split them with `--speaker-audio` and
`--style-audio`, or describe the delivery instead of prompting it with `--style-description "an
excited young woman speaking quickly"`. Both encoders default to the checkout and model published
for them — `../w2v-BERT-2.0_SV` and `yfyeung/CLSP` — and are overridden with `--speaker-repository`,
`--speaker-encoder-checkpoint`, `--speaker-encoder-config` and `--clsp-model-id`.

`--text-file` rows may be plain text, `ref_audio|text`, or `speaker_audio|style_audio|text`, and a
style field may be `text:<description of the delivery>` instead of a path. A row's own prompts take
precedence over the command line, so one file can hold a whole set of voice and style combinations;
rows are named after the clip they are conditioned on, with the line number appended when several
rows share one. Everything downstream of the vectors is `generate_by_metadata.py`'s, including
`--batch-size`, length bucketing and out-of-memory recovery, so both scripts produce the same audio
for the same conditioning. Generated audio is written straight into `--output-dir`.

Each distinct prompt is embedded once, whatever number of rows use it, and both encoders are
released before the generator runs. Pass `--save-vectors DIR` to keep the extracted vectors: they
are what `scripts/extract_speaker_vectors.py` and `scripts/extract_style_vectors.py` would have
written, so a later run can name them in a filelist or pass them to `generate_by_metadata.py`
directly.

### Sampling step sizes

Euler sampling uses uniform step sizes by default. Select the tapered scheduler
to take progressively smaller integration steps near the end of generation:

```bash
python generate_by_metadata.py \
  --momovoice-checkpoint checkpoints/momovoice-vi.ckpt \
  --vocos-checkpoint checkpoints/pytorch_model.bin \
  --output-dir outputs/tapered \
  --n-timesteps 16 \
  --sampling-scheduler tapered \
  --sampling-power 2 \
  --text "Xin chào, đây là MoMoVoice."
```

These options also work with `generate.py`, `generate_long_by_metadata.py`, and
the package CLI (which uses `--steps` for the step count). Both schedules use
Euler updates and exactly N steps from flow time 0 to 1. The tapered schedule is
`t_k = 1 - (1 - k / N)**p`, with step size `h_k = t_{k+1} - t_k`.
The exponent must be finite and at least 1: `p=1` gives uniform steps, and larger
values make later steps smaller. Step sizes are computed separately from the
sampling times to preserve small final increments.

Set `model.cfm.sampling_scheduler=tapered` and `model.cfm.sampling_power=2` in
Hydra configuration, or configure an already loaded checkpoint in Python:

```python
model.generator.configure_sampling(scheduler="tapered", power=2)
output = model.synthesise(x, x_lengths, n_timesteps=16, spk_vectors=speaker, style_vectors=style)
```

The schedule applies to full-sequence generation and every streaming window;
streaming prefixes stay frozen at flow time 1. Checkpoints without scheduler
settings retain uniform Euler sampling. Pass `--sampling-scheduler uniform`
to select that schedule explicitly. Per-run directories for tapered synthesis
include the schedule and exponent so they do not reuse a uniform run's outputs.

### Streaming generation

Select `--generation-mode streaming` (formerly `causal`) in any synthesis CLI.
The defaults are configurable in `configs/model/cfm/default.yaml` or per run:

```bash
python generate_by_metadata.py \
  --momovoice-checkpoint checkpoints/momovoice-vi.ckpt \
  --vocos-checkpoint checkpoints/pytorch_model.bin \
  --output-dir outputs/streaming \
  --generation-mode streaming \
  --streaming-chunk-duration 0.64 \
  --streaming-context-duration 0.32 \
  --streaming-lookahead-duration 0.32 \
  --text "Xin chào, đây là MoMoVoice."
```

Each interior window contains `[320 ms frozen context | 640 ms output | 320 ms lookahead]`.
Only the emitted 320 ms of context stays fixed at flow time 1. The entire
640 ms output and 320 ms lookahead advance from noise to mel. Lookahead is
provisional: the next window regenerates it with the newly available context,
matching the training schedule. Attention is bidirectional inside the bounded
window. Every output frame is emitted once; there is no KV cache.
`--n-timesteps` (CLI: `--steps`) applies to every window.

The first window has no left context. The last window clips unavailable lookahead
and emits the remaining generated frames without adding silence. Lookahead may
exceed the chunk duration. Durations round to the nearest mel frame: at 24 kHz / hop 256,
the defaults give exactly 60 output frames and 30
frames on each side (640 ms and 320 ms). Context cannot exceed chunk duration;
context and lookahead may each be zero.

Train or fine-tune with `model.cfm.mode=cfm_forcing` and
`model.cfm.train_schedule=streaming` (the default) or `mixed`. Each streaming
training batch uniformly draws a window length from
`model.cfm.streaming_training_window_sizes` in `configs/model/cfm/default.yaml`
(default: `[16, 32, 64, 128, 256]` mel frames) and partitions the full sequence
into consecutive chunks, retaining
the final partial chunk. Attention is bidirectional within each chunk and
blocked across chunks in both directions. Positional convolutions also stay
inside chunk boundaries. Every valid frame contributes to the loss; padding
is masked out. Frames in an utterance share a flow time. The duration settings
above control inference windows only. `mixed`
chooses streaming batches with `streaming_training_probability` (default 0.5).
Old serialized `causal` mode names and training probability migrate on load;
the old frame-based `causal_chunk_size` is replaced by the duration settings.
Older weights remain loadable but need evaluation/fine-tuning for this changed
attention and conditioning pattern.

`CFMForcingGenerator.stream(...)` yields mel chunks lazily from frame-aligned
conditions. `MoMoVoice.synthesise_stream(...)` yields acoustic dictionaries with
`mel`, `mel_lengths`, the full `window`, `utterance_lengths`, `sample_offset`,
`sample_rate`, and `hop_length`. MoMoVoice only generates mels; Vocos is an
independent consumer in `momovoice/vocos/streaming.py`. The frontend still consumes
the complete text before the first chunk:

```python
from momovoice.vocos.streaming import decode_stream

mel_chunks = model.synthesise_stream(
    x, x_lengths, n_timesteps=32, spk_vectors=speaker, style_vectors=style,
)
for chunk in decode_stream(mel_chunks, vocos):
    audio = chunk["waveforms"][0].float().cpu().numpy()
    # Send audio to your playback or transport layer here.
```

The independent decoder adds `waveforms` (one audio tensor per batch item; empty
while buffering or after an item finishes). Vocos consumes finalized output mels,
using a bounded buffer for its convolutional and iSTFT context. Provisional
model lookahead is revised before it reaches the vocoder. `sample_offset` gives
the emitted audio position; `mel_sample_offset` gives the acoustic chunk position.
Centered iSTFT produces `(total_frames - 1) * hop_length` samples; streaming
applies the one-hop reduction only at the utterance end, preserving that total.
The same vocoder buffering works with zero model context/lookahead.
Both `center` and `same` ISTFT heads are supported, with model/vocoder hop matching
checked. Each batch item is vocoded at its own valid length, without batch padding.

The CLIs, demo, and validation logging collect generated mels and then run Vocos
as a separate stage. For incremental audio delivery, compose `synthesise_stream`
with `decode_stream` as above. `MoMoVoice.synthesise` returns mels only, and its
`rtf` measures acoustic generation without vocoding.

Streaming runs also report chunk generation latency (CGL): the mean, standard
deviation, and p95 in milliseconds across successfully generated mel windows.
CGL measures window setup, noise sampling, all flow steps (including guidance),
and preparation of the next frozen prefix, with CUDA/MPS synchronization before
and after timing. It excludes text/frontend processing, Vocos, file I/O, final mel
concatenation, and time spent by consumers between iterator requests. First and
short final windows are included. With batching, each timing measures the entire
batch window and is counted once, without dividing by the number of utterances.
This is acoustic generation latency, not time to first playable audio.
`synthesise` exposes a streaming-only `cgl_ms` list; each `synthesise_stream` item
contains its own scalar `cgl_ms`, which the independent Vocos decoder preserves.

The bundled eight-layer Vocos backbone has a 27-frame receptive radius, plus the
iSTFT overlap. About 29 frames (~310 ms at 24 kHz / hop 256) on each side is a
conservative context budget for decoding an interior interval from identical
mels. The decoder determines this budget from the actual vocoder convolutions.
It retains about 310 ms of finalized future mel before emitting an interior
interval. With 640 ms acoustic chunks, the first audio segment is about 331 ms,
followed by 640 ms segments; the final segment flushes the remainder. Smaller
acoustic chunks may initially yield empty PCM until enough finalized mel is
available. The buffer retains at most two context budgets between calls, and
clips context at utterance endpoints. This gives neighboring decodes the same
finalized mel overlap. Small numerical differences between window shapes remain.

This is a reasonable bounded-context baseline. Related work such as
[StreamFlow](https://arxiv.org/abs/2506.23986) also uses local past/future context,
although its architecture differs. The exact 320/640/320 ms choice needs listening
tests: a short prefix may lose prosodic continuity. An interior window evaluates 2 seconds
of frames per emitted second (attention cost is not linear). Measure time to first
chunk and real-time factor; a 640 ms output chunk does not imply 640 ms
of wall-clock latency.

For a follow-up experiment, compare smaller 320–500 ms output chunks with the
same context/lookahead and matching training. Test a short waveform crossfade if
joins remain audible after tuning Vocos context. Compare boundary clicks, intelligibility, speaker
consistency, first-chunk latency, and real-time factor against parallel synthesis.

### Classifier-free guidance

MoMoVoice conditions on two vectors, and each can be guided on its own at sampling time.
`--spk-guidance-scale` pushes the sample towards the prompt's voice and `--style-guidance-scale`
towards its delivery; both default to `1.0`, which leaves the model's own prediction alone. They
work in `generate.py`, `generate_by_metadata.py`, `generate_long_by_metadata.py` and `momovoice-tts`:

```bash
python generate.py \
  --momovoice-checkpoint checkpoints/momovoice-vi.ckpt \
  --output-dir outputs/demo \
  --speaker-audio prompts/speaker.wav \
  --style-description "an excited young woman speaking quickly" \
  --spk-guidance-scale 1.5 \
  --style-guidance-scale 3.0 \
  --text "Xin chào, đây là MoMoVoice."
```

Guidance re-runs the generator under several conditionings per schedule step and extrapolates away
from the ones that are missing a condition, so it costs forward passes: one per step at `1.0, 1.0`,
two while the two scales agree, and three when they differ. Raising a scale sharpens adherence to
that condition but eventually pushes the sample off the data distribution, so treat `1.0` to `3.0`
as the working range and listen before going further. Durations come from the conditional frontend
and are settled before the first step, so guidance changes how an utterance sounds, never how long
it is.

Only a checkpoint trained with condition dropout can be guided; anything else raises an error
naming the setting to turn on. Sampling such a checkpoint at scale `1.0` is exactly what it was
before guidance existed, down to the bit.

## Training

Training is configured through Hydra. The included Vietnamese experiment is `spk00_f_hcm`; it expects data paths and statistics configured in [`configs/data/spk00_f_hcm.yaml`](configs/data/spk00_f_hcm.yaml).

```bash
python momovoice/train.py experiment=spk00_f_hcm
```

Before launching a run, update the selected data configuration with the paths to the training and validation file lists. A file list contains four pipe-separated fields per row, optionally followed by raw WER and MOS scores:

```text
/absolute/path/audio.wav|/absolute/path/speaker.npy|/absolute/path/style.npy|transcript text
/absolute/path/audio.wav|/absolute/path/speaker.npy|/absolute/path/style.npy|transcript text|0.12|4.3
```

Speaker and style arrays must be finite, one-dimensional NumPy arrays. Their dimensions must agree with `model.spk_emb_dim` and `model.style_emb_dim` in [`configs/model/momovoice.yaml`](configs/model/momovoice.yaml).

This branch enables [RW-Route](docs/rw_route.md) by default:
`model.rw_route.enabled=true`, `model.quality_weighting.enabled=true`, and
`method=eawm`. Two linear velocity heads share the DiT backbone. Each reward
has its own EAWM weight `w_k = r_k * exp(beta * A_k)`, using
`r_I = clip(1 - WER, 0, 1)` and `r_Q = clip((MOS - 1) / 4, 0, 1)`.
Advantages use each reward's distributed minibatch mean and population
variance; the default `beta` is `1.0`. The WER/MOS loss coefficients both
default to `1.0`, summing the two head losses without averaging. No floor,
sigmoid, weight clipping, or weight normalization is applied to the EAWM weights.
Training requires six-column metadata; unweighted validation also accepts
four-column metadata. Duration and alignment losses retain their usual weights.

Select reward experts with `model.rw_route.experts.wer` and
`model.rw_route.experts.mos` (both default to `true`). Set `mos=false` for a
WER-only model or `wer=false` for a MOS-only model. A disabled expert has no
projection or loss. Only enabled scores are required: keep the six-column
order and leave the unused score blank (`...|0.12|` or `...||4.3`). A single
expert supplies the full inference velocity automatically. At least one
expert must stay enabled. See [expert configuration](docs/rw_route.md#choose-reward-experts).

Inference supports `non-blending` (`intel` or `nat`), `constant-blending`
(`gamma`), `hard-switching` (`tau`), `linear-blend` (`tau`), and `exp-blend`
(`tau`, `kappa`). Select with `--rw-route-strategy` in the generation CLIs or
the Streamlit playground's **Reward head sampling** control. The default
`exp-blend` uses `g(t) = sigmoid(2*kappa*(tau-t))`, with `tau=0.5` and `kappa=4`,
preserving the original gate. For linear/exponential blending, `tau` is the
50/50 crossover. No gate training or inference-time reward scores are needed.
See [RW-Route options and examples](docs/rw_route.md#inference-and-validation)
for all flags, formulas, per-call Python overrides, and checkpoint behavior.

Set `model.quality_weighting.use_reward_factor=false` to use
`w = exp(beta * A)` instead. Rewards still determine advantages; the direct
reward multiplier becomes `1`. The default `true` preserves `r * exp(beta * A)`.
Set `model.quality_weighting.exponential_input=reward` to use each normalized
reward `r_k` in the exponent instead of its advantage. This independently
selects `r * exp(beta * r)` or `exp(beta * r)` according to the factor switch;
the default `exponential_input=advantage` preserves the existing behavior.

Set `model.rw_route.enabled=false`, `model.quality_weighting.wer_weight=0.4`,
and `model.quality_weighting.mos_weight=0.6` for the original
[single-head EAWM baseline](docs/eawm.md), which weights one loss using the
combined reward `r = 0.4*r_I + 0.6*r_Q`. PAWM additionally requires
`model.quality_weighting.method=pawm`.
[MIRO reward conditioning](docs/miro.md) is retained but disabled by default;
enable it with `model.reward_conditioning.enabled=true` only after setting
`model.rw_route.enabled=false` and `model.quality_weighting.enabled=false`.

### Per-speaker text cleaners

Multispeaker data can select a cleaner from the audio and speaker-vector paths
without changing the four-field file-list format. Set a default pipeline and add
speaker-specific overrides to the data configuration:

```yaml
cleaners: [vietnamese_cleaners]
speaker_cleaners:
  SPK00: [vietnamese_sgn_cleaners]
  SPK01: [vietnamese_hn_cleaners]
  "*/SPK02/*": [vietnamese_sgn_cleaners]
```

`vietnamese_hn_cleaners` is the Hanoi pipeline and
`vietnamese_sgn_cleaners` is the Saigon pipeline. The default
`vietnamese_cleaners` is a hybrid: it preserves Hanoi phonemes except that the
`d`, `r`, and `tr` onsets use their Saigon pronunciations.

A key can be an exact speaker-vector path, a directory name in either path, or a
shell-style glob over either full path. Exact speaker-vector paths take priority;
an unmatched speaker uses `cleaners`. Multiple matching rules are allowed when
they select the same pipeline and rejected when they disagree. New speakers can
therefore share an existing dialect pipeline, while a new dialect only requires
a cleaner function and another configuration entry.

### Preparing conditioning vectors

Generate the embedding files referenced by a file list before training:

```bash
python scripts/extract_speaker_vectors.py \
  --filelist data/filelists/train.txt \
  --repository-path /path/to/w2v-BERT-2.0_SV \
  --checkpoint /path/to/model_lmft_0.14.pth \
  --config /path/to/train.yaml \
  --batch-size 8 \
  --device cuda

python scripts/extract_style_vectors.py \
  --filelist data/filelists/train.txt \
  --batch-size 8 \
  --device cuda
```

The speaker extractor requires a compatible checkout, checkpoint, and configuration from [w2v-BERT-2.0_SV](https://github.com/ZXHY-82/w2v-BERT-2.0_SV). The style extractor obtains its CLSP model on first use. Both commands preserve existing target files unless `--overwrite` is supplied.
Both support `--batch-size` (default `1`); lower it if the selected device runs out of memory.

The style extractor embeds audio by default. To embed a text description with CLSP's text encoder instead, pass `--source text` with a JSONL metadata file; each filelist entry embeds the `caption` of the row whose `style_npy` equals its style path. A metadata file holds one kind of description, so pass `test-global.jsonl` or `test-finegrained.jsonl` (with its matching filelist) to choose between global and fine-grained captions. Entries without a matching caption are reported and skipped.

```bash
python scripts/extract_style_vectors.py \
  --filelist /astro/nghiahuynh/data/FCaps-filelists/test-finegrained.txt \
  --source text \
  --metadata /astro/nghiahuynh/data/FCaps-filelists/metadata/test-finegrained.jsonl \
  --batch-size 8 \
  --device cuda
```

### Masking aligned phoneme features

New training runs enable `model.phoneme_masking` in
[`configs/model/momovoice.yaml`](configs/model/momovoice.yaml). The generator receives a
learned mask vector in place of selected aligned feature vectors. Sequence length,
duration supervision, alignment supervision, target mels, and the acoustic loss mask
stay intact. Validation and all synthesis paths use the complete condition.

| Option | Default | Description |
| --- | ---: | --- |
| `enabled` | `true` | Enable training-only partial masking. |
| `ratio` | `0.2` | Fraction of valid mel frames masked in a selected item, rounded down; must be in `[0, 1)`. |
| `probability` | `0.8` | Probability of masking an item; the remaining 20% stay clean. |
| `mode` | `boundary` | `frame`, `span`, or `boundary`. |
| `span_frames` | `4` | Nominal span width in mel frames, at least two; unused in `frame` mode. |

`frame` selects individual positions uniformly without replacement. `span` groups
positions using randomly scored short spans. `boundary` prioritizes spans crossing
transitions in the training alignment, then fills any remaining budget with ordinary
spans. It also falls back to ordinary spans in crops containing no transitions.
Adjacent spans can merge, and the last selected span can be truncated to meet the
frame budget. Alignment transitions include inserted blank tokens. The ratio counts
frames after any training crop, not phonemes or feature channels; at the defaults,
about 16% of all valid training frames are masked on average, with rounding and
utterance lengths affecting the realized proportion. At least one valid frame per
item is retained. No phoneme CFG or inference masking is introduced.

For controlled comparisons, append these overrides to your existing training command:

```bash
# Baseline (no new parameters or random draws)
model.phoneme_masking.enabled=false

# Individual-frame baseline or ordinary spans
model.phoneme_masking.mode=frame
model.phoneme_masking.mode=span

# Boundary spans with alternative frame ratios
model.phoneme_masking.mode=boundary model.phoneme_masking.ratio=0.1
model.phoneme_masking.mode=boundary model.phoneme_masking.ratio=0.3
```

Compare ratios `0.0`, `0.1`, `0.2`, and `0.3` with the same data, training budget,
and synthesis settings. Keep complete conditioning at inference. Evaluate normal
speech and small boundary perturbations preserving total duration; report WER/CER,
omissions/repetitions, and listener preference for rhythm. Masking regularizes
alignment dependence; it does not make the duration predictor stochastic.

Old checkpoints without `phoneme_masking` load with it disabled. To enable it when
fine-tuning an old checkpoint, use `pretrained_ckpt=/path/to/model.ckpt
pretrained_ckpt_strict=false ckpt_path=null` with the new training config. This
warm-starts existing weights and initializes the mask vector to zero. Use `ckpt_path`
only to resume a run with matching masking settings and optimizer parameter groups.

### Training for classifier-free guidance

Guidance needs the model to know what it predicts *without* a condition, so training replaces one
with a learned null vector for part of each batch. Three probabilities in
[`configs/model/momovoice.yaml`](configs/model/momovoice.yaml) control it:

| Option | Default | Description |
| --- | ---: | --- |
| `spk_drop_prob` | `0.1` | Probability of dropping the speaker condition for a training item. |
| `style_drop_prob` | `0.1` | The same for the style condition, drawn independently. |
| `joint_drop_prob` | `0.1` | Probability of dropping both at once. |

`joint_drop_prob` earns its place: a guided step extrapolates from the branch with *neither*
condition, and independent draws would produce that combination only `spk_drop_prob *
style_drop_prob` of the time — one item in a hundred at the defaults, too few to learn the field
the guidance is measured against.

A dropped condition is absent everywhere it would otherwise enter: the frontend stops mixing it
into the phoneme features and the generator stops adding it to the flow-time embedding, each with
its own learned null vector. The alignment and the duration predictor keep both conditions, because
a guided sample never drops them either — it takes its frame grid from the conditional frontend and
guides only the acoustics. Set all three to `0` to train exactly as before; the null vectors are
only created for a condition a run actually drops, so a model trained that way carries no extra
weights and its checkpoints keep loading unchanged.

Turning guidance on for an existing checkpoint adds those vectors, which makes it an architecture
migration rather than a resume: warm-start it with `load_pretrained_weights`, which reports and
skips what does not match, and fine-tune until the null vectors have settled.

### Other experiments

Additional configurations are available under [`configs/experiment`](configs/experiment), including `ljspeech`, `ljspeech_min_memory`, `ljspeech_from_durations`, `multispeaker`, and `spk00-spk01`. Launch any of them with the same pattern:

```bash
python momovoice/train.py experiment=<experiment-name>
```

## Precomputed durations

Training uses MAS by default. To train with precomputed phoneme durations instead, store
each utterance's durations as `durations/<audio-stem>.npy` under the audio dataset root
and enable `load_durations: true` in the data configuration. The durations must have one
value per input phoneme and sum to the mel-spectrogram length.

Use `momovoice-tts-get-durations` with a trained model to extract MAS durations.

## ONNX export and inference

Install the optional runtime dependencies:

```bash
pip install onnx onnxruntime
# Use onnxruntime-gpu instead when GPU inference is required.
```

Export the acoustic model:

```bash
python -m momovoice.onnx.export \
  checkpoints/momovoice.ckpt \
  artifacts/momovoice.onnx \
  --n-timesteps 5
```

The number of integration steps is fixed when the model is exported. Add `--embed-vocos --vocos-checkpoint checkpoints/pytorch_model.bin` to emit waveform audio directly from the exported graph. Otherwise, inference writes mel arrays unless an external Vocos ONNX model is supplied:

```bash
python -m momovoice.onnx.infer \
  artifacts/momovoice.onnx \
  --text "Hello from ONNX." \
  --output-dir outputs/onnx
```

Use `--gpu` only with a GPU-enabled ONNX Runtime installation.

## Development

Run the standard test suite with:

```bash
make test
```

Useful project commands are listed by `make help`. Formatting is managed through the project’s pre-commit configuration.

## License and acknowledgements

This repository is distributed under the [MIT License](LICENSE). It builds on the MoMoVoice research architecture and incorporates Vocos under its included MIT license. The implementation also draws on established open-source work in flow-based speech synthesis, monotonic alignment, PyTorch Lightning, and Hydra.
