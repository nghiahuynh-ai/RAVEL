"use strict";

// Centered STFT frames use one continuous sample timeline, independent of chunks.
const FFT_SIZE = 1024;
const MEL_BANDS = 100;
let runId, hop, pending, received, nextFrame, filters;
const real = new Float64Array(FFT_SIZE);
const imag = new Float64Array(FFT_SIZE);
const power = new Float64Array(FFT_SIZE / 2 + 1);
const hann = Float64Array.from({ length: FFT_SIZE }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / FFT_SIZE));
const windowSum = hann.reduce((sum, value) => sum + value, 0);
const toMel = (hz) => 2595 * Math.log10(1 + hz / 700);

function reset(message) {
  runId = message.id;
  hop = message.hop;
  received = 0;
  nextFrame = 0;
  pending = new Float32Array(FFT_SIZE / 2); // zero padding before the first frame center
  const maxMel = toMel(message.sampleRate / 2);
  const edges = Array.from({ length: MEL_BANDS + 2 }, (_, i) => 700 * (10 ** (maxMel * i / (MEL_BANDS + 1) / 2595) - 1));
  filters = Array.from({ length: MEL_BANDS }, (_, band) => {
    const weights = [];
    for (let bin = 0; bin < power.length; bin++) {
      const hz = bin * message.sampleRate / FFT_SIZE;
      const weight = Math.max(0, Math.min(
        (hz - edges[band]) / (edges[band + 1] - edges[band]),
        (edges[band + 2] - hz) / (edges[band + 2] - edges[band + 1]),
      ));
      if (weight > 0) weights.push([bin, weight]);
    }
    return weights;
  });
}

function spectrum(offset) {
  for (let i = 0; i < FFT_SIZE; i++) {
    real[i] = (pending[offset + i] || 0) * hann[i];
    imag[i] = 0;
  }
  // In-place radix-2 FFT, then a one-sided power spectrum.
  for (let i = 1, j = 0; i < FFT_SIZE; i++) {
    let bit = FFT_SIZE >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) [real[i], real[j]] = [real[j], real[i]];
  }
  for (let size = 2; size <= FFT_SIZE; size *= 2) {
    const angle = -2 * Math.PI / size;
    const stepR = Math.cos(angle), stepI = Math.sin(angle);
    for (let start = 0; start < FFT_SIZE; start += size) {
      let wr = 1, wi = 0;
      for (let j = 0; j < size / 2; j++) {
        const a = start + j, b = a + size / 2;
        const tr = wr * real[b] - wi * imag[b];
        const ti = wr * imag[b] + wi * real[b];
        real[b] = real[a] - tr;
        imag[b] = imag[a] - ti;
        real[a] += tr;
        imag[a] += ti;
        const nextR = wr * stepR - wi * stepI;
        wi = wr * stepI + wi * stepR;
        wr = nextR;
      }
    }
  }
  for (let bin = 0; bin < power.length; bin++) {
    power[bin] = (real[bin] ** 2 + imag[bin] ** 2) * 4 / windowSum ** 2;
  }
}

function process(final = false) {
  const first = nextFrame;
  const count = final
    ? Math.max(0, Math.ceil(received / hop) - nextFrame)
    : Math.max(0, Math.floor((pending.length - FFT_SIZE) / hop) + 1);
  if (!count) return;
  const values = new Uint8Array(count * MEL_BANDS);
  for (let frame = 0; frame < count; frame++) {
    spectrum(frame * hop);
    for (let band = 0; band < MEL_BANDS; band++) {
      let energy = 0;
      for (const [bin, weight] of filters[band]) energy += power[bin] * weight;
      const db = 10 * Math.log10(Math.max(1e-12, energy));
      values[frame * MEL_BANDS + band] = Math.round(Math.min(1, Math.max(0, (db + 80) / 80)) * 255);
    }
  }
  nextFrame += count;
  pending = pending.slice(count * hop);
  self.postMessage({ id: runId, first, count, values }, [values.buffer]);
}

self.onmessage = ({ data }) => {
  if (data.type === "reset") return reset(data);
  if (data.id !== runId) return;
  if (data.type === "append") {
    const merged = new Float32Array(pending.length + data.pcm.length);
    merged.set(pending);
    merged.set(data.pcm, pending.length);
    pending = merged;
    received += data.pcm.length;
    process();
  } else if (data.type === "finish") process(true);
};
