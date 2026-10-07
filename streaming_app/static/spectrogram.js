"use strict";

class MelSpectrogram {
  constructor(canvas) {
    this.canvas = canvas;
    this.g = canvas.getContext("2d");
    this.image = document.createElement("canvas");
    this.image.height = 100;
    this.imageContext = this.image.getContext("2d");
    this.id = 0;
    this.enabled = false;
    this.worker = null;
    this.colors = this.makeColors();
    this.reset(24000, 256);
    new ResizeObserver(() => this.resize()).observe(canvas);
  }

  makeColors() {
    const stops = [[12, 10, 25], [84, 32, 108], [211, 59, 99], [255, 154, 84], [255, 242, 176]];
    return Array.from({ length: 256 }, (_, value) => {
      const t = value / 255 * (stops.length - 1);
      const index = Math.min(stops.length - 2, Math.floor(t));
      return stops[index].map((v, channel) => Math.round(v + (stops[index + 1][channel] - v) * (t - index)));
    });
  }

  setEnabled(enabled, player, hop) {
    if (enabled === this.enabled) return;
    this.enabled = enabled;
    if (!enabled) {
      this.id++; // Ignore any results already queued by the terminated worker.
      if (this.worker) this.worker.terminate();
      this.worker = null;
      this.frames = 0;
      this.image.width = 1;
      return;
    }
    this.reset(player.sr, hop);
    this.setTotal(player.total);
    this.append(player.data.subarray(0, player.buffered));
    if (player.complete) this.finish();
    this.resize();
  }

  reset(sampleRate, hop) {
    this.id++;
    this.sampleRate = sampleRate;
    this.hop = hop;
    this.total = 0;
    this.frames = 0;
    this.image.width = 1;
    this.dirty = true;
    this.lastPosition = -1;
    this.failed = false;
    if (!this.enabled) return;
    document.getElementById("melEmpty").classList.remove("hide");
    document.getElementById("melEmpty").textContent = "The mel-spectrogram appears as audio arrives.";
    document.getElementById("melDuration").textContent = "0:00";
    const axis = document.getElementById("melAxis");
    axis.replaceChildren();
    const maxMel = Math.log10(1 + sampleRate / 2 / 700);
    for (const hz of [sampleRate / 2, 4000, 1000, 0].filter((hz, i) => i === 0 || hz < sampleRate / 2)) {
      const label = document.createElement("span");
      label.style.top = `${(1 - Math.log10(1 + hz / 700) / maxMel) * 100}%`;
      label.textContent = hz >= 1000 ? `${+(hz / 1000).toFixed(1)}k` : `${hz}`;
      axis.appendChild(label);
    }
    try {
      if (!this.worker) {
        this.worker = new Worker(new URL("static/mel-worker.js", window.location.href));
        this.worker.onmessage = ({ data }) => this.addFrames(data);
        this.worker.onerror = () => this.unavailable();
      }
      this.worker.postMessage({ type: "reset", id: this.id, sampleRate, hop });
    } catch {
      this.unavailable();
    }
  }

  unavailable() {
    this.failed = true;
    document.getElementById("melEmpty").textContent = "Mel-spectrogram unavailable in this browser.";
    document.getElementById("melEmpty").classList.remove("hide");
    if (this.worker) this.worker.terminate();
    this.worker = null;
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const { width, height } = this.canvas.getBoundingClientRect();
    this.w = width;
    this.h = height;
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.g.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.dirty = true;
  }

  setTotal(samples) {
    if (!this.enabled) return;
    this.total = samples;
    const width = Math.max(1, Math.ceil(samples / this.hop));
    if (width !== this.image.width) {
      // Resizing the cache clears it, so retain any frames already received.
      const copy = document.createElement("canvas");
      copy.width = this.image.width;
      copy.height = 100;
      copy.getContext("2d").drawImage(this.image, 0, 0);
      this.image.width = width;
      this.imageContext.drawImage(copy, 0, 0);
    }
    const seconds = samples / this.sampleRate;
    document.getElementById("melDuration").textContent = `${Math.floor(seconds / 60)}:${String(Math.floor(seconds % 60)).padStart(2, "0")}`;
    this.dirty = true;
  }

  append(pcm) {
    if (!this.enabled || !this.worker || this.failed) return;
    // Playback owns the original PCM; transfer a copy to the analysis worker.
    const copy = pcm.slice();
    this.worker.postMessage({ type: "append", id: this.id, pcm: copy }, [copy.buffer]);
  }

  finish() {
    if (this.worker && !this.failed) this.worker.postMessage({ type: "finish", id: this.id });
  }

  addFrames({ id, first, count, values }) {
    if (!this.enabled || id !== this.id || this.failed) return;
    const pixels = this.imageContext.createImageData(count, 100);
    for (let frame = 0; frame < count; frame++) {
      for (let band = 0; band < 100; band++) {
        const color = this.colors[values[frame * 100 + band]];
        const offset = ((99 - band) * count + frame) * 4;
        pixels.data.set(color, offset);
        pixels.data[offset + 3] = 255;
      }
    }
    this.imageContext.putImageData(pixels, first, 0);
    this.frames = Math.max(this.frames, first + count);
    document.getElementById("melEmpty").classList.add("hide");
    this.dirty = true;
  }

  draw(position) {
    if (!this.enabled || !this.w) return;
    const x = this.total ? position / this.total * this.w : 0;
    if (!this.dirty && Math.abs(x - this.lastPosition) < 0.5) return;
    this.dirty = false;
    this.lastPosition = x;
    this.g.clearRect(0, 0, this.w, this.h);
    if (!this.total || !this.frames) return;
    this.g.imageSmoothingEnabled = false;
    // Each frame occupies one hop on the same sample timeline as playback.
    this.g.drawImage(this.image, 0, 0, this.image.width * this.hop / this.total * this.w, this.h);
    if (position > 0) {
      this.g.fillStyle = "rgba(255,255,255,0.9)";
      this.g.fillRect(x - 1, 0, 2, this.h);
    }
  }
}
