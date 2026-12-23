"use strict";

const $ = (id) => document.getElementById(id);
const SAMPLE_TEXTS = [
  { label: "Lời chào", text: "Xin chào! Đây là bản trình diễn chế độ phát trực tuyến của MoMoVoice. Âm thanh được tạo ra và phát ngay theo từng đoạn nhỏ, nên bạn không cần chờ cả câu hoàn tất mới bắt đầu nghe." },
  { label: "Hà Nội", text: "Sáng nay trời Hà Nội se lạnh, những cơn gió đầu mùa thổi nhẹ qua hàng cây ven hồ Gươm, mang theo mùi hoa sữa thoang thoảng khắp các con phố nhỏ." },
  { label: "Cổ tích", text: "Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven sông, có một cậu bé rất thích nghe ông kể chuyện cổ tích. Mỗi tối, khi trăng lên cao, hai ông cháu lại ngồi bên hiên nhà, kể cho nhau nghe về những vùng đất xa xôi." },
  { label: "Tin tức", text: "phó chủ tịch quốc hội nguyễn đức kiên nhấn mạnh tuy được hình thành từ uỷ ban kinh tế và ngân sách của quốc hội khoá mười một , nhưng tách ra thành hai uỷ ban không có nghĩa là công việc ít đi mà đòi hỏi phải hoạt động rộng hơn , sâu sát hơn , hiệu quả hơn theo đúng quy định của hiến pháp và pháp luật ." },
  { label: "Thanh toán", text: "bạn đã thanh toán thành công , một trăm mười một ngàn đồng . cảm ơn bạn đã sử dụng dịch vụ ." },
];
const AVATAR_GRADIENTS = [
  ["#ff1f4b", "#a3127a"], ["#ff8a3d", "#ff1f4b"], ["#7b3cff", "#ff1f4b"], ["#00c2a8", "#246bff"],
  ["#ffb547", "#ff5c7a"], ["#246bff", "#7b3cff"], ["#ff5c7a", "#7b3cff"], ["#3ddc97", "#00a2ff"],
];

const fmt = (seconds) => {
  if (!isFinite(seconds) || seconds < 0) seconds = 0;
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, "0")}`;
};
const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v));
const hash = (s) => [...s].reduce((h, c) => (h * 31 + c.charCodeAt(0)) >>> 0, 7);
const initials = (name) => name.split(/\s+/).map((w) => w[0]).join("").slice(0, 2).toUpperCase();
const paintAvatar = (el, name) => {
  const [a, b] = AVATAR_GRADIENTS[hash(name) % AVATAR_GRADIENTS.length];
  el.style.background = `linear-gradient(140deg, ${a}, ${b})`;
  el.style.color = "white";
  el.textContent = initials(name);
};

/* ===================================================================
 * StreamPlayer: gapless playback of audio that is still arriving.
 * Samples land in one growing Float32Array. While playing, every newly
 * buffered range is scheduled back-to-back on the Web Audio clock. If the
 * play head catches up with the generator, the timeline is shifted so the
 * next chunk starts as soon as it arrives (a "buffering" stall).
 * =================================================================== */
class StreamPlayer {
  constructor() {
    this.ctx = null;
    this.sources = new Set();
    this.reset(24000);
  }

  ensureContext(sampleRate) {
    if (this.ctx && this.ctx.sampleRate !== sampleRate && this.ctxRate !== sampleRate) {
      this.ctx.close();
      this.ctx = null;
    }
    if (!this.ctx) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      try {
        this.ctx = new Ctx({ sampleRate, latencyHint: "interactive" });
      } catch {
        this.ctx = new Ctx();
      }
      this.ctxRate = sampleRate;
      this.gain = this.ctx.createGain();
      this.analyser = this.ctx.createAnalyser();
      this.analyser.fftSize = 512;
      this.analyser.smoothingTimeConstant = 0.75;
      this.gain.connect(this.analyser);
      this.analyser.connect(this.ctx.destination);
      this.freq = new Uint8Array(this.analyser.frequencyBinCount);
      this.wave = new Uint8Array(this.analyser.fftSize);
    }
    if (this.ctx.state === "suspended") this.ctx.resume();
  }

  reset(sampleRate) {
    this.stopSources();
    this.sr = sampleRate;
    this.data = new Float32Array(0);
    this.total = 0;
    this.buffered = 0;
    this.complete = false;
    this.end = Infinity;
    this.playing = false;
    this.pausedAt = 0;
    this.anchorPos = 0;
    this.anchorTime = 0;
    this.scheduledUntil = 0;
    this.lastPos = 0;
  }

  setTotal(samples) {
    if (samples > this.data.length) {
      const grown = new Float32Array(samples);
      grown.set(this.data.subarray(0, this.buffered));
      this.data = grown;
    }
    this.total = samples;
  }

  append(start, pcm) {
    const end = start + pcm.length;
    if (end > this.data.length) this.setTotal(end);
    this.data.set(pcm, start);
    this.buffered = Math.max(this.buffered, end);
    if (this.playing) this.schedule();
  }

  finish(endSamples) {
    this.complete = true;
    this.end = endSamples;
  }

  stopSources() {
    for (const src of this.sources) {
      try { src.stop(); } catch { /* already stopped */ }
      src.disconnect();
    }
    this.sources.clear();
  }

  schedule() {
    if (!this.ctx || this.scheduledUntil >= this.buffered) return;
    const now = this.ctx.currentTime;
    const start = this.scheduledUntil;
    let when = this.anchorTime + (start - this.anchorPos) / this.sr;
    if (when < now + 0.025) {
      // Underrun: the generator fell behind. Re-anchor so this chunk starts now.
      const shift = now + 0.05 - when;
      this.anchorTime += shift;
      when += shift;
    }
    const length = this.buffered - start;
    const buffer = this.ctx.createBuffer(1, length, this.sr);
    buffer.copyToChannel(this.data.subarray(start, this.buffered), 0);
    const src = this.ctx.createBufferSource();
    src.buffer = buffer;
    src.connect(this.gain);
    src.onended = () => this.sources.delete(src);
    src.start(when);
    this.sources.add(src);
    this.scheduledUntil = this.buffered;
  }

  position() {
    if (!this.playing || !this.ctx) return this.pausedAt;
    const raw = this.anchorPos + (this.ctx.currentTime - this.anchorTime) * this.sr;
    const pos = clamp(raw, this.anchorPos, Math.min(this.buffered, this.end));
    this.lastPos = Math.max(this.lastPos, pos);
    return this.lastPos;
  }

  isBuffering() {
    return this.playing && !this.complete && this.position() >= this.buffered - this.sr * 0.01;
  }

  hasEnded() {
    return this.complete && this.position() >= Math.min(this.end, this.buffered) - 1;
  }

  play(from) {
    this.ensureContext(this.sr);
    let pos = from ?? this.pausedAt;
    if (this.complete && pos >= Math.min(this.end, this.buffered) - 1) pos = 0;
    this.stopSources();
    this.playing = true;
    this.anchorPos = pos;
    this.lastPos = pos;
    this.anchorTime = this.ctx.currentTime + 0.04;
    this.scheduledUntil = pos;
    this.schedule();
  }

  pause() {
    this.pausedAt = this.position();
    this.playing = false;
    this.stopSources();
  }

  seek(samples) {
    const target = clamp(Math.round(samples), 0, this.buffered);
    if (this.playing) this.play(target);
    else this.pausedAt = target;
  }

  level() {
    if (!this.analyser || !this.playing) return 0;
    this.analyser.getByteTimeDomainData(this.wave);
    let sum = 0;
    for (const v of this.wave) sum += ((v - 128) / 128) ** 2;
    return Math.sqrt(sum / this.wave.length);
  }

  spectrum() {
    if (!this.analyser) return null;
    this.analyser.getByteFrequencyData(this.freq);
    return this.freq;
  }

  toWav() {
    const n = Math.min(this.buffered, this.end);
    const view = new DataView(new ArrayBuffer(44 + n * 2));
    const str = (o, s) => [...s].forEach((c, i) => view.setUint8(o + i, c.charCodeAt(0)));
    str(0, "RIFF"); view.setUint32(4, 36 + n * 2, true); str(8, "WAVE"); str(12, "fmt ");
    view.setUint32(16, 16, true); view.setUint16(20, 1, true); view.setUint16(22, 1, true);
    view.setUint32(24, this.sr, true); view.setUint32(28, this.sr * 2, true);
    view.setUint16(32, 2, true); view.setUint16(34, 16, true); str(36, "data"); view.setUint32(40, n * 2, true);
    for (let i = 0; i < n; i++) view.setInt16(44 + i * 2, clamp(this.data[i], -1, 1) * 0x7fff, true);
    return new Blob([view], { type: "audio/wav" });
  }
}

/* ===================================================================
 * Waveform: SoundCloud-style bars that grow in as chunks arrive.
 * =================================================================== */
class Waveform {
  constructor(canvas) {
    this.canvas = canvas;
    this.g = canvas.getContext("2d");
    this.bar = 4;
    this.reset();
    new ResizeObserver(() => this.resize()).observe(canvas);
  }

  reset() {
    this.total = 0;
    this.peaks = new Float32Array(0);
    this.arrived = new Float64Array(0);
  }

  resize() {
    const dpr = window.devicePixelRatio || 1;
    const { width, height } = this.canvas.getBoundingClientRect();
    this.w = width;
    this.h = height;
    this.canvas.width = Math.round(width * dpr);
    this.canvas.height = Math.round(height * dpr);
    this.g.setTransform(dpr, 0, 0, dpr, 0, 0);
    this.n = Math.max(1, Math.floor(width / this.bar));
    if (this.total && this.player) this.rebuild();
  }

  setTotal(total, player) {
    this.total = total;
    this.player = player;
    this.rebuild();
  }

  rebuild() {
    this.peaks = new Float32Array(this.n);
    this.arrived = new Float64Array(this.n);
    if (this.player.buffered) this.add(0, this.player.buffered, 1);
  }

  add(start, end, stamp = performance.now()) {
    if (!this.total) return;
    const data = this.player.data;
    const per = this.total / this.n;
    const first = Math.floor(start / per);
    const last = Math.min(this.n - 1, Math.floor((end - 1) / per));
    for (let b = first; b <= last; b++) {
      const lo = Math.max(start, Math.floor(b * per));
      const hi = Math.min(end, Math.floor((b + 1) * per));
      let peak = 0;
      for (let i = lo; i < hi; i++) {
        const v = Math.abs(data[i]);
        if (v > peak) peak = v;
      }
      this.peaks[b] = Math.max(this.peaks[b], peak);
      if (!this.arrived[b]) this.arrived[b] = stamp;
    }
  }

  draw(pos, buffered) {
    const { g, w, h } = this;
    if (!w) return;
    g.clearRect(0, 0, w, h);
    const mid = h / 2;
    const per = this.total / this.n;
    const now = performance.now();
    const played = g.createLinearGradient(0, 0, 0, h);
    played.addColorStop(0, "#ff6a88");
    played.addColorStop(0.5, "#ff1f4b");
    played.addColorStop(1, "#ff6a88");
    for (let b = 0; b < this.n; b++) {
      const x = b * this.bar + 1;
      const startSample = b * per;
      if (!this.total || startSample >= buffered || !this.arrived[b]) {
        g.fillStyle = "rgba(255,255,255,0.10)";
        g.fillRect(x, mid - 1, this.bar - 2, 2);
        continue;
      }
      const t = this.arrived[b] ? clamp((now - this.arrived[b]) / 420, 0, 1) : 1;
      const grow = 1 - Math.pow(1 - t, 3);
      const amp = Math.min(1, Math.pow(this.peaks[b], 0.75) * 1.3);
      const bh = Math.max(2, amp * (h * 0.84) * grow);
      g.fillStyle = startSample < pos ? played : `rgba(255, 92, 122, ${0.30 + 0.25 * (1 - t)})`;
      g.fillRect(x, mid - bh / 2, this.bar - 2, bh);
    }
    if (this.total && pos > 0) {
      const px = (pos / this.total) * w;
      g.fillStyle = "rgba(255,255,255,0.9)";
      g.shadowColor = "#ff1f4b";
      g.shadowBlur = 12;
      g.fillRect(px - 1, 6, 2, h - 12);
      g.shadowBlur = 0;
    }
  }
}

/* ===================================================================
 * App
 * =================================================================== */
const state = {
  info: null,
  voice: null,
  preset: null,
  ws: null,
  generating: false,
  run: null,
};
const player = new StreamPlayer();
const wave = new Waveform($("wave"));
const mel = new MelSpectrogram($("mel"));
const previewAudio = new Audio();
const sliderIds = ["chunk", "context", "lookahead", "steps", "guidance", "speed"];

async function init() {
  buildSamples();
  buildEq();
  bindSliders();
  bindPlayer();
  $("streaming").addEventListener("change", updateStreamingMode);
  updateStreamingMode();
  $("showMel").checked = false;
  $("showMel").addEventListener("change", () => {
    const enabled = $("showMel").checked;
    $("melSection").hidden = !enabled;
    mel.setEnabled(enabled, player, state.info ? state.info.hop_length : 256);
  });
  $("text").value = SAMPLE_TEXTS[0].text;
  updateCount();
  $("text").addEventListener("input", updateCount);
  $("refChoose").addEventListener("click", () => $("refAudio").click());
  $("refAudio").addEventListener("change", chooseReference);
  $("refPreview").addEventListener("click", () => togglePreview(state.voice, $("refPreview")));
  $("refRemove").addEventListener("click", () => selectVoice(state.preset.voice, state.preset.card));
  $("generate").addEventListener("click", () => (state.generating ? stopGeneration() : startGeneration()));
  try {
    const res = await fetch("api/info");
    state.info = await res.json();
    applyInfo(state.info);
  } catch (err) {
    $("modelPill").classList.add("err");
    $("modelText").textContent = "Server unreachable";
  }
  requestAnimationFrame(frame);
}

function applyInfo(info) {
  $("modelPill").classList.add("ok");
  const step = info.step ? `step ${info.step.toLocaleString()}` : info.checkpoint;
  $("modelText").textContent = `${step} · ${info.device}`;
  $("foot").textContent = `MoMoVoice · ${info.checkpoint} · CFM-Forcing streaming · Vocos ${info.sample_rate / 1000} kHz`;
  $("text").maxLength = info.max_text_chars;
  updateCount();
  const d = info.defaults;
  $("chunk").value = d.chunk;
  $("context").value = d.context;
  $("lookahead").value = d.lookahead;
  $("steps").value = d.steps;
  $("guidance").value = d.guidance;
  $("speed").value = d.speed;
  sliderIds.forEach((id) => paintSlider($(id)));
  updateWindowViz();
  buildVoices(info.voices);
  $("refChoose").disabled = !info.max_reference_bytes;
  // batch.js may still be loading; it applies state.info itself when it starts.
  if (typeof batchApplyInfo === "function") batchApplyInfo(info);
}

function updateCount() {
  const max = state.info ? state.info.max_text_chars : 1200;
  $("charCount").textContent = `${$("text").value.length} / ${max}`;
}

function buildSamples() {
  const box = $("samples");
  for (const sample of SAMPLE_TEXTS) {
    const chip = document.createElement("button");
    chip.className = "chip";
    chip.textContent = sample.label;
    chip.title = sample.text;
    chip.addEventListener("click", () => {
      $("text").value = sample.text;
      updateCount();
    });
    box.appendChild(chip);
  }
}

function orderVoices(voices) {
  const priority = new Map([
    "calm-woman", "confident-woman", "reliable-man", "whimsical-girl", "wise-scholar",
  ].map((id, index) => [id, index]));
  return [...voices].sort((a, b) =>
    (priority.get(a.id) ?? priority.size) - (priority.get(b.id) ?? priority.size));
}

function buildVoices(voices) {
  const box = $("voices");
  box.innerHTML = "";
  orderVoices(voices).forEach((voice, i) => {
    const card = document.createElement("div");
    card.className = "voice";
    card.tabIndex = 0;
    card.innerHTML = `
      <div class="avatar"></div>
      <div><div class="voice-name"></div><div class="voice-meta">${voice.duration.toFixed(1)}s ref</div></div>
      <button class="preview" title="Preview reference"><svg viewBox="0 0 24 24" class="ico fill"><path d="M8 5.5v13l11-6.5z"/></svg></button>`;
    paintAvatar(card.querySelector(".avatar"), voice.name);
    card.querySelector(".voice-name").textContent = voice.name;
    card.title = voice.text;
    card.addEventListener("click", () => selectVoice(voice, card));
    card.addEventListener("keydown", (e) => e.key === "Enter" && selectVoice(voice, card));
    const btn = card.querySelector(".preview");
    btn.addEventListener("click", (e) => {
      e.stopPropagation();
      togglePreview(voice, btn);
    });
    box.appendChild(card);
    if (i === 0) selectVoice(voice, card);
  });
}

function selectVoice(voice, card) {
  if (state.voice?.url) {
    stopPreview();
    URL.revokeObjectURL(state.voice.url);
  }
  state.voice = voice;
  if (card) state.preset = { voice, card };
  const uploaded = Boolean(voice.file);
  $("reference").classList.toggle("selected", uploaded);
  $("refName").textContent = uploaded ? voice.file.name : "Upload reference audio";
  $("refHint").textContent = uploaded
    ? "Using this voice and style · Click to replace"
    : `WAV, FLAC or MP3 · 1–${state.info.max_reference_seconds} s · Up to ${state.info.max_reference_bytes / 1048576} MiB`;
  $("refPreview").hidden = $("refRemove").hidden = !uploaded;
  document.querySelectorAll(".voice").forEach((el) => el.classList.toggle("selected", el === card));
}

function chooseReference() {
  const file = $("refAudio").files[0];
  $("refAudio").value = ""; // Allow choosing the same file again.
  if (!file) return;
  if (!file.size || file.size > state.info.max_reference_bytes || !/\.(wav|flac|mp3)$/i.test(file.name)) {
    return showError("Choose a nonempty WAV, FLAC or MP3 file up to 8 MiB.");
  }
  hideError();
  stopPreview();
  selectVoice({ id: "reference", name: "Reference audio", file, url: URL.createObjectURL(file) });
}

const PLAY_ICON = '<svg viewBox="0 0 24 24" class="ico fill"><path d="M8 5.5v13l11-6.5z"/></svg>';
const STOP_ICON = '<svg viewBox="0 0 24 24" class="ico fill"><rect x="7" y="7" width="10" height="10" rx="2"/></svg>';

function stopPreview() {
  previewAudio.pause();
  document.querySelectorAll(".preview").forEach((b) => { b.classList.remove("on"); b.innerHTML = PLAY_ICON; });
}

function togglePreview(voice, btn) {
  const same = previewAudio.dataset.voice === voice.id && !previewAudio.paused;
  stopPreview();
  if (same) return;
  claimAudio("preview");
  previewAudio.src = voice.url || `voices/${voice.id}.flac`;
  previewAudio.dataset.voice = voice.id;
  previewAudio.play().catch((error) => {
    if (error.name === "AbortError") return;
    stopPreview();
    showError("Could not play this reference in your browser.");
  });
  btn.classList.add("on");
  btn.innerHTML = STOP_ICON;
  previewAudio.onended = stopPreview;
}

function buildEq() {
  for (let i = 0; i < 14; i++) $("eq").appendChild(document.createElement("i"));
}

function paintSlider(input) {
  const pct = ((input.value - input.min) / (input.max - input.min)) * 100;
  input.style.setProperty("--fill", `${pct}%`);
  const out = $(`${input.id}Out`);
  const v = Number(input.value);
  out.textContent = {
    chunk: `${Math.round(v * 1000)} ms`,
    context: `${Math.round(v * 1000)} ms`,
    lookahead: `${Math.round(v * 1000)} ms`,
    steps: `${v}`,
    guidance: `${v.toFixed(1)}×`,
    speed: `${v.toFixed(2)}×`,
  }[input.id];
}

function bindSliders() {
  for (const id of sliderIds) {
    $(id).addEventListener("input", () => {
      if (id === "chunk" && Number($("context").value) > Number($("chunk").value)) {
        $("context").value = $("chunk").value;
        paintSlider($("context"));
      }
      if (id === "context" && Number($("context").value) > Number($("chunk").value)) {
        $("context").value = $("chunk").value;
      }
      paintSlider($(id));
      updateWindowViz();
    });
  }
}

function updateWindowViz() {
  const c = Number($("context").value);
  const k = Number($("chunk").value);
  const l = Number($("lookahead").value);
  $("wvContext").style.flexGrow = c || 0.0001;
  $("wvChunk").style.flexGrow = k;
  $("wvLook").style.flexGrow = l || 0.0001;
  $("wvContextLabel").textContent = `${Math.round(c * 1000)} ms`;
  $("wvChunkLabel").textContent = `${Math.round(k * 1000)} ms`;
  $("wvLookLabel").textContent = `${Math.round(l * 1000)} ms`;
  $("wvSteps").textContent = $("steps").value;
}

function updateStreamingMode() {
  const streaming = $("streaming").checked;
  $("advanced").classList.toggle("full-utterance", !streaming);
  $("modeHint").textContent = streaming ? "Receive audio chunk by chunk" : "Receive the complete recording at once";
  if (!state.run) $("timelineWrap").hidden = !streaming;
}

function generationSettings() {
  const streaming = $("streaming").checked;
  const ids = streaming ? sliderIds : ["steps", "guidance", "speed"];
  return { streaming, ...Object.fromEntries(ids.map((id) => [id, Number($(id).value)])) };
}

/* ---------------- generation ---------------- */
function startGeneration() {
  const text = $("text").value.trim();
  const voice = state.voice;
  if (!text) return showError("Please enter some text first.");
  if (!voice) return showError("Pick a voice first.");
  hideError();
  stopPreview();

  const settings = generationSettings();
  const sampleRate = state.info ? state.info.sample_rate : 24000;
  player.reset(sampleRate);
  player.ensureContext(sampleRate); // inside the click gesture, so autoplay is allowed
  wave.reset();
  mel.reset(sampleRate, state.info ? state.info.hop_length : 256);
  $("segments").innerHTML = "";
  $("timelineWrap").hidden = !settings.streaming;
  $("timeline").querySelectorAll(".tl-bar").forEach((el) => el.remove());
  $("waveEmpty").classList.remove("hide");
  $("waveEmpty").textContent = voice.file ? "Uploading reference audio…" : "Preparing audio…";
  ["sTtfa", "sRtf", "sThroughput", "sAudio"].forEach((id) => ($(id).textContent = "—"));
  $("sAudioSub").textContent = "generated";
  $("sRtfSub").textContent = "worker time ÷ audio";
  $("sThroughputSub").textContent = "audio ÷ worker time";
  $("download").disabled = true;
  $("play").disabled = true;
  paintAvatar($("nowAvatar"), voice.name);
  $("nowTitle").textContent = voice.name;
  $("transcript").hidden = true;

  const run = {
    voiceId: voice.id, streaming: settings.streaming, started: performance.now(),
    chunks: 0, nChunks: 0, total: 0, header: null, done: false, segments: [],
  };
  state.run = run;
  setGenerating(true);

  const url = new URL("ws", window.location.href);
  url.protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  state.ws = ws;
  ws.onopen = () => {
    ws.send(JSON.stringify({
      text,
      ...(voice.file ? { ref_audio: true } : { voice: voice.id }),
      ...settings,
    }));
    if (voice.file) ws.send(voice.file);
  };
  ws.onmessage = (event) => {
    if (state.run !== run || run.done) return;
    if (typeof event.data === "string") {
      const msg = JSON.parse(event.data);
      if (msg.type === "chunk") run.header = msg;
      else if (msg.type === "accepted") onAccepted(msg);
      else if (msg.type === "queued") $("waveEmpty").textContent = voice.file
        ? "Preparing speaker and style…" : "Queued: the GPU is busy with another request…";
      else if (msg.type === "done") onDone(run, msg);
      else if (msg.type === "error") { showError(msg.message); finishRun(run, true); }
    } else if (run.header) {
      onChunk(run, run.header, new Float32Array(event.data));
      run.header = null;
    }
  };
  ws.onerror = () => { if (state.run === run && !run.done) showError("Connection to the server failed."); };
  ws.onclose = () => { if (state.run === run && !run.done) finishRun(run, true); };
}

function stopGeneration() {
  const run = state.run;
  if (state.ws) state.ws.close();
  if (run) finishRun(run, true);
}

function onAccepted(msg) {
  if (state.run.streaming) state.run.chunkMs = msg.settings.chunk * 1000;
  $("waveEmpty").textContent = state.run.streaming ? "Waiting for the first chunk…" : "Generating the full recording…";
  const box = $("transcript");
  box.hidden = false;
  box.innerHTML = "<b>Speaking:</b> ";
  box.appendChild(document.createTextNode(msg.text));
}

function onChunk(run, h, pcm) {
  const first = run.chunks === 0;
  if (first) {
    run.total = h.total;
    run.nChunks = h.n_chunks;
    player.setTotal(h.total);
    wave.setTotal(h.total, player);
    mel.setTotal(h.total);
    $("waveEmpty").classList.add("hide");
    $("tTot").textContent = fmt(h.total / h.sample_rate);
  }
  player.append(h.start, pcm);
  wave.add(h.start, h.start + pcm.length);
  mel.append(pcm);
  run.chunks += 1;
  addSegment(run, h.start, pcm.length);
  if (run.streaming) addTimelineBar(h, pcm.length, run.chunkMs);
  const audioSec = (h.start + pcm.length) / h.sample_rate;
  setStat("sAudio", `${audioSec.toFixed(1)} s`);
  $("sAudioSub").textContent = run.streaming
    ? `of ${(run.total / h.sample_rate).toFixed(1)} s · ${run.chunks}/${run.nChunks} chunks`
    : "full recording";
  if (audioSec > 0) showRates(h.elapsed_ms / 1000 / audioSec, false);
  if (pcm.length && !run.startedAudio) {
    run.startedAudio = true;
    setStat("sTtfa", `${Math.round(h.elapsed_ms)} ms`);
    $("play").disabled = false;
    if ($("autoplay").checked && !player.playing) { claimAudio("main"); player.play(0); }
  }
}

function onDone(run, msg) {
  run.done = true;
  player.finish(msg.samples);
  mel.finish();
  if (msg.samples !== run.total && msg.samples > 0) {
    run.total = msg.samples;
    player.setTotal(msg.samples);
    wave.setTotal(msg.samples, player);
    mel.setTotal(msg.samples);
    layoutSegments(run);
    $("tTot").textContent = fmt(msg.samples / player.sr);
  }
  if (msg.rtf > 0) showRates(msg.rtf, true);
  $("download").disabled = msg.samples === 0;
  setGenerating(false);
}

function finishRun(run, interrupted) {
  if (run.done) return;
  run.done = true;
  player.finish(player.buffered);
  mel.finish();
  $("download").disabled = player.buffered === 0;
  if (interrupted && run.chunks === 0) {
    $("waveEmpty").textContent = "Generation stopped.";
    if (!mel.failed) $("melEmpty").textContent = "Generation stopped.";
  }
  setGenerating(false);
}

// Both come from the worker clock (admission to latest chunk), excluding
// network, gateway and queueing. For one request, throughput = 1 / RTF.
function showRates(rtf, final) {
  const set = final ? setStat : (id, value) => ($(id).textContent = value);
  const scope = final ? "overall" : "so far";
  set("sRtf", rtf.toFixed(3));
  $("sRtfSub").textContent = `worker time ÷ audio, ${scope}`;
  set("sThroughput", `${(1 / rtf).toFixed(1)}×`);
  $("sThroughputSub").textContent = `real time, ${scope}`;
}

function setGenerating(on) {
  state.generating = on;
  $("generate").classList.toggle("running", on);
  $("generateLabel").textContent = on ? "Stop" : "Generate";
}

function addSegment(run, start, length) {
  const seg = document.createElement("div");
  seg.className = "seg";
  seg.dataset.start = start;
  seg.dataset.length = length;
  seg.style.left = `${(start / run.total) * 100}%`;
  $("segments").appendChild(seg);
  run.segments.push(seg);
  // Two frames so the browser commits width:0 before transitioning to the real length.
  requestAnimationFrame(() => requestAnimationFrame(() => {
    seg.style.width = `${(length / run.total) * 100}%`;
  }));
}

function layoutSegments(run) {
  for (const seg of run.segments) {
    seg.style.left = `${(seg.dataset.start / run.total) * 100}%`;
    seg.style.width = `${(seg.dataset.length / run.total) * 100}%`;
  }
}

function addTimelineBar(h, samples, chunkMs) {
  // Compare against the nominal chunk: the final window is short but costs a full window's steps.
  const audioMs = (samples / h.sample_rate) * 1000;
  const ratio = h.step_ms / (chunkMs || audioMs || 1);
  const bar = document.createElement("div");
  bar.className = "tl-bar" + (ratio > 1 ? " slow" : "");
  bar.style.height = `${clamp(ratio / 2, 0.04, 1) * 100}%`;
  bar.title = `chunk ${h.index + 1}: ${Math.round(h.step_ms)} ms compute, ${Math.round(audioMs)} ms audio (${ratio.toFixed(2)}× of a chunk)`;
  $("timeline").appendChild(bar);
}

function setStat(id, value) {
  const el = $(id);
  el.textContent = value;
  el.classList.remove("flash");
  void el.offsetWidth;
  el.classList.add("flash");
}

function showError(message) {
  $("error").textContent = message;
  $("error").hidden = false;
}
function hideError() { $("error").hidden = true; }

/* ---------------- player controls ---------------- */
// One audible source at a time: the main stream, a voice preview or a batching lane.
function claimAudio(owner) {
  window.dispatchEvent(new CustomEvent("momo:audio", { detail: owner }));
}
window.addEventListener("momo:audio", (e) => {
  if (e.detail !== "main" && player.playing) player.pause();
  if (e.detail !== "preview") stopPreview();
});

function togglePlay() {
  if (!player.buffered) return;
  if (player.playing) player.pause();
  else { claimAudio("main"); player.play(); }
}

function bindPlayer() {
  $("play").addEventListener("click", togglePlay);
  $("back").addEventListener("click", () => player.seek(player.position() - 5 * player.sr));
  $("fwd").addEventListener("click", () => player.seek(player.position() + 5 * player.sr));
  $("download").addEventListener("click", () => {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(player.toWav());
    a.download = `momovoice-${state.run?.voiceId || "stream"}.wav`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  });

  const bar = $("progress");
  let dragging = false;
  let dragFrac = 0;
  const fracAt = (e) => {
    const r = bar.getBoundingClientRect();
    return clamp((e.clientX - r.left) / r.width, 0, 1);
  };
  const hover = (e) => {
    const frac = fracAt(e);
    const total = player.total;
    $("hoverFill").style.width = `${frac * 100}%`;
    const tip = $("tooltip");
    tip.style.left = `${frac * 100}%`;
    if (!total) { tip.textContent = "No audio yet"; tip.classList.add("locked"); return; }
    const sample = frac * total;
    const locked = sample > player.buffered;
    tip.textContent = locked ? `${fmt(sample / player.sr)} · not generated yet` : fmt(sample / player.sr);
    tip.classList.toggle("locked", locked);
  };
  bar.addEventListener("pointermove", (e) => {
    hover(e);
    if (dragging) dragFrac = fracAt(e);
  });
  bar.addEventListener("pointerdown", (e) => {
    if (!player.total) return;
    dragging = true;
    dragFrac = fracAt(e);
    bar.classList.add("dragging");
    bar.setPointerCapture(e.pointerId);
  });
  const release = () => {
    if (!dragging) return;
    dragging = false;
    bar.classList.remove("dragging");
    player.seek(dragFrac * player.total);
  };
  bar.addEventListener("pointerup", release);
  bar.addEventListener("pointercancel", release);
  bar.dragState = () => (dragging ? dragFrac : null);

  for (const id of ["wave", "mel"]) $(id).addEventListener("click", (e) => {
    if (!player.total) return;
    const r = e.currentTarget.getBoundingClientRect();
    player.seek(((e.clientX - r.left) / r.width) * player.total);
  });

  document.addEventListener("keydown", (e) => {
    if (["TEXTAREA", "INPUT"].includes(document.activeElement.tagName)) return;
    if (e.code === "Space") { e.preventDefault(); togglePlay(); }
    if (e.code === "ArrowLeft") player.seek(player.position() - 5 * player.sr);
    if (e.code === "ArrowRight") player.seek(player.position() + 5 * player.sr);
  });
}

/* ---------------- render loop ---------------- */
function frame() {
  const run = state.run;
  if (player.playing && player.hasEnded()) {
    player.pause();
    player.pausedAt = Math.min(player.end, player.buffered);
  }
  const total = player.total;
  const drag = $("progress").dragState ? $("progress").dragState() : null;
  const pos = drag !== null ? Math.min(drag * total, player.buffered) : player.position();
  const frac = total ? pos / total : 0;
  $("played").style.width = `${frac * 100}%`;
  $("thumb").style.left = `${frac * 100}%`;
  $("progress").classList.toggle("active", player.playing);
  $("tCur").textContent = fmt(pos / player.sr);

  const generating = state.generating && run && !run.done;
  const frontier = $("frontier");
  frontier.classList.toggle("on", generating && player.buffered > 0);
  frontier.style.left = `${total ? (player.buffered / total) * 100 : 0}%`;

  wave.draw(pos, player.buffered);
  mel.draw(pos);

  const playBtn = $("play");
  playBtn.classList.toggle("playing", player.playing);
  $("playIcon").innerHTML = player.playing
    ? '<rect x="6.5" y="5" width="4" height="14" rx="1.2"/><rect x="13.5" y="5" width="4" height="14" rx="1.2"/>'
    : '<path d="M8 5.5v13l11-6.5z"/>';
  const level = player.level();
  $("ring").style.setProperty("--level", (1 + Math.min(0.35, level * 2.2)).toFixed(3));

  const spec = player.playing ? player.spectrum() : null;
  $("eq").classList.toggle("idle", !spec);
  const bars = $("eq").children;
  for (let i = 0; i < bars.length; i++) {
    const v = spec ? spec[Math.floor(2 + i * 4.5)] / 255 : 0;
    bars[i].style.height = `${3 + v * 27}px`;
  }

  let pill = "Idle";
  let cls = "";
  let eyebrow = "Ready";
  if (player.isBuffering()) { pill = "Buffering…"; cls = "buf"; eyebrow = "Buffering"; }
  else if (generating) {
    pill = run.chunks ? `Generating ${run.chunks}/${run.nChunks}` : "Preparing…";
    cls = "gen";
    eyebrow = run.streaming ? (player.playing ? "Playing · streaming" : "Streaming") : "Generating";
  } else if (player.playing) { pill = "Playing"; cls = "play"; eyebrow = "Playing"; }
  else if (run && run.done && player.buffered) { pill = "Complete"; cls = "done"; eyebrow = "Paused"; }
  $("statusText").textContent = pill;
  $("statusPill").className = `status-pill ${cls}`;
  $("nowState").textContent = eyebrow;
  requestAnimationFrame(frame);
}

init();
