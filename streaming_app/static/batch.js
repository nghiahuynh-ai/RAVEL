"use strict";

/* ===================================================================
 * Continuous batching demo. Opens one WebSocket job per request against
 * the same engine and draws every request on a shared wall-clock axis:
 * when it waited, when each window arrived and when audio first played.
 * The chart below compares requests generating (client view) with jobs
 * per velocity forward pass (server counters from api/info).
 *
 * TTFC, RTF and throughput use the worker clock carried in every chunk
 * header, so network, gateway and slot waits do not count. The timeline
 * above them stays in browser time.
 *
 * "Without batching" is a client-side FIFO with one request in flight. It
 * models a server without batching, so both modes are timed from each
 * request's arrival and their results are directly comparable.
 * =================================================================== */
const BATCH_TEXTS = [
  "Xin chào, tôi có thể giúp gì cho bạn hôm nay?",
  "Ngày xửa ngày xưa, có một chú mèo nhỏ sống trong khu vườn đầy hoa, sáng nào cũng chạy ra bờ ao ngắm bình minh.",
  "Giao dịch của bạn đã được xác nhận thành công.",
  "Chiều nay trời có mưa rào rải rác, bạn nhớ mang theo áo mưa khi ra ngoài nhé.",
  "Số dư tài khoản của bạn là hai triệu ba trăm nghìn đồng.",
  "Hà Nội mùa thu đẹp nhất là vào những buổi sáng sớm, khi làn sương mỏng còn vương trên mặt hồ.",
  "Cảm ơn bạn đã gọi đến tổng đài. Vui lòng giữ máy trong giây lát.",
  "Chúc mừng sinh nhật! Chúc bạn một năm mới thật nhiều sức khỏe, niềm vui và thành công.",
  "Đơn hàng của bạn đang được giao và sẽ đến trong khoảng ba mươi phút nữa.",
  "Âm nhạc là ngôn ngữ chung của nhân loại, giúp con người xích lại gần nhau hơn.",
  "Bạn vừa nhận được ưu đãi giảm hai mươi phần trăm cho lần thanh toán tiếp theo.",
  "Hãy hít thở thật sâu, thả lỏng đôi vai và tận hưởng khoảnh khắc yên bình này.",
];
const BATCH_COUNTS = [1, 2, 4, 8, 16];
const STAGGER_MS = 200;
const STAGGER_LABEL = `${STAGGER_MS / 1000} s`;
const POLL_MS = 400;
const TERMINAL_STATES = new Set(["done", "error", "stopped"]);
const ACTIVE_STATES = new Set(["connecting", "queued", "generating"]);
const SVG_NS = "http://www.w3.org/2000/svg";

const batch = {
  info: null,
  capacity: null,
  count: 8,
  arrival: "burst",
  mode: "batched",
  lanes: [],
  run: null,
  history: [],
  listening: null,
  player: new StreamPlayer(),
  hover: null,
  occ: { w: 0, h: 0 },
};

const secs = (ms) => (ms < 10000 ? `${(ms / 1000).toFixed(2)} s` : `${(ms / 1000).toFixed(1)} s`);
const msOrSecs = (ms) => (ms < 1000 ? `${Math.round(ms)} ms` : secs(ms));
const quantile = (values, q) => {
  if (!values.length) return null;
  const sorted = [...values].sort((a, b) => a - b);
  return sorted[Math.min(sorted.length - 1, Math.ceil(q * sorted.length) - 1)];
};
const setText = (el, text) => { if (el.textContent !== text) el.textContent = text; };
const svg = (name, attrs = {}) => {
  const el = document.createElementNS(SVG_NS, name);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, v);
  return el;
};
const isTerminal = (lane) => TERMINAL_STATES.has(lane.state);

function initBatch() {
  const counts = $("bCount");
  for (const n of BATCH_COUNTS) {
    const b = document.createElement("button");
    b.type = "button";
    b.dataset.value = n;
    b.textContent = n;
    counts.appendChild(b);
  }
  $("bArrival").querySelector('[data-value="stagger"]').textContent = `One every ${STAGGER_LABEL}`;
  bindSegmented("bCount", (v) => { batch.count = Number(v); refreshControls(); });
  bindSegmented("bArrival", (v) => { batch.arrival = v; refreshControls(); });
  const running = () => batch.run && !batch.run.done;
  $("bLaunch").addEventListener("click", () => (running() ? stopBatch() : launchBatch("batched")));
  $("bBaseline").addEventListener("click", () => (running() ? stopBatch() : launchBatch("sequential")));
  for (const id of sliderIds) $(id).addEventListener("input", refreshNote);
  $("streaming").addEventListener("change", refreshNote);
  window.addEventListener("momo:audio", (e) => { if (e.detail !== "batch") stopListening(); });
  bindHover();
  new ResizeObserver(() => resizeOcc()).observe($("bOccPlot"));
  refreshControls();
  if (state.info) batchApplyInfo(state.info);
  requestAnimationFrame(batchFrame);
}

function batchApplyInfo(info) {
  batch.info = info;
  batch.capacity = Number.isInteger(info.max_running) ? info.max_running : null;
  if (batch.capacity) {
    for (const b of $("bCount").children) {
      const over = Number(b.dataset.value) > batch.capacity;
      b.classList.toggle("over", over);
      b.title = over ? `More than the GPU's ${batch.capacity} places: the extra listeners wait for a free place` : "";
    }
    $("bCapKey").firstChild.textContent = `GPU capacity (${batch.capacity})`;
  }
  refreshControls();
}

function bindSegmented(id, onChange) {
  $(id).addEventListener("click", (e) => {
    const b = e.target.closest("button");
    if (!b || b.disabled || (batch.run && !batch.run.done)) return;
    onChange(b.dataset.value);
  });
}

const STOP_SVG = '<rect x="7" y="7" width="10" height="10" rx="2"/>';

function refreshControls() {
  const running = Boolean(batch.run && !batch.run.done);
  const values = { bCount: String(batch.count), bArrival: batch.arrival };
  for (const [id, value] of Object.entries(values)) {
    for (const b of $(id).children) {
      b.setAttribute("aria-pressed", String(b.dataset.value === value));
      b.disabled = running;
    }
  }
  // The button that started a run becomes its Stop button; the other one waits.
  const stopping = running ? batch.run.mode : null;
  $("bLaunch").classList.toggle("running", stopping === "batched");
  $("bLaunch").disabled = stopping === "sequential";
  $("bLaunchIcon").innerHTML = stopping === "batched" ? STOP_SVG : '<path d="M8 5.5v13l11-6.5z"/>';
  $("bLaunchLabel").textContent = stopping === "batched" ? "Stop" : "Run with batching";
  $("bBaseline").classList.toggle("running", stopping === "sequential");
  $("bBaseline").disabled = stopping === "batched";
  $("bBaselineIcon").innerHTML = stopping === "sequential" ? STOP_SVG : '<path d="M4 7h16M4 12h10M4 17h6"/>';
  $("bBaselineIcon").classList.toggle("fill", stopping === "sequential");
  $("bBaselineLabel").textContent = stopping === "sequential" ? "Stop" : "Run without batching";
  $("bEmpty").hidden = Boolean(batch.run);
  if (!batch.run) buildLanes(planLanes());
  refreshGuide();
  refreshNote();
}

function refreshGuide() {
  const ran = new Set(batch.history.map((r) => r.mode));
  const done = { 1: ran.size > 0, 2: ran.has("batched"), 3: ran.has("sequential") };
  const current = [2, 3].find((n) => !done[n]) ?? null;
  for (const li of $("bGuide").children) {
    const n = Number(li.dataset.step);
    li.classList.toggle("done", done[n]);
    li.classList.toggle("current", n === current);
  }
}

function refreshNote() {
  const chunk = Math.round(Number($("chunk").value) * 1000);
  const steps = $("steps").value;
  const listeners = `${batch.count} listener${batch.count === 1 ? "" : "s"}`;
  const mode = $("streaming").checked ? `${chunk} ms chunks` : "full recordings";
  let note = `${listeners}, each with a different voice and sentence, using the settings from the top of the page (${mode}, ${steps} steps).`;
  if (batch.capacity) {
    note += ` The GPU serves up to ${batch.capacity} requests at once`;
    note += batch.count > batch.capacity ? "; the rest wait for a free place." : ".";
  }
  $("bNote").textContent = note;
}

/* ---------------- lanes ---------------- */
function planLanes() {
  const voices = batch.info ? orderVoices(batch.info.voices) : [];
  return Array.from({ length: batch.count }, (_, i) => ({
    i,
    voice: voices.length ? voices[i % voices.length] : { id: "", name: `Voice ${i + 1}` },
    text: BATCH_TEXTS[i % BATCH_TEXTS.length],
    arriveAt: batch.arrival === "stagger" ? i * STAGGER_MS : 0,
    state: "ready",
    submitAt: null,
    acceptedAt: null,
    firstAudioAt: null,
    doneAt: null,
    ttfc: null,
    elapsed: null,
    workerStart: null,
    workerEnd: null,
    chunks: [],
    pcm: [],
    audio: 0,
    total: 0,
    nChunks: 0,
    sr: batch.info ? batch.info.sample_rate : 24000,
    rtf: null,
    error: "",
    ws: null,
  }));
}

function buildLanes(lanes) {
  const body = $("bLanes");
  body.querySelectorAll(".lane").forEach((el) => el.remove());
  batch.lanes = lanes;
  for (const lane of lanes) {
    const row = document.createElement("div");
    row.className = "lane";
    row.innerHTML = `
      <div class="lane-id">
        <button class="lane-listen" type="button" title="Listen to this request" aria-label="Listen" disabled>
          <svg viewBox="0 0 24 24" class="ico fill"><path d="M8 5.5v13l11-6.5z"/></svg>
        </button>
        <div class="avatar sm"></div>
        <div class="lane-meta"><div class="lane-name"></div><div class="lane-state"><i></i><span></span></div></div>
      </div>
      <div class="lane-track"><div class="lane-wait"></div><div class="lane-head"></div><div class="lane-first"></div></div>
      <div class="num lane-ttfc">—</div><div class="num lane-audio">—</div><div class="num lane-rtf">—</div>`;
    paintAvatar(row.querySelector(".avatar"), lane.voice.name);
    row.querySelector(".lane-name").textContent = `#${lane.i + 1} ${lane.voice.name}`;
    row.querySelector(".lane-id").title = lane.text;
    const listen = row.querySelector(".lane-listen");
    listen.addEventListener("click", () => toggleListen(lane));
    lane.el = {
      row,
      listen,
      track: row.querySelector(".lane-track"),
      wait: row.querySelector(".lane-wait"),
      head: row.querySelector(".lane-head"),
      first: row.querySelector(".lane-first"),
      state: row.querySelector(".lane-state span"),
      ttfc: row.querySelector(".lane-ttfc"),
      audio: row.querySelector(".lane-audio"),
      rtf: row.querySelector(".lane-rtf"),
    };
    body.appendChild(row);
    renderLane(lane, 0);
  }
  layoutAxis(batch.run ? batch.run.domain : 4000);
}

function laneStateText(lane) {
  switch (lane.state) {
    case "ready": return "Ready";
    case "linking": return lane.ws && lane.ws.readyState === WebSocket.OPEN ? "Connected" : "Opening connection…";
    case "scheduled": return `Arrives at ${secs(lane.arriveAt)}`;
    case "arrived": return "Waiting in line";
    case "connecting": return "Submitting…";
    case "queued": return "Waiting for a slot";
    case "generating": return lane.nChunks ? `Generating · ${lane.chunks.length}/${lane.nChunks}` : "Preparing…";
    case "done": return batch.run.settings.streaming ? `Done · ${lane.chunks.length} windows` : "Done · full recording";
    case "stopped": return "Stopped";
    default: return lane.error || "Failed";
  }
}

/* ---------------- run lifecycle ---------------- */
async function launchBatch(mode) {
  if (!batch.info) return;
  stopListening();
  batch.mode = mode;
  const run = {
    t0: 0,
    mode,
    arrival: batch.arrival,
    count: batch.count,
    settings: generationSettings(),
    domain: 4000,
    timers: [],
    events: [],
    batches: [],
    base: null,
    prev: null,
    polling: false,
    done: false,
    endedAt: null,
    peak: 0,
  };
  batch.run = run;
  buildLanes(planLanes());
  for (const lane of batch.lanes) lane.state = "linking";
  $("bViz").classList.remove("has-empty");
  refreshControls();
  $("bViz").classList.add("live");

  // A browser opens only one WebSocket per host at a time. Through a port
  // forward each handshake can take most of a second, so sockets opened at
  // arrival would reach the server one by one. Connect every listener first,
  // then start the clock and send the requests on open sockets.
  const [counters] = await Promise.all([
    fetchBatching(),
    ...batch.lanes.map((lane) => openSocket(run, lane).then(() => renderLane(lane, 0))),
  ]);
  if (batch.run !== run || run.done) return;
  for (const lane of batch.lanes) lane.state = "scheduled";
  run.t0 = performance.now();
  run.base = counters;
  run.prev = counters && { ...counters, t: 0 };
  run.poll = setInterval(() => pollBatching(run), POLL_MS);
  for (const lane of batch.lanes) {
    if (lane.arriveAt === 0) arrive(run, lane);
    else run.timers.push(setTimeout(() => arrive(run, lane), lane.arriveAt));
  }
}

function now(run) {
  return run.t0 ? performance.now() - run.t0 : 0;
}

function arrive(run, lane) {
  if (batch.run !== run || run.done || lane.state !== "scheduled") return;
  lane.state = "arrived";
  pump(run);
}

// Start every arrived request, in arrival order. Sequential mode keeps one in flight.
function pump(run) {
  for (const lane of batch.lanes) {
    if (lane.state !== "arrived") continue;
    if (run.mode === "sequential" && batch.lanes.some((l) => ACTIVE_STATES.has(l.state))) return;
    startLane(run, lane);
  }
}

function startLane(run, lane) {
  lane.state = "connecting";
  lane.submitAt = now(run);
  const send = () => {
    lane.sent = true;
    lane.ws.send(JSON.stringify({ text: lane.text, voice: lane.voice.id, ...run.settings }));
  };
  if (lane.ws && lane.ws.readyState === WebSocket.OPEN) return send();
  // The prepared socket failed or idled out (the gateway waits 30 s for a request).
  openSocket(run, lane).then((open) => {
    if (batch.run !== run || isTerminal(lane)) return;
    if (open) send();
    else finishLane(run, lane, "error", { message: "Could not connect to the server" });
  });
}

// Resolves true once open, false if the socket closes first.
function openSocket(run, lane) {
  const url = new URL("ws", window.location.href);
  url.protocol = window.location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(url);
  ws.binaryType = "arraybuffer";
  lane.ws = ws;
  lane.sent = false;
  let header = null;
  ws.onmessage = (event) => {
    if (batch.run !== run || isTerminal(lane) || !lane.sent) return;
    if (typeof event.data === "string") {
      const msg = JSON.parse(event.data);
      if (msg.type === "chunk") header = msg;
      else if (msg.type === "queued") lane.state = "queued";
      else if (msg.type === "accepted") acceptLane(run, lane);
      else if (msg.type === "done") finishLane(run, lane, "done", msg);
      else if (msg.type === "error") finishLane(run, lane, "error", msg);
    } else if (header) {
      onLaneChunk(run, lane, header, new Float32Array(event.data));
      header = null;
    }
  };
  ws.onclose = () => {
    if (batch.run !== run || isTerminal(lane) || lane.ws !== ws) return;
    if (!lane.sent) lane.ws = null; // idle before its turn; startLane reconnects
    else finishLane(run, lane, "error", { message: "Connection closed" });
  };
  return new Promise((resolve) => {
    ws.addEventListener("open", () => resolve(true), { once: true });
    ws.addEventListener("close", () => resolve(false), { once: true });
  });
}

function acceptLane(run, lane) {
  if (lane.acceptedAt !== null) return;
  lane.state = "generating";
  lane.acceptedAt = now(run);
  run.events.push({ t: lane.acceptedAt, d: 1 });
  const generating = batch.lanes.filter((l) => l.state === "generating").length;
  run.peak = Math.max(run.peak, generating);
}

function onLaneChunk(run, lane, h, pcm) {
  acceptLane(run, lane);
  const t = now(run);
  if (!lane.chunks.length) {
    lane.total = h.total;
    lane.nChunks = h.n_chunks;
    lane.sr = h.sample_rate;
    lane.workerStart = h.clock_ms - h.elapsed_ms;
  }
  lane.workerEnd = h.clock_ms;
  lane.elapsed = h.elapsed_ms;
  const t0 = lane.chunks.length ? lane.chunks[lane.chunks.length - 1].t1 : lane.acceptedAt;
  const win = document.createElement("div");
  win.className = "win" + (pcm.length ? "" : " empty");
  if (!pcm.length) $("bViz").classList.add("has-empty");
  const chunk = { t0, t1: t, index: h.index, samples: pcm.length, stepMs: h.step_ms, el: win };
  win.chunk = chunk;
  win.lane = lane;
  lane.el.track.insertBefore(win, lane.el.head);
  lane.chunks.push(chunk);
  placeSpan(win, t0, t, run.domain);
  lane.pcm.push({ start: h.start, data: pcm });
  lane.audio = (h.start + pcm.length) / h.sample_rate;
  if (pcm.length && lane.firstAudioAt === null) {
    lane.firstAudioAt = t;
    lane.ttfc = h.elapsed_ms;
    lane.el.first.classList.add("on");
    placePoint(lane.el.first, t, run.domain);
    lane.el.listen.disabled = false;
  }
  if (batch.listening === lane) {
    batch.player.setTotal(Math.max(lane.total, batch.player.total));
    batch.player.append(h.start, pcm);
  }
}

function finishLane(run, lane, outcome, msg = {}) {
  const t = now(run);
  const wasGenerating = lane.acceptedAt !== null;
  lane.state = outcome;
  lane.doneAt = t;
  if (outcome === "done") {
    lane.rtf = msg.rtf;
    lane.audio = msg.samples / lane.sr;
  }
  if (outcome === "error") lane.error = msg.message || "Failed";
  if (wasGenerating) run.events.push({ t, d: -1 });
  if (lane.ws && lane.ws.readyState <= WebSocket.OPEN) lane.ws.close();
  if (batch.listening === lane) batch.player.finish(outcome === "done" ? msg.samples : batch.player.buffered);
  renderLane(lane, t);
  pump(run);
  if (batch.lanes.every(isTerminal)) endRun(run, false);
}

function stopBatch() {
  const run = batch.run;
  if (!run || run.done) return;
  for (const lane of batch.lanes) {
    if (isTerminal(lane)) continue;
    if (lane.ws) lane.ws.close(); // the gateway cancels the durable job
    const wasGenerating = lane.acceptedAt !== null;
    lane.state = "stopped";
    if (lane.submitAt !== null) lane.doneAt = now(run);
    if (wasGenerating) run.events.push({ t: lane.doneAt, d: -1 });
    renderLane(lane, now(run));
  }
  endRun(run, true);
}

function endRun(run, stopped) {
  if (run.done) return;
  run.done = true;
  run.stopped = stopped;
  run.timers.forEach(clearTimeout);
  const ends = batch.lanes.map((l) => l.doneAt).filter((t) => t !== null);
  run.endedAt = ends.length ? Math.max(...ends) : now(run);
  refreshControls();
  // Counters flush when windows complete; one late read catches the final windows.
  setTimeout(async () => {
    await pollBatching(run);
    clearInterval(run.poll);
    $("bViz").classList.remove("live");
    run.final = true;
    if (!stopped) recordHistory(run);
  }, POLL_MS);
}

/* ---------------- server batching counters ---------------- */
async function fetchBatching() {
  try {
    const res = await fetch("api/info");
    const info = await res.json();
    return info.batching || null;
  } catch {
    return null;
  }
}

async function pollBatching(run) {
  if (!run.prev || run.polling) return;
  run.polling = true;
  const counters = await fetchBatching();
  run.polling = false;
  if (!counters) return;
  const t = run.done ? Math.max(run.endedAt, run.prev.t) : now(run);
  const passes = counters.batches - run.prev.batches;
  const jobs = counters.job_steps - run.prev.job_steps;
  if (t > run.prev.t) run.batches.push({ t0: run.prev.t, t1: t, value: passes > 0 ? jobs / passes : null });
  run.prev = { ...counters, t };
}

function batchAverage(run) {
  if (!run.base || !run.prev) return null;
  const passes = run.prev.batches - run.base.batches;
  return passes > 0 ? (run.prev.job_steps - run.base.job_steps) / passes : null;
}

/* ---------------- metrics ---------------- */
// Worker time per second of audio: final from the server, otherwise so far.
function laneRtf(lane) {
  if (lane.rtf) return lane.rtf;
  return lane.audio && lane.elapsed !== null ? lane.elapsed / 1000 / lane.audio : null;
}

// Union of each request's worker interval (admission to latest chunk), so
// idle gaps between requests, e.g. without batching, are not counted.
function workerBusy(lanes) {
  const spans = lanes.filter((l) => l.workerStart !== null).map((l) => [l.workerStart, l.workerEnd]);
  spans.sort((a, b) => a[0] - b[0]);
  let busy = 0;
  let end = -Infinity;
  for (const [s, e] of spans) {
    if (e <= end) continue;
    busy += e - Math.max(s, end);
    end = e;
  }
  return busy;
}

function runMetrics(run) {
  const audio = batch.lanes.reduce((sum, l) => sum + l.audio, 0);
  const busy = workerBusy(batch.lanes);
  const ttfcs = batch.lanes.filter((l) => l.ttfc !== null).map((l) => l.ttfc);
  const rtfs = batch.lanes.map(laneRtf).filter((v) => v !== null);
  return {
    busy,
    audio,
    throughput: busy > 0 && audio > 0 ? audio / (busy / 1000) : null,
    p50: quantile(ttfcs, 0.5),
    p95: quantile(ttfcs, 0.95),
    rtf: quantile(rtfs, 0.5),
    batchAvg: batchAverage(run),
    completed: batch.lanes.filter((l) => l.state === "done").length,
  };
}

function seriesAt(run, t) {
  let generating = 0;
  for (const e of run.events) if (e.t <= t) generating += e.d;
  const waiting = batch.lanes.filter((l) =>
    l.state !== "scheduled" && l.state !== "ready" && l.arriveAt <= t
    && (l.acceptedAt ?? l.doneAt ?? Infinity) > t).length;
  const slice = run.batches.find((b) => b.t0 < t && t <= b.t1);
  return { generating, waiting, batch: slice ? slice.value : null };
}

/* ---------------- layout ---------------- */
function niceStep(spanMs) {
  for (const step of [250, 500, 1000, 2000, 5000, 10000, 20000, 30000, 60000]) {
    if (spanMs / step <= 8) return step;
  }
  return 120000;
}

function domainFor(t) {
  const step = niceStep(t);
  return Math.max(2000, Math.ceil(t / step) * step);
}

const pct = (t, domain) => `${(t / domain) * 100}%`;

function placeSpan(el, t0, t1, domain) {
  el.style.left = pct(t0, domain);
  el.style.width = `max(2px, calc(${pct(Math.max(0, t1 - t0), domain)} - 2px))`;
}

function placePoint(el, t, domain) {
  el.style.left = pct(t, domain);
}

function layoutAxis(domain) {
  const step = niceStep(domain);
  const grid = $("bGrid");
  const axes = [$("bAxis"), $("bAxis2")];
  grid.innerHTML = "";
  axes.forEach((a) => (a.innerHTML = ""));
  for (let t = 0; t <= domain + 1; t += step) {
    const line = document.createElement("i");
    line.style.left = pct(t, domain);
    grid.appendChild(line);
    const label = step < 1000 ? (t / 1000).toFixed(t % 1000 ? 2 : 0) : String(t / 1000);
    for (const axis of axes) {
      const tick = document.createElement("span");
      tick.style.left = pct(t, domain);
      tick.textContent = `${label} s`;
      axis.appendChild(tick);
    }
  }
}

function relayout(run) {
  for (const lane of batch.lanes) {
    for (const c of lane.chunks) placeSpan(c.el, c.t0, c.t1, run.domain);
    if (lane.firstAudioAt !== null) placePoint(lane.el.first, lane.firstAudioAt, run.domain);
  }
  layoutAxis(run.domain);
}

function renderLane(lane, t) {
  const run = batch.run;
  const el = lane.el;
  const domain = run ? run.domain : 4000;
  el.row.dataset.state = lane.state;
  setText(el.state, laneStateText(lane));
  const started = lane.state !== "ready" && lane.state !== "scheduled";
  const waitEnd = lane.acceptedAt ?? lane.doneAt ?? t;
  el.wait.hidden = !started || waitEnd <= lane.arriveAt;
  if (!el.wait.hidden) placeSpan(el.wait, lane.arriveAt, waitEnd, domain);
  const headFrom = lane.chunks.length ? lane.chunks[lane.chunks.length - 1].t1 : lane.acceptedAt;
  el.head.hidden = lane.state !== "generating" || headFrom === null;
  if (!el.head.hidden) placeSpan(el.head, headFrom, t, domain);
  setText(el.ttfc, lane.ttfc === null ? "—" : msOrSecs(lane.ttfc));
  setText(el.audio, lane.audio ? `${lane.audio.toFixed(1)} s` : "—");
  const rtf = laneRtf(lane);
  setText(el.rtf, rtf === null ? "—" : rtf.toFixed(3));
  el.row.classList.toggle("listening", batch.listening === lane);
}

/* ---------------- occupancy chart ---------------- */
function resizeOcc() {
  const { width, height } = $("bOccPlot").getBoundingClientRect();
  batch.occ = { w: width, h: height };
  $("bOcc").setAttribute("viewBox", `0 0 ${width} ${height}`);
  drawOcc();
}

function drawOcc() {
  const { w, h } = batch.occ;
  const root = $("bOcc");
  root.replaceChildren();
  if (!w) return;
  const run = batch.run;
  const top = 12;
  const bottom = h - 2;
  const peak = run ? Math.max(run.peak, ...run.batches.map((b) => b.value || 0)) : 0;
  // Generating requests never exceed the engine's slots, so the slot count bounds the axis.
  const yMax = Math.max(batch.capacity || (run ? run.count : batch.count), peak, 1);
  const yStep = yMax <= 4 ? 1 : yMax <= 8 ? 2 : 4;
  const yTop = Math.ceil(yMax / yStep) * yStep;
  const y = (v) => bottom - (v / yTop) * (bottom - top);
  const domain = run ? run.domain : 4000;
  const x = (t) => (t / domain) * w;

  for (let v = 0; v <= yTop; v += yStep) {
    root.appendChild(svg("line", { x1: 0, x2: w, y1: y(v), y2: y(v), class: v ? "occ-grid" : "occ-base" }));
    if (v) root.appendChild(svg("text", { x: 4, y: y(v) - 4, class: "occ-tick" })).textContent = v;
  }
  if (batch.capacity) {
    root.appendChild(svg("line", { x1: 0, x2: w, y1: y(batch.capacity), y2: y(batch.capacity), class: "occ-cap" }));
    const label = root.appendChild(svg("text", { x: w - 4, y: y(batch.capacity) - 5, class: "occ-cap-label" }));
    label.textContent = `GPU capacity ${batch.capacity}`;
  }
  if (!run || !run.t0) return;

  const end = run.done ? run.endedAt : now(run);
  const events = [...run.events].sort((a, b) => a.t - b.t);
  let level = 0;
  let d = `M0 ${y(0)}`;
  for (const e of events) {
    level += e.d;
    d += ` H${x(e.t).toFixed(1)} V${y(level).toFixed(1)}`;
  }
  d += ` H${x(end).toFixed(1)}`;
  root.appendChild(svg("path", { d: `${d} V${y(0)} Z`, class: "occ-area" }));
  root.appendChild(svg("path", { d, class: "occ-gen" }));

  let line = "";
  let last = null;
  for (const b of run.batches) {
    if (b.value === null) { last = null; continue; }
    line += last === null ? ` M${x(b.t0).toFixed(1)} ${y(b.value).toFixed(1)}` : ` V${y(b.value).toFixed(1)}`;
    line += ` H${x(b.t1).toFixed(1)}`;
    last = b;
  }
  if (line) root.appendChild(svg("path", { d: line, class: "occ-batch" }));

  // End markers; direct labels only when they do not collide.
  const ends = [{ t: end, v: level, cls: "occ-dot-gen", text: `${level} running` }];
  const lastBatch = [...run.batches].reverse().find((b) => b.value !== null);
  if (lastBatch) ends.push({ t: lastBatch.t1, v: lastBatch.value, cls: "occ-dot-batch", text: `batch ${lastBatch.value.toFixed(1)}` });
  const apart = ends.length < 2 || Math.abs(y(ends[0].v) - y(ends[1].v)) >= 16;
  for (const e of ends) {
    root.appendChild(svg("circle", { cx: x(e.t), cy: y(e.v), r: 4, class: e.cls }));
    if (apart && !run.done && x(e.t) < w - 120) {
      root.appendChild(svg("text", { x: x(e.t) + 9, y: y(e.v) + 4, class: "occ-end" })).textContent = e.text;
    }
  }
}

/* ---------------- hover ---------------- */
function bindHover() {
  const viz = $("bViz");
  const tip = $("bTip");
  const cross = $("bCross");
  const hide = () => {
    batch.hover = null;
    tip.classList.remove("on");
    cross.classList.remove("on");
  };
  viz.addEventListener("pointerleave", hide);
  viz.addEventListener("pointermove", (e) => {
    const run = batch.run;
    const axis = $("bAxis").getBoundingClientRect();
    if (!run || !run.t0 || e.clientX < axis.left || e.clientX > axis.right || e.target.closest(".gantt-head, .lane-id, .num, .occ-legend, .occ-read")) {
      hide();
      return;
    }
    const box = viz.getBoundingClientRect();
    const t = ((e.clientX - axis.left) / axis.width) * run.domain;
    batch.hover = t;
    cross.style.left = `${e.clientX - box.left}px`;
    cross.classList.add("on");
    tip.replaceChildren();
    const win = e.target.closest(".win");
    if (win) {
      const { chunk, lane } = win;
      tipHead(tip, `#${lane.i + 1} ${lane.voice.name} · chunk ${chunk.index + 1} of ${lane.nChunks}`);
      tipRow(tip, msOrSecs(chunk.t1), "arrived after the run started");
      tipRow(tip, `${Math.round(chunk.stepMs)} ms`, "GPU time for this chunk");
      tipRow(tip, chunk.samples ? `${Math.round((chunk.samples / lane.sr) * 1000)} ms` : "0 ms", chunk.samples ? "of audio delivered" : "of audio (vocoder still warming up)");
    } else {
      const s = seriesAt(run, t);
      tipHead(tip, `t = ${secs(t)}`);
      tipRow(tip, String(s.generating), "running", "key-gen");
      tipRow(tip, String(s.waiting), "waiting", "key-wait");
      tipRow(tip, s.batch === null ? "—" : s.batch.toFixed(1), "GPU batch size", "key-batch");
    }
    const left = clamp(e.clientX - box.left + 14, 8, box.width - tip.offsetWidth - 8);
    const flip = e.clientX - box.left + 14 + tip.offsetWidth > box.width - 8;
    tip.style.left = `${flip ? e.clientX - box.left - tip.offsetWidth - 14 : left}px`;
    tip.style.top = `${clamp(e.clientY - box.top - tip.offsetHeight - 12, 4, box.height - tip.offsetHeight - 4)}px`;
    tip.classList.add("on");
  });
}

function tipHead(tip, text) {
  const head = document.createElement("div");
  head.className = "tip-head";
  head.textContent = text;
  tip.appendChild(head);
}

function tipRow(tip, value, label, key) {
  const row = document.createElement("div");
  row.className = "tip-row";
  if (key) {
    const k = document.createElement("i");
    k.className = `key-line ${key}`;
    row.appendChild(k);
  }
  const b = document.createElement("b");
  b.textContent = value;
  const span = document.createElement("span");
  span.textContent = label;
  row.append(b, span);
  tip.appendChild(row);
}

/* ---------------- listening ---------------- */
function toggleListen(lane) {
  if (batch.listening === lane) return stopListening();
  if (!lane.pcm.length) return;
  stopListening();
  claimAudio("batch");
  const p = batch.player;
  p.reset(lane.sr);
  p.setTotal(lane.total);
  for (const c of lane.pcm) p.append(c.start, c.data);
  if (isTerminal(lane)) p.finish(p.buffered);
  batch.listening = lane;
  lane.el.listen.innerHTML = STOP_ICON;
  p.play(0);
}

function stopListening() {
  const lane = batch.listening;
  if (!lane) return;
  batch.listening = null;
  batch.player.pause();
  lane.el.listen.innerHTML = PLAY_ICON;
  lane.el.row.classList.remove("listening");
}

/* ---------------- history ---------------- */
function recordHistory(run) {
  const m = runMetrics(run);
  if (!m.completed) return;
  batch.history.unshift({ n: batch.history.length + 1, mode: run.mode, arrival: run.arrival, count: run.count, ...m });
  renderHistory();
}

function renderHistory() {
  const body = $("bHistory");
  body.replaceChildren();
  const best = Math.max(...batch.history.map((r) => r.throughput || 0));
  for (const r of batch.history) {
    const tr = document.createElement("tr");
    const cells = [
      `#${r.n}`,
      r.mode === "batched" ? "With batching" : "Without batching",
      `${r.completed}/${r.count} · ${r.arrival === "burst" ? "burst" : `every ${STAGGER_LABEL}`}`,
      secs(r.busy),
      null,
      r.p50 === null ? "—" : msOrSecs(r.p50),
      r.p95 === null ? "—" : msOrSecs(r.p95),
      r.rtf === null ? "—" : r.rtf.toFixed(3),
      r.batchAvg === null ? "—" : r.batchAvg.toFixed(1),
    ];
    cells.forEach((text, i) => {
      const td = document.createElement("td");
      if (i === 4) {
        td.className = "tp";
        const cell = document.createElement("div");
        cell.className = "tp-cell";
        const bar = document.createElement("span");
        bar.className = "tp-bar";
        bar.style.width = `${best ? (r.throughput / best) * 100 : 0}%`;
        const value = document.createElement("b");
        value.textContent = r.throughput ? `${r.throughput.toFixed(1)}×` : "—";
        const track = document.createElement("span");
        track.className = "tp-track";
        track.appendChild(bar);
        cell.append(value, track);
        td.appendChild(cell);
      } else {
        td.textContent = text;
        if (i === 1) td.className = `mode mode-${r.mode}`;
        else if (i >= 2) td.className = "r";
      }
      tr.appendChild(td);
    });
    body.appendChild(tr);
  }
  renderInsight();
  refreshGuide();
}

function renderInsight() {
  const box = $("bInsight");
  const latest = batch.history[0];
  const other = latest && batch.history.find((r) =>
    r.mode !== latest.mode && r.count === latest.count && r.arrival === latest.arrival);
  if (!other || !latest.throughput || !other.throughput) { box.hidden = true; return; }
  const [c, s] = latest.mode === "batched" ? [latest, other] : [other, latest];
  const arrival = c.arrival === "burst" ? "arriving together" : `arriving every ${STAGGER_LABEL}`;
  box.replaceChildren();
  const ratio = c.throughput / s.throughput;
  if (ratio < 1.15) {
    box.append(`With ${c.count} listeners ${arrival}, both modes produced about the same throughput `
      + `(${c.throughput.toFixed(1)}× vs ${s.throughput.toFixed(1)}×) because the requests barely overlapped. `
      + "Choose All together, or more listeners, to see batching pay off.");
    box.hidden = false;
    return;
  }
  box.append(`With ${c.count} listeners ${arrival}, batching produced `);
  const gain = document.createElement("b");
  gain.textContent = `${ratio.toFixed(1)}× more audio per second`;
  box.append(gain, " than serving them one at a time");
  if (c.p50 !== null && s.p50 !== null) {
    box.append(", and the median time to first chunk on the worker went from ");
    const ttfa = document.createElement("b");
    ttfa.textContent = `${msOrSecs(s.p50)} to ${msOrSecs(c.p50)}`;
    box.append(ttfa);
  }
  box.append(".");
  box.hidden = false;
}

/* ---------------- render loop ---------------- */
function batchFrame() {
  const run = batch.run;
  if (run && run.t0) {
    const t = run.done ? run.endedAt : now(run);
    const domain = run.done ? domainFor(run.endedAt) : domainFor(t + 600);
    if (domain !== run.domain) {
      run.domain = domain;
      relayout(run);
    }
    if (!run.done || !run.settled) {
      for (const lane of batch.lanes) renderLane(lane, t);
      const m = runMetrics(run);
      setText($("kThroughput"), m.throughput === null ? "—" : m.throughput.toFixed(1));
      setText($("kThroughputSub"), m.audio && m.busy ? `${m.audio.toFixed(1)} s of audio in ${secs(m.busy)} of worker time, ${batch.lanes.length} listener${batch.lanes.length === 1 ? "" : "s"}` : "seconds of audio per second of worker busy time, all listeners");
      setText($("kWall"), m.busy ? secs(m.busy) : "—");
      setText($("kTtfa"), m.p50 === null ? "—" : msOrSecs(m.p50));
      setText($("kTtfaSub"), m.p95 === null ? "median per listener, worker clock" : `median · slowest 5%: ${msOrSecs(m.p95)}`);
      setText($("kRtf"), m.rtf === null ? "—" : m.rtf.toFixed(3));
      setText($("kPeak"), String(run.peak));
      setText($("kPeakSub"), batch.capacity ? `most requests on the GPU at once, of ${batch.capacity}` : "most requests on the GPU at once");
      setText($("kBatch"), m.batchAvg === null ? "—" : m.batchAvg.toFixed(1));
      run.settled = Boolean(run.final);
    }
    const at = batch.hover ?? t;
    const s = seriesAt(run, at);
    setText($("bReadT"), batch.hover === null ? (run.done ? "End of run" : "Live") : `At ${secs(at)}`);
    setText($("bReadGen"), String(s.generating));
    setText($("bReadWait"), String(s.waiting));
    setText($("bReadBatch"), s.batch === null ? "—" : s.batch.toFixed(1));
    drawOcc();
  }
  if (batch.listening) {
    const p = batch.player;
    if (p.playing && p.hasEnded()) stopListening();
    else batch.listening.el.row.classList.add("listening");
  }
  requestAnimationFrame(batchFrame);
}

initBatch();
