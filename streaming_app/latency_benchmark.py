"""Worker-clock latency benchmark by concurrency and output length.

Run: python -m streaming_app.latency_benchmark --output streaming_app/run/latency

Every request in a cell is sent at once on pre-opened WebSockets. Latency and
speed come from the worker clock in each chunk header, so network, gateway and
job-store time do not count. The worker clock is CLOCK_MONOTONIC, shared with
this process on the same host, which also measures admission wait and
delivery separately.
"""

import argparse
import asyncio
import csv
import json
import math
import statistics
import threading
import time
import urllib.request
from datetime import datetime
from pathlib import Path

SENTENCES = [
    "Xin chào, tôi có thể giúp gì cho bạn hôm nay?",
    "Giao dịch của bạn đã được xác nhận thành công.",
    "Số dư tài khoản của bạn là hai triệu ba trăm nghìn đồng.",
    "Chiều nay trời có mưa rào rải rác, bạn nhớ mang theo áo mưa khi ra ngoài nhé.",
    "Đơn hàng của bạn đang được giao và sẽ đến trong khoảng ba mươi phút nữa.",
    "Hà Nội mùa thu đẹp nhất là vào những buổi sáng sớm, khi làn sương mỏng còn vương trên mặt hồ.",
    "Cảm ơn bạn đã gọi đến tổng đài, vui lòng giữ máy trong giây lát.",
    "Ngày xửa ngày xưa, ở một ngôi làng nhỏ ven sông, có một cậu bé rất thích nghe ông kể chuyện cổ tích.",
    "Mỗi tối, khi trăng lên cao, hai ông cháu lại ngồi bên hiên nhà, kể cho nhau nghe về những vùng đất xa xôi.",
    "Bạn vừa nhận được ưu đãi giảm hai mươi phần trăm cho lần thanh toán tiếp theo.",
    "Âm nhạc là ngôn ngữ chung của nhân loại, giúp con người xích lại gần nhau hơn.",
    "Hãy hít thở thật sâu, thả lỏng đôi vai và tận hưởng khoảnh khắc yên bình này.",
    "Chúc mừng sinh nhật, chúc bạn một năm mới thật nhiều sức khỏe, niềm vui và thành công.",
    "Hóa đơn tiền điện tháng này của gia đình bạn là bốn trăm năm mươi nghìn đồng.",
    "Thành phố Hồ Chí Minh hôm nay nắng nóng, nhiệt độ cao nhất khoảng ba mươi sáu độ.",
    "Để bảo vệ tài khoản, bạn tuyệt đối không chia sẻ mã xác thực cho bất kỳ ai.",
    "Chuyến bay của quý khách sẽ khởi hành lúc tám giờ mười lăm phút tại cửa số mười hai.",
    "Những cánh đồng lúa chín vàng trải dài đến tận chân trời, rì rào trong gió nhẹ.",
    "Bạn có thể nạp tiền điện thoại, thanh toán hóa đơn và chuyển tiền chỉ với vài thao tác.",
    "Buổi họp sẽ bắt đầu lúc chín giờ sáng mai tại phòng hội nghị tầng năm.",
    "Cô giáo mỉm cười, nhẹ nhàng khen cả lớp đã chăm chỉ hoàn thành bài tập.",
    "Gió mùa đông bắc tràn về, các tỉnh miền Bắc trời chuyển rét, có nơi rét đậm.",
    "Phó chủ tịch quốc hội nhấn mạnh công việc đòi hỏi phải hoạt động rộng hơn, sâu sát hơn và hiệu quả hơn.",
    "Cảm ơn bạn đã sử dụng dịch vụ, chúc bạn một ngày làm việc thật hiệu quả.",
    "Xin chào bạn.",
    "Giao dịch thành công.",
    "Cảm ơn quý khách.",
    "Vui lòng chờ trong giây lát.",
    "Mật khẩu không chính xác.",
    "Hẹn gặp lại bạn nhé.",
    "Chúc bạn ngủ ngon.",
    "Bạn đã nhận đủ tiền.",
]
CHARS_PER_SECOND = 13.3  # Calibrated on this checkpoint; actual audio length is reported.


def text_for(seconds, index):
    """Rotate through the pool, keeping sentences that land within ±15% of the target."""
    target = seconds * CHARS_PER_SECOND
    parts, length, start = [], 0, (index * 7) % len(SENTENCES)
    for offset in range(4 * len(SENTENCES)):
        sentence = SENTENCES[(start + offset) % len(SENTENCES)]
        if length + len(sentence) + 1 <= target * 1.15:
            parts.append(sentence)
            length += len(sentence) + 1
        if length >= target * 0.85:
            break
    return " ".join(parts)


def quantile(values, q):
    values = sorted(v for v in values if v is not None)
    if not values:
        return None
    return values[min(len(values) - 1, max(0, math.ceil(q * len(values)) - 1))]


def union_ms(spans):
    busy, end = 0.0, -math.inf
    for start, stop in sorted(spans):
        if stop > end:
            busy += stop - max(start, end)
            end = stop
    return busy


class GpuSampler:
    """Samples GPU utilization and memory every 100 ms on the benchmark clock."""

    def __init__(self, index):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        self.handle = pynvml.nvmlDeviceGetHandleByIndex(index)
        self.samples, self.stopped = [], threading.Event()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        while not self.stopped.wait(0.1):
            util = self.nvml.nvmlDeviceGetUtilizationRates(self.handle).gpu
            memory = self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used / 2**20
            self.samples.append((time.perf_counter() * 1000, util, memory))

    def window(self, start, stop):
        rows = [s for s in self.samples if start <= s[0] <= stop]
        if not rows:
            return None, None
        return statistics.fmean(r[1] for r in rows), max(r[2] for r in rows)

    def close(self):
        self.stopped.set()
        self.thread.join()
        self.nvml.nvmlShutdown()


def info(base):
    with urllib.request.urlopen(base + "/api/info", timeout=10) as response:
        return json.load(response)


async def wait_idle(base):
    while (await asyncio.to_thread(info, base))["busy"]:
        await asyncio.sleep(0.2)
    await asyncio.sleep(0.5)


async def request(websocket, payload, sent):
    """Send at `sent` and collect the stream; times are absolute perf_counter ms."""
    await sent.wait()
    send_ms = time.perf_counter() * 1000
    await websocket.send(json.dumps(payload, ensure_ascii=False))
    headers, arrivals = [], []
    async for message in websocket:
        now = time.perf_counter() * 1000
        if isinstance(message, bytes):
            if len(message) != headers[-1]["samples"] * 4:
                raise RuntimeError("Invalid chunk PCM length")
            arrivals.append(now)
            continue
        message = json.loads(message)
        if message["type"] == "chunk":
            headers.append(message)
        elif message["type"] == "error":
            raise RuntimeError(message["message"])
        elif message["type"] == "done":
            if len(arrivals) != message["chunks"]:
                raise RuntimeError("Incomplete audio stream")
            return send_ms, headers, arrivals, message, now
    raise RuntimeError("Connection closed before the job finished")


def analyze(payload, send_ms, headers, arrivals, done, done_ms, sample_rate):
    audible = next(i for i, h in enumerate(headers) if h["samples"])
    clock = [h["clock_ms"] for h in headers]
    start = clock[0] - headers[0]["elapsed_ms"]
    audio_s = done["samples"] / sample_rate
    # Playback starts when the first audible chunk is ready on the worker; a
    # later chunk stalls playback if it is ready after the audio before it ends.
    stall, played_until = 0.0, clock[audible]
    for h, ready in zip(headers[audible:], clock[audible:]):
        if ready > played_until:
            stall += ready - played_until
            played_until = ready
        played_until += h["samples"] / sample_rate * 1000
    gaps = [b - a for a, b in zip(clock[audible:], clock[audible + 1 :])]
    return {
        "chars": len(payload["text"]),
        "voice": payload["voice"],
        "audio_s": audio_s,
        "chunks": done["chunks"],
        "exec_ms": done["elapsed_ms"],
        "ttfc_ms": headers[audible]["elapsed_ms"],
        "rtf_s": done["rtf"],
        "rtf_c_ms": done["elapsed_ms"] / done["chunks"],
        "first_window_ms": headers[0]["step_ms"],
        # Per chunk, from its window's start: through the last solver step, and through the vocoder.
        "chunk_gen_ms": json.dumps([h["gen_ms"] for h in headers]),
        "chunk_ms": json.dumps([h["step_ms"] for h in headers]),
        "steady_window_ms": statistics.median(h["step_ms"] for h in headers[1:-1]) if len(headers) > 2 else None,
        "gap_p50_ms": statistics.median(gaps) if gaps else None,
        "gap_max_ms": max(gaps) if gaps else None,
        "stall_ms": stall,
        "admission_ms": start - send_ms,
        "e2e_ttfc_ms": arrivals[audible] - send_ms,
        "delivery_ms": statistics.median(a - c for a, c in zip(arrivals, clock)),
        "worker_start_ms": start,
        "worker_end_ms": clock[-1],
        "client_done_ms": done_ms,
        "send_ms": send_ms,
    }


async def run_cell(args, base, voices, seconds, size, rep, sampler, sample_rate):
    from websockets.asyncio.client import connect

    payloads = [
        {"text": text_for(seconds, rep * size + i), "voice": voices[(rep * size + i) % len(voices)], **args.settings}
        for i in range(size)
    ]
    await wait_idle(base)
    before = (await asyncio.to_thread(info, base))["batching"]
    sockets = [await connect(args.url, compression=None, max_size=8 * 1024 * 1024) for _ in payloads]
    sent = asyncio.Event()
    tasks = [asyncio.create_task(request(ws, p, sent)) for ws, p in zip(sockets, payloads)]
    sent.set()
    try:
        results = await asyncio.gather(*tasks)
    finally:
        for websocket in sockets:
            await websocket.close()
    await wait_idle(base)
    after = (await asyncio.to_thread(info, base))["batching"]
    rows = [analyze(p, *r, sample_rate) for p, r in zip(payloads, results)]
    for row in rows:
        row.update(target_s=seconds, size=size, rep=rep)
    busy = union_ms([(r["worker_start_ms"], r["worker_end_ms"]) for r in rows])
    first_send = min(r["send_ms"] for r in rows)
    last_done = max(r["client_done_ms"] for r in rows)
    util, memory = sampler.window(first_send, last_done) if sampler else (None, None)
    passes = after["batches"] - before["batches"]
    run = {
        "target_s": seconds,
        "size": size,
        "rep": rep,
        "busy_ms": busy,
        "client_wall_ms": last_done - first_send,
        "audio_s": sum(r["audio_s"] for r in rows),
        "chunks": sum(r["chunks"] for r in rows),
        "sys_throughput_s": sum(r["audio_s"] for r in rows) / (busy / 1000),
        "sys_throughput_c": sum(r["chunks"] for r in rows) / (busy / 1000),
        "gpu_batch": (after["job_steps"] - before["job_steps"]) / passes if passes else None,
        "gpu_util": util,
        "gpu_mem_mib": memory,
    }
    return rows, run


def summarize(rows, runs):
    cells = sorted({(r["target_s"], r["size"]) for r in rows})
    summary = []
    for seconds, size in cells:
        rs = [r for r in rows if (r["target_s"], r["size"]) == (seconds, size)]
        us = [u for u in runs if (u["target_s"], u["size"]) == (seconds, size)]
        rtf_s = quantile([r["rtf_s"] for r in rs], 0.5)
        rtf_c = quantile([r["rtf_c_ms"] for r in rs], 0.5)
        mean = lambda key, src=rs: statistics.fmean(x[key] for x in src if x[key] is not None)  # noqa: E731
        chunk_ms = [ms for r in rs for ms in json.loads(r["chunk_ms"])]
        chunk_gen_ms = [ms for r in rs for ms in json.loads(r["chunk_gen_ms"])]
        std = lambda values: statistics.stdev(values) if len(values) > 1 else 0.0  # noqa: E731
        summary.append(
            {
                "target_s": seconds,
                "size": size,
                "requests": len(rs),
                "chars": mean("chars"),
                "audio_s": mean("audio_s"),
                "chunks": mean("chunks"),
                "ttfc_p50_ms": quantile([r["ttfc_ms"] for r in rs], 0.5),
                "ttfc_p95_ms": quantile([r["ttfc_ms"] for r in rs], 0.95),
                "rtf_s_p50": rtf_s,
                "rtf_s_p95": quantile([r["rtf_s"] for r in rs], 0.95),
                "throughput_s": 1 / rtf_s,
                "rtf_c_p50_ms": rtf_c,
                "rtf_c_p95_ms": quantile([r["rtf_c_ms"] for r in rs], 0.95),
                "throughput_c": 1000 / rtf_c,
                "sys_throughput_s": mean("sys_throughput_s", us),
                "sys_throughput_c": mean("sys_throughput_c", us),
                "chunk_mean_ms": statistics.fmean(chunk_ms),
                "chunk_std_ms": std(chunk_ms),
                "chunk_gen_mean_ms": statistics.fmean(chunk_gen_ms),
                "chunk_gen_std_ms": std(chunk_gen_ms),
                "first_window_p50_ms": quantile([r["first_window_ms"] for r in rs], 0.5),
                "steady_window_p50_ms": quantile([r["steady_window_ms"] for r in rs], 0.5),
                "gap_max_p95_ms": quantile([r["gap_max_ms"] for r in rs], 0.95),
                "stalled_pct": 100 * sum(r["stall_ms"] > 1 for r in rs) / len(rs),
                "stall_p95_ms": quantile([r["stall_ms"] for r in rs], 0.95),
                "admission_p50_ms": quantile([r["admission_ms"] for r in rs], 0.5),
                "admission_p95_ms": quantile([r["admission_ms"] for r in rs], 0.95),
                "e2e_ttfc_p50_ms": quantile([r["e2e_ttfc_ms"] for r in rs], 0.5),
                "e2e_ttfc_p95_ms": quantile([r["e2e_ttfc_ms"] for r in rs], 0.95),
                "delivery_p50_ms": quantile([r["delivery_ms"] for r in rs], 0.5),
                "gpu_batch": mean("gpu_batch", us) if any(u["gpu_batch"] for u in us) else None,
                "gpu_util": mean("gpu_util", us) if any(u["gpu_util"] is not None for u in us) else None,
                "gpu_mem_mib": max((u["gpu_mem_mib"] for u in us if u["gpu_mem_mib"]), default=None),
            }
        )
    return summary


def write_csv(path, rows):
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


async def run(args):
    base = args.url.replace("ws://", "http://").replace("wss://", "https://").rsplit("/ws", 1)[0]
    server = await asyncio.to_thread(info, base)
    if not server["ready"]:
        raise RuntimeError("Inference worker is not ready")
    voices = [v["id"] for v in server["voices"]]
    args.settings = {k: getattr(args, k) if getattr(args, k) is not None else server["defaults"][k] for k in SETTINGS}
    out = args.output / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True, exist_ok=True)
    sampler = GpuSampler(args.gpu) if args.gpu >= 0 else None
    rows, runs = [], []
    try:
        for size in args.sizes[:1]:
            for _ in range(args.warmup):
                await run_cell(args, base, voices, args.lengths[0], size, -1, None, server["sample_rate"])
        for seconds in args.lengths:
            for size in args.sizes:
                reps = max(args.reps, math.ceil(args.min_requests / size))
                for rep in range(reps):
                    cell_rows, cell_run = await run_cell(
                        args, base, voices, seconds, size, rep, sampler, server["sample_rate"]
                    )
                    rows += cell_rows
                    runs.append(cell_run)
                    print(
                        f"len={seconds:>3}s B={size:>2} rep={rep}: "
                        f"TTFC p50={quantile([r['ttfc_ms'] for r in cell_rows], 0.5):.0f} ms  "
                        f"RTF_s p50={quantile([r['rtf_s'] for r in cell_rows], 0.5):.3f}  "
                        f"sys {cell_run['sys_throughput_s']:.1f}x",
                        flush=True,
                    )
    finally:
        if sampler:
            sampler.close()
        # Keep completed cells when a later one fails, e.g. on a worker error.
        if rows:
            write_results(out, args, server, rows, runs)
    print(f"Results: {out}")


def write_results(out, args, server, rows, runs):
    write_csv(out / "requests.csv", rows)
    write_csv(out / "runs.csv", runs)
    write_csv(out / "summary.csv", summarize(rows, runs))
    meta = {
        "url": args.url,
        "settings": args.settings,
        "max_running": server["max_running"],
        "solver_steps_per_decode": server.get("solver_steps_per_decode"),
        "cuda_graphs": server.get("cuda_graphs"),
        "optimization": server.get("optimization"),
        "checkpoint": server["checkpoint"],
        "sizes": args.sizes,
        "lengths": args.lengths,
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n")
    write_report(out)


def write_report(out):
    """Render summary.csv as Markdown tables, one pair per output-length bucket."""
    meta = json.loads((out / "meta.json").read_text())
    with (out / "summary.csv").open() as handle:
        summary = [{k: float(v) if v not in ("", "None") else None for k, v in row.items()} for row in csv.DictReader(handle)]
    fmt = lambda v, spec: "—" if v is None else format(v, spec)  # noqa: E731
    lines = [
        "# MoMoVoice streaming latency benchmark",
        "",
        f"Settings: `{json.dumps(meta['settings'])}`; max_running={meta['max_running']}; "
        f"solver_steps_per_decode={meta['solver_steps_per_decode']}; checkpoint {meta['checkpoint']}.",
        "",
        "All latency and speed figures use the worker clock: TTFC is admission to the first audible chunk, "
        "execution time is admission to the final chunk. RTF_s = execution / audio seconds, "
        "RTF_c = execution / chunks (ms per chunk), Throughput_s = 1 / RTF_s (× real time), "
        "Throughput_c = 1 / RTF_c (chunks/s). Per-request figures are medians unless marked p95; "
        "system throughput divides all audio (or chunks) in a burst by worker busy time. "
        "Chunk time runs from a window's start until its audio is vocoded (before it is stored); solver "
        "time stops after the window's last solver step. Both are wall-clock, so with B > 1 they include "
        "batch-mates' work, and both are mean ± std over every chunk of every request in the row.",
    ]
    for seconds in sorted({r["target_s"] for r in summary}):
        rows = [r for r in summary if r["target_s"] == seconds]
        lines += [
            "",
            f"## Output ≈ {seconds:g} s "
            f"(measured {statistics.fmean(r['audio_s'] for r in rows):.1f} s, "
            f"{statistics.fmean(r['chunks'] for r in rows):.1f} chunks, "
            f"{statistics.fmean(r['chars'] for r in rows):.0f} input chars)",
            "",
            "| B | n | TTFC p50 | TTFC p95 | RTF_s p50 | RTF_s p95 | Throughput_s | RTF_c p50 | RTF_c p95 "
            "| Throughput_c | System Thr_s | System Thr_c | Chunk time | Solver time |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            lines.append(
                f"| {r['size']:.0f} | {r['requests']:.0f} | {fmt(r['ttfc_p50_ms'], '.0f')} ms | {fmt(r['ttfc_p95_ms'], '.0f')} ms "
                f"| {fmt(r['rtf_s_p50'], '.3f')} | {fmt(r['rtf_s_p95'], '.3f')} | {fmt(r['throughput_s'], '.2f')}× "
                f"| {fmt(r['rtf_c_p50_ms'], '.0f')} ms | {fmt(r['rtf_c_p95_ms'], '.0f')} ms | {fmt(r['throughput_c'], '.2f')}/s "
                f"| {fmt(r['sys_throughput_s'], '.2f')}× | {fmt(r['sys_throughput_c'], '.1f')}/s "
                f"| {fmt(r['chunk_mean_ms'], '.0f')} ± {fmt(r['chunk_std_ms'], '.0f')} ms "
                f"| {fmt(r['chunk_gen_mean_ms'], '.0f')} ± {fmt(r['chunk_gen_std_ms'], '.0f')} ms |"
            )
        lines += [
            "",
            "| B | First window p50 | Steady window p50 | Max chunk gap p95 | Stalled | Stall p95 | Admission p50 | "
            "Admission p95 | E2E TTFC p50 | E2E TTFC p95 | Delivery p50 | GPU batch | GPU util | GPU mem |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            lines.append(
                f"| {r['size']:.0f} | {fmt(r['first_window_p50_ms'], '.0f')} ms | {fmt(r['steady_window_p50_ms'], '.0f')} ms "
                f"| {fmt(r['gap_max_p95_ms'], '.0f')} ms | {fmt(r['stalled_pct'], '.0f')}% | {fmt(r['stall_p95_ms'], '.0f')} ms "
                f"| {fmt(r['admission_p50_ms'], '.0f')} ms | {fmt(r['admission_p95_ms'], '.0f')} ms "
                f"| {fmt(r['e2e_ttfc_p50_ms'], '.0f')} ms | {fmt(r['e2e_ttfc_p95_ms'], '.0f')} ms "
                f"| {fmt(r['delivery_p50_ms'], '.0f')} ms | {fmt(r['gpu_batch'], '.1f')} | {fmt(r['gpu_util'], '.0f')}% "
                f"| {fmt(r['gpu_mem_mib'], '.0f')} MiB |"
            )
    (out / "report.md").write_text("\n".join(lines) + "\n")


SETTINGS = ("chunk", "context", "lookahead", "steps", "guidance", "speed")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="ws://127.0.0.1:7860/ws")
    parser.add_argument("--sizes", default="1,2,4,6,8,16", help="concurrent requests per cell")
    parser.add_argument("--lengths", default="2,5,10,20,40", help="target audio seconds per request")
    parser.add_argument("--reps", type=int, default=1, help="minimum repetitions per cell")
    parser.add_argument("--min-requests", type=int, default=1, help="minimum requests per cell")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--gpu", type=int, default=0, help="NVML index to sample; -1 disables")
    parser.add_argument("--output", type=Path, default=Path("streaming_app/run/latency"))
    parser.add_argument("--report", type=Path, help="only re-render report.md for an existing results directory")
    for name in SETTINGS:
        parser.add_argument("--" + name, type=int if name == "steps" else float)
    args = parser.parse_args()
    if args.report:
        return write_report(args.report)
    args.sizes = [int(v) for v in args.sizes.split(",")]
    args.lengths = [float(v) if "." in v else int(v) for v in args.lengths.split(",")]
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
