import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.utils.generation_metrics import report_cgl, synchronize_device  # noqa: E402


def test_synchronize_device_waits_on_the_selected_accelerator(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda device: calls.append(("cuda", device)))
    monkeypatch.setattr(torch.mps, "synchronize", lambda: calls.append(("mps", None)))
    synchronize_device(torch.device("cpu"))
    assert calls == []
    synchronize_device(torch.device("cuda:1"))
    synchronize_device(torch.device("mps"))
    assert calls == [("cuda", torch.device("cuda:1")), ("mps", None)]


def test_cgl_report_uses_milliseconds_and_all_window_samples(capsys):
    report_cgl([10.0, 20.0, 30.0])
    output = capsys.readouterr().out
    assert "3 chunk windows" in output
    assert "mean 20.00 ms" in output
    assert "p95 29.00 ms" in output


def test_cgl_report_is_omitted_without_streaming_samples(capsys):
    report_cgl([])
    assert capsys.readouterr().out == ""
