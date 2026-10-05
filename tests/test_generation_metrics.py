import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from momovoice.utils.generation_metrics import report_cgl, report_ttfc, synchronize_device  # noqa: E402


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


def test_ttfc_report_leads_with_the_median_and_flags_the_warm_up_call(capsys):
    report_ttfc([90.0, 10.0, 20.0, 30.0], [100.0, 15.0, 25.0, 35.0])
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("TTFC (mel, 4 calls): median 25.00 ms")
    assert "first call 90.00 ms" in lines[0]
    assert lines[1].startswith("TTFC (incl. vocoder, 4 calls): median 30.00 ms")


def test_ttfc_report_is_omitted_without_streaming_samples(capsys):
    report_ttfc([], [])
    assert capsys.readouterr().out == ""
