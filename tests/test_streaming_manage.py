"""Exercise process ownership, startup rollback and repeatable local deployment."""

import json
import os
import socket
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest

from streaming_app.manage import SERVICES, Deployment, process_start


@pytest.fixture
def deployment(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN_DIR", str(tmp_path / "run"))
    monkeypatch.setenv("STOP_TIMEOUT", "2")
    monkeypatch.setenv("STARTUP_TIMEOUT", "3")
    with socket.socket() as grpc_socket, socket.socket() as http_socket:
        grpc_socket.bind(("127.0.0.1", 0))
        http_socket.bind(("127.0.0.1", 0))
        monkeypatch.setenv("GRPC_PORT", str(grpc_socket.getsockname()[1]))
        monkeypatch.setenv("HTTP_PORT", str(http_socket.getsockname()[1]))
    manager = Deployment()
    manager.run_dir.mkdir()
    monkeypatch.setattr(manager, "check", lambda: None)
    monkeypatch.setattr(
        manager,
        "commands",
        lambda: {
            name: [sys.executable, "-u", "-c", "import time; print('service started', flush=True); time.sleep(60)"]
            for name in SERVICES
        },
    )

    # Give a freshly launched subprocess enough time to expose immediate exits.
    def ready():
        time.sleep(0.1)
        return all(manager.state(name) for name in SERVICES)

    monkeypatch.setattr(manager, "ready", ready)
    try:
        yield manager
    finally:
        manager.stop()


def test_deploy_is_idempotent_and_stop_keeps_logs(deployment):
    deployment.deploy()
    pids = {name: deployment.state(name)["pid"] for name in SERVICES}
    deployment.deploy()
    assert {name: deployment.state(name)["pid"] for name in SERVICES} == pids
    deployment.stop()
    assert all(deployment.state(name) is None for name in SERVICES)
    assert all((deployment.run_dir / f"{name}.log").exists() for name in SERVICES)


def test_failed_startup_rolls_back_only_new_processes(deployment, monkeypatch):
    deployment.deploy()
    api_pid = deployment.state("api")["pid"]
    deployment.stop_service("gateway")
    deployment.stop_service("worker")
    commands = deployment.commands()
    commands["worker"] = [sys.executable, "-c", "raise SystemExit(1)"]
    monkeypatch.setattr(deployment, "commands", lambda: commands)
    # The existing API was started with the original deployment settings.
    state_path = deployment.state_path("api")
    state = json.loads(state_path.read_text())
    state["signature"] = deployment.signature()
    state_path.write_text(json.dumps(state))
    with pytest.raises(RuntimeError, match="worker exited during startup"):
        deployment.deploy()
    assert deployment.state("api")["pid"] == api_pid
    assert deployment.state("worker") is None
    assert deployment.state("gateway") is None


def test_stop_never_signals_reused_pid(deployment):
    unrelated = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    try:
        deployment.state_path("api").write_text(json.dumps({"pid": unrelated.pid, "start": "wrong-incarnation"}))
        deployment.stop_service("api")
        assert unrelated.poll() is None
    finally:
        unrelated.terminate()
        unrelated.wait(timeout=5)


def test_deploy_refuses_occupied_port_without_starting_services(deployment):
    with socket.socket() as listener:
        listener.bind((deployment.grpc_host, deployment.grpc_port))
        listener.listen()
        with pytest.raises(RuntimeError, match="api port .* is unavailable"):
            deployment.deploy()
    assert all(deployment.state(name) is None for name in SERVICES)


def test_configuration_changes_require_restart(deployment, monkeypatch):
    deployment.deploy()
    monkeypatch.setenv("MOMOVOICE_MAX_RUNNING", "3")
    with pytest.raises(RuntimeError, match="Managed configuration changed"):
        deployment.deploy()


def test_process_start_recognizes_current_process():
    assert process_start(os.getpid()) is not None
    assert process_start(99999999) is None


@pytest.fixture
def preflight(tmp_path, monkeypatch):
    monkeypatch.setenv("RUN_DIR", str(tmp_path / "run"))
    model_dir = tmp_path / "onnx"
    model_dir.mkdir()
    for name in ("frontend.onnx", "velocity.onnx", "vocoder.onnx", "config.json", "generation_config.json"):
        (model_dir / name).touch()
    (model_dir / "manifest.json").write_text(json.dumps({"format_version": 1, "checkpoint": "test.ckpt"}))
    voices_dir = tmp_path / "voices"
    voices_dir.mkdir()
    (voices_dir / "voices.json").write_text(json.dumps([{"id": "test"}]))
    for kind in ("spks", "styles"):
        (voices_dir / f"test.{kind}.npy").touch()
    monkeypatch.setenv("MOMOVOICE_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("MOMOVOICE_VOICES_DIR", str(voices_dir))
    monkeypatch.delenv("MOMOVOICE_ONNX_PROVIDER", raising=False)
    monkeypatch.setattr("streaming_app.manage.sys.version_info", (3, 12))
    monkeypatch.setattr("streaming_app.manage.importlib.metadata.version", lambda package: "0.5.9")
    monkeypatch.setattr("streaming_app.manage.shutil.which", lambda name: "/usr/bin/espeak-ng")
    monkeypatch.setattr("streaming_app.manage.ctypes.CDLL", lambda name: None)
    return Deployment()


def test_preflight_rejects_cpu_runtime_despite_gpu_package_metadata(preflight, monkeypatch):
    monkeypatch.setitem(
        sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: ["CPUExecutionProvider"])
    )
    with pytest.raises(RuntimeError, match="CUDAExecutionProvider.*CPU onnxruntime package"):
        preflight.deploy()
    assert not preflight.run_dir.exists()


@pytest.mark.parametrize("provider", ["CUDAExecutionProvider", "CPUExecutionProvider"])
def test_preflight_checks_selected_onnx_provider(preflight, monkeypatch, provider):
    monkeypatch.setenv("MOMOVOICE_ONNX_PROVIDER", provider)
    monkeypatch.setitem(sys.modules, "onnxruntime", SimpleNamespace(get_available_providers=lambda: [provider]))
    preflight.check()


def test_preflight_reports_broken_onnx_import(preflight, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnxruntime", None)
    with pytest.raises(RuntimeError, match="ONNX Runtime could not be imported"):
        preflight.check()
