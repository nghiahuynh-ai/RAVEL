"""Manage the three local services behind the repository Makefile (Linux)."""

import argparse
import ctypes
import fcntl
import hashlib
import importlib.metadata
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import deque
from pathlib import Path

from streaming_app.service.config import Config

ROOT = Path(__file__).resolve().parent.parent
SERVICES = ("api", "worker", "gateway")


def process_start(pid):
    """Identify a Linux process incarnation, so a reused PID is never signalled."""
    try:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return fields[19] if fields[0] != "Z" else None
    except (FileNotFoundError, ProcessLookupError):
        return None


class Deployment:
    def __init__(self):
        self.config = Config.from_env()
        self.run_dir = Path(os.getenv("RUN_DIR", str(ROOT / "streaming_app/run"))).resolve()
        self.grpc_host = os.getenv("GRPC_HOST", "127.0.0.1")
        self.grpc_port = int(os.getenv("GRPC_PORT", "50051"))
        self.http_host = os.getenv("HTTP_HOST", "127.0.0.1")
        self.http_port = int(os.getenv("HTTP_PORT", "7860"))
        self.startup_timeout = float(os.getenv("STARTUP_TIMEOUT", "180"))
        self.stop_timeout = float(os.getenv("STOP_TIMEOUT", "30"))
        self.gpu = os.getenv("GPU", "0")
        for port in (self.grpc_port, self.http_port):
            if not 1 <= port <= 65535:
                raise ValueError("Service ports must be between 1 and 65535")
        if self.startup_timeout <= 0 or self.stop_timeout <= 0:
            raise ValueError("STARTUP_TIMEOUT and STOP_TIMEOUT must be positive")

    @property
    def url(self):
        host = "127.0.0.1" if self.http_host == "0.0.0.0" else self.http_host
        return f"http://{host}:{self.http_port}"

    def commands(self):
        host = "127.0.0.1" if self.grpc_host == "0.0.0.0" else self.grpc_host
        python = [sys.executable, "-u", "-m"]
        return {
            "api": python + ["streaming_app.service.grpc_server", "--listen", f"{self.grpc_host}:{self.grpc_port}"],
            "worker": python + ["streaming_app.service.worker"],
            "gateway": python
            + [
                "streaming_app.server",
                "--grpc-target",
                f"{host}:{self.grpc_port}",
                "--host",
                self.http_host,
                "--port",
                str(self.http_port),
            ],
        }

    def environment(self):
        env = os.environ.copy()
        for name in ("model_dir", "data_dir", "voices_dir"):
            env["MOMOVOICE_" + name.upper()] = str(getattr(self.config, name).resolve())
        env["CUDA_VISIBLE_DEVICES"] = self.gpu
        return env

    def signature(self):
        settings = {key: value for key, value in self.environment().items() if key.startswith("MOMOVOICE_")}
        settings.update(commands=self.commands(), gpu=self.gpu)
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    def state_path(self, name):
        return self.run_dir / f"{name}.json"

    def state(self, name):
        try:
            state = json.loads(self.state_path(name).read_text())
        except FileNotFoundError:
            return None
        pid = state["pid"]
        if pid > 1 and state["start"] is not None and process_start(pid) == state["start"]:
            try:
                if os.getpgid(pid) == pid:
                    return state
            except ProcessLookupError:
                pass
        return None

    def check(self):
        if sys.version_info[:2] != (3, 12):
            raise RuntimeError("Use Python 3.12: conda activate serve, or set PYTHON=/path/to/python3.12")
        required = (
            "frontend.onnx",
            "velocity.onnx",
            "vocoder.onnx",
            "manifest.json",
            "config.json",
            "generation_config.json",
        )
        missing = [name for name in required if not (self.config.model_dir / name).is_file()]
        if missing:
            raise RuntimeError(f"Incomplete ONNX bundle: {', '.join(missing)}. Export one from main first.")
        manifest = self.config.manifest()
        for voice in self.config.voices():
            for kind in ("spks", "styles"):
                if not (self.config.voices_dir / f"{voice['id']}.{kind}.npy").is_file():
                    raise RuntimeError(f"Missing {kind} vector for voice {voice['id']}")
        try:
            for package in (
                "sglang",
                "grpcio",
                "grpcio-health-checking",
                "grpcio-reflection",
                "uvicorn",
                "fastapi",
                "onnxruntime-gpu",
            ):
                importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError as error:
            raise RuntimeError(f"Missing serving dependency: {error.name}. Run make install.") from error
        if importlib.metadata.version("sglang") != "0.5.9":
            raise RuntimeError("SGLang 0.5.9 is required. Run make install.")
        if not shutil.which("espeak-ng"):
            raise RuntimeError("espeak-ng is missing. Run make install-system.")
        try:
            ctypes.CDLL("libnuma.so.1")
        except OSError as error:
            raise RuntimeError("libnuma1 is missing. Run make install-system.") from error
        print(f"Environment and ONNX bundle checked: {manifest['checkpoint']}", flush=True)

    def ready(self):
        try:
            with urllib.request.urlopen(self.url + "/health/ready", timeout=2) as response:
                return bool(json.load(response).get("ready"))
        except (OSError, ValueError, urllib.error.URLError):
            return False

    def stop_service(self, name):
        state = self.state(name)
        if state:
            pid = state["pid"]
            print(f"Stopping {name} (PID {pid})", flush=True)
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            deadline = time.monotonic() + self.stop_timeout
            while self.state(name) and time.monotonic() < deadline:
                time.sleep(0.1)
            if self.state(name):
                os.killpg(pid, signal.SIGKILL)
                print(f"{name} exceeded shutdown timeout; its process group was stopped", flush=True)
        self.state_path(name).unlink(missing_ok=True)

    def stop(self):
        for name in reversed(SERVICES):
            self.stop_service(name)

    def deploy(self):
        self.check()
        for name in SERVICES:
            state = self.state(name)
            if state and state["signature"] != self.signature():
                raise RuntimeError("Managed configuration changed. Use make restart with the same RUN_DIR.")
        for name, host, port in (("api", self.grpc_host, self.grpc_port), ("gateway", self.http_host, self.http_port)):
            if not self.state(name):
                with socket.socket() as probe:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    try:
                        probe.bind((host, port))
                    except OSError as error:
                        raise RuntimeError(
                            f"{name} port {host}:{port} is unavailable. Stop the manual service or choose another port."
                        ) from error
        started = []
        children = []
        try:
            for name, command in self.commands().items():
                if self.state(name):
                    print(f"{name} is already running", flush=True)
                    continue
                with (self.run_dir / f"{name}.log").open("ab") as log:
                    child = subprocess.Popen(
                        command,
                        cwd=ROOT,
                        env=self.environment(),
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                children.append(child)
                started.append(name)
                self.state_path(name).write_text(
                    json.dumps(
                        {
                            "pid": child.pid,
                            "start": process_start(child.pid),
                            "signature": self.signature(),
                        }
                    )
                    + "\n"
                )
                print(f"Started {name} (PID {child.pid}); log: {self.run_dir / (name + '.log')}", flush=True)
            print(f"Waiting up to {self.startup_timeout:g}s for all services to be ready...", flush=True)
            deadline = time.monotonic() + self.startup_timeout
            while time.monotonic() < deadline:
                for name in SERVICES:
                    if not self.state(name):
                        raise RuntimeError(f"{name} exited during startup; see {self.run_dir / (name + '.log')}")
                if self.ready():
                    print(f"All services ready. Browser: {self.url}/", flush=True)
                    return
                time.sleep(0.5)
            raise RuntimeError(f"Startup timed out. View logs in {self.run_dir}.")
        except BaseException:
            for name in reversed(started):
                self.stop_service(name)
            raise
        finally:
            for child in children:
                if child.poll() is not None:
                    child.wait()

    def status(self):
        for name in SERVICES:
            state = self.state(name)
            print(f"{name:8} " + (f"running (PID {state['pid']})" if state else "stopped"))
        if all(self.state(name) for name in SERVICES):
            print(f"Readiness: {'ready' if self.ready() else 'starting/unavailable'}; browser: {self.url}/")

    def logs(self, follow):
        paths = [self.run_dir / f"{name}.log" for name in SERVICES]
        paths = [path for path in paths if path.exists()]
        if follow and paths:
            subprocess.call(["tail", "-n", "80", "-F", *map(str, paths)])
        else:
            for path in paths:
                print(f"==> {path.name} <==")
                with path.open(errors="replace") as log:
                    print("".join(deque(log, maxlen=80)), end="")
        if not paths:
            print("No service logs yet. Run make deploy.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("check", "deploy", "stop", "restart", "status", "logs"))
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    try:
        deployment = Deployment()
        deployment.run_dir.mkdir(parents=True, exist_ok=True)
        if args.action == "logs":
            deployment.logs(args.follow)
        else:
            with (deployment.run_dir / "manage.lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if args.action == "restart":
                    deployment.stop()
                    deployment.deploy()
                else:
                    getattr(deployment, args.action)()
    except (OSError, RuntimeError, ValueError) as error:
        print(f"Deployment failed: {error}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
