"""Worker CUDA discovery without importing SGLang or initializing a GPU."""

import os
from types import SimpleNamespace

import pytest

from streaming_app.service import worker


@pytest.fixture
def cuda_runtime(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", os.environ.copy())
    root = tmp_path / "cuda_runtime"
    (root / "include").mkdir(parents=True)
    (root / "lib").mkdir()
    (root / "include" / "cuda.h").touch()
    (root / "lib" / "libcudart.so.12").touch()
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.delenv("CUDA_PATH", raising=False)
    monkeypatch.setenv("SGLANG_ENABLE_JIT_DEEPGEMM", "1")
    monkeypatch.setattr(worker.shutil, "which", lambda _: None)
    monkeypatch.setattr(worker.Path, "exists", lambda _: False)
    monkeypatch.setattr(
        worker.importlib.util,
        "find_spec",
        lambda _: SimpleNamespace(submodule_search_locations=[str(root)]),
    )
    return root


def test_worker_discovers_cuda_wheel_and_disables_unused_jit(cuda_runtime):
    worker.configure_cuda_environment()
    assert os.environ["CUDA_HOME"] == str(cuda_runtime)
    assert os.environ["SGLANG_ENABLE_JIT_DEEPGEMM"] == "0"


@pytest.mark.parametrize("variable", ["CUDA_HOME", "CUDA_PATH"])
def test_worker_preserves_explicit_cuda_configuration(cuda_runtime, monkeypatch, variable):
    monkeypatch.setenv(variable, "/configured/toolkit")
    worker.configure_cuda_environment()
    assert os.environ[variable] == "/configured/toolkit"
    if variable == "CUDA_PATH":
        assert "CUDA_HOME" not in os.environ


def test_worker_does_not_select_incomplete_runtime(cuda_runtime):
    (cuda_runtime / "lib" / "libcudart.so.12").unlink()
    worker.configure_cuda_environment()
    assert "CUDA_HOME" not in os.environ
