"""Tests de elegir dónde se hacen las cuentas (CPU o GPU) y del informe de la GPU."""

import pytest
import torch

from digits.device import gpu_report, pick_device

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="sin GPU con CUDA")


@pytest.fixture
def no_gpu(monkeypatch):
    """Simula una compu sin GPU (o sin CUDA)."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_cpu_is_always_available():
    assert pick_device("cpu") == torch.device("cpu")


def test_auto_falls_back_to_cpu(no_gpu):
    assert pick_device("auto") == torch.device("cpu")


def test_cuda_without_gpu_explains(no_gpu):
    with pytest.raises(RuntimeError, match="device=cpu"):
        pick_device("cuda")


def test_report_without_gpu(no_gpu):
    report = gpu_report()
    assert report.torch_version == torch.__version__
    assert report.cuda_available is False
    assert report.gpu_name is None
    assert report.capability is None
    assert report.vram_free_gb is None
    assert report.bf16_native is False


@needs_cuda
def test_auto_picks_the_gpu():
    assert pick_device("auto").type == "cuda"


@needs_cuda
def test_report_with_gpu():
    report = gpu_report()
    assert report.cuda_available is True
    assert report.gpu_name
    assert report.cuda_version
    assert 0 < report.vram_free_gb <= report.vram_total_gb
    assert report.bf16_native == (report.capability >= (8, 0))
