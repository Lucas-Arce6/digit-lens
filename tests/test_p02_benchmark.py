"""Tests de la carrera: la misma multiplicación grande en la CPU y en la GPU (fp32 y fp16)."""

import pytest
import torch

from digits.benchmark import check_fits, half_precision_error, race, time_matmul
from digits.config import Config

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="sin GPU con CUDA")
QUICK = {"bench_size": 64, "bench_repeats": 2, "bench_warmup": 0}


def test_time_matmul_cpu_is_positive():
    seconds = time_matmul(64, torch.device("cpu"), torch.float32, repeats=3, warmup=1, seed=0)
    assert seconds > 0


def test_race_without_gpu_has_only_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    results = race(Config(**QUICK))
    assert [r.label for r in results] == ["CPU, fp32"]
    assert results[0].speedup == 1.0


def test_race_on_cpu_device_skips_the_gpu():
    results = race(Config(device="cpu", **QUICK))
    assert [r.label for r in results] == ["CPU, fp32"]


def test_tflops_matches_the_count():
    (result,) = race(Config(device="cpu", bench_size=128, bench_repeats=2, bench_warmup=0))
    # Multiplicar dos planillas de 128 x 128 son 2 x 128³ cuentas (una multiplicación y una suma
    # por cada par de números que se cruzan).
    assert result.tflops == pytest.approx(2 * 128**3 / result.seconds / 1e12)


def test_race_checks_the_gpu_memory_before_starting(monkeypatch):
    # Una GPU de mentira con 100 MB libres: la carrera tiene que frenar antes de empezar (antes
    # incluso de la CPU) y decir cuánto pide y qué medida entra. Anda aunque no haya GPU.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda, "mem_get_info", lambda device=None: (100 * 1024**2, 6 * 1024**3)
    )
    with pytest.raises(ValueError, match="GB") as error:
        race(Config(device="cuda", bench_size=4096, bench_repeats=1, bench_warmup=0))
    assert "bench_size=" in str(error.value)


@needs_cuda
def test_race_with_gpu_has_three_rows():
    results = race(Config(device="cuda", bench_size=512, bench_repeats=3, bench_warmup=1))
    assert [r.label for r in results] == ["CPU, fp32", "GPU, fp32", "GPU, fp16"]
    assert results[0].speedup == 1.0
    assert all(r.seconds > 0 and r.tflops > 0 for r in results)
    assert results[1].speedup == pytest.approx(results[0].seconds / results[1].seconds)


@needs_cuda
def test_bigger_matrix_takes_longer_on_gpu():
    # Si el reloj no esperara a la GPU, las dos tardarían lo mismo: lo que cuesta "encargar" la
    # cuenta, no hacerla. La grande tiene 512 veces más trabajo.
    cuda = torch.device("cuda")
    small = time_matmul(256, cuda, torch.float32, repeats=5, warmup=2, seed=0)
    big = time_matmul(2048, cuda, torch.float32, repeats=5, warmup=2, seed=0)
    assert big > 4 * small


@needs_cuda
def test_half_precision_error_is_small():
    error = half_precision_error(512, torch.device("cuda"), seed=0)
    assert 0 < error < 0.01


@needs_cuda
def test_too_big_for_vram_explains():
    with pytest.raises(ValueError, match="GB") as error:
        check_fits(40000, torch.device("cuda"))
    assert "bench_size=" in str(error.value)  # sugiere una que entra


@needs_cuda
def test_suggested_size_really_fits():
    with pytest.raises(ValueError) as error:
        check_fits(40000, torch.device("cuda"))
    suggested = int(str(error.value).split("bench_size=")[1].split()[0].rstrip(".,)"))
    check_fits(suggested, torch.device("cuda"))  # no tiene que quejarse
