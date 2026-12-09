"""Tests del programa gpu_check.py: el informe, la tabla de la carrera y el gráfico."""

from pathlib import Path

import pytest
import torch

import gpu_check
from digits.benchmark import RaceResult
from digits.report import save_race_chart

QUICK = ["--set", "bench_size=64", "--set", "bench_repeats=2", "--set", "bench_warmup=0"]


@pytest.fixture
def no_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)


def test_runs_on_cpu_and_saves_chart():
    results = gpu_check.main(["--set", "device=cpu", *QUICK])
    assert [r.label for r in results] == ["CPU, fp32"]
    assert Path("runs/p02/carrera.png").is_file()


def test_prints_report_and_table(capsys):
    gpu_check.main(["--set", "device=cpu", *QUICK])
    out = capsys.readouterr().out
    assert "PyTorch" in out
    assert "CPU, fp32" in out


def test_without_gpu_says_so(no_gpu, capsys):
    results = gpu_check.main(QUICK)  # device=auto: sin GPU corre solo la CPU
    assert len(results) == 1
    assert "no hay gpu" in capsys.readouterr().out.lower()


def test_cuda_without_gpu_exits_cleanly(no_gpu, capsys):
    with pytest.raises(SystemExit) as exit_info:
        gpu_check.main(["--set", "device=cuda", *QUICK])
    assert "device=cpu" in str(exit_info.value.code)
    # No se contradice: no anuncia que corre en la CPU y después dice que no pudo.
    assert "corre solo en la cpu" not in capsys.readouterr().out.lower()


def test_device_cpu_says_it_was_asked(capsys):
    gpu_check.main(["--set", "device=cpu", *QUICK])
    assert "pediste device=cpu" in capsys.readouterr().out


@pytest.mark.parametrize(
    "seconds, text",
    [(0.000031, "31 µs"), (0.0343, "34,3 ms"), (1.5, "1,50 s")],
)
def test_durations_never_show_zero(seconds, text):
    # En planillas chicas la GPU tarda microsegundos: "0,0 ms" parecería que no tardó nada.
    assert gpu_check.format_duration(seconds) == text


@pytest.mark.parametrize(
    "size, text",
    [(256, "34 millones"), (4096, "137 mil millones")],
)
def test_count_of_operations_in_words(size, text):
    assert gpu_check.format_count(2 * size**3) == text


def test_bad_knob_exits_cleanly():
    with pytest.raises(SystemExit) as exit_info:
        gpu_check.main(["--set", "bench_size=0"])
    assert "bench_size" in str(exit_info.value.code)


def test_chart_with_three_runners(tmp_path):
    results = [
        RaceResult("CPU, fp32", seconds=0.5, tflops=0.27, speedup=1.0),
        RaceResult("GPU, fp32", seconds=0.025, tflops=5.5, speedup=20.0),
        RaceResult("GPU, fp16", seconds=0.006, tflops=22.9, speedup=83.3),
    ]
    path = tmp_path / "sub" / "carrera.png"
    save_race_chart(results, path)
    assert path.is_file()
    assert path.stat().st_size > 10_000  # un PNG de verdad, no un archivo vacío
