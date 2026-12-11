"""Tests del programa evolve.py: qué imprime y qué deja guardado (con dígitos de mentira)."""

import csv
import importlib.util
from pathlib import Path

import pytest
import torch


def _load_evolve():
    """evolve.py cargado por su ruta, con un nombre propio (como train.py en sus tests)."""
    path = Path(__file__).resolve().parents[1] / "evolve.py"
    spec = importlib.util.spec_from_file_location("p02_evolve", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


evolve = _load_evolve()

QUICK = [
    f"--set={pair}"
    for pair in (
        "device=cpu",
        "race_sizes=8,16",
        "race_seconds=0.3",
        "check_every=0.1",
        "population=10",
        "elite=1",
        "fitness_size=50",
        "batch_size=32",
    )
]


def test_evolve_saves_everything(fake_mnist):
    results = evolve.main(QUICK, data=fake_mnist)
    assert [(r.hidden_size, r.method) for r in results] == [
        (8, "backprop"),
        (8, "evolution"),
        (16, "backprop"),
        (16, "evolution"),
    ]
    run = Path("runs/p02/evolucion")
    with (run / "carrera.csv").open(encoding="utf-8") as file:
        points = list(csv.DictReader(file))
    assert {"method", "hidden_size", "n_weights", "seconds", "val_acc"} <= set(points[0])
    assert {(p["method"], p["hidden_size"]) for p in points} == {
        ("backprop", "8"),
        ("evolution", "8"),
        ("backprop", "16"),
        ("evolution", "16"),
    }
    with (run / "resumen.csv").open(encoding="utf-8") as file:
        summary = list(csv.DictReader(file))
    assert len(summary) == 4
    assert {"steps", "images_seen", "best_val_acc", "test_acc"} <= set(summary[0])
    assert (run / "carrera.png").stat().st_size > 0


def test_prints_the_table_and_the_verdict(fake_mnist, capsys):
    evolve.main(QUICK, data=fake_mnist)
    out = capsys.readouterr().out
    assert "corregir errores" in out
    assert "evolución" in out
    assert "examen" in out
    assert "6.370" in out  # los números ajustables de la red de 8 neuronas, con punto de miles
    assert "runs/p02/evolucion/" in out


def test_bad_knob_exits_cleanly(fake_mnist):
    with pytest.raises(SystemExit) as error:
        evolve.main(["--set", "race_sizes=8,0"], data=fake_mnist)
    assert "race_sizes" in str(error.value)


def test_cuda_without_gpu_exits_cleanly(fake_mnist, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as error:
        evolve.main(["--set", "device=cuda"], data=fake_mnist)
    assert "device=cpu" in str(error.value)


def test_more_errors():
    from digits.report import more_errors

    assert more_errors(0.97, 0.88) == "4 veces más errores"  # 3% de errores contra 12%
    assert more_errors(0.90, 0.88) == "1,2 veces más errores"
    assert more_errors(0.90, 0.92) == "menos errores"  # si la evolución gana, que lo diga
    assert more_errors(1.0, 0.9) == "errores, contra ninguno"


# --- Etapa 6: el gráfico en inglés, para el README ----------------------------------------------
def test_more_errors_in_english():
    from digits.report import more_errors

    assert more_errors(0.97, 0.88, "en") == "4× more errors"
    assert more_errors(0.90, 0.88, "en") == "1.2× more errors"  # punto decimal, no coma
    assert more_errors(0.90, 0.92, "en") == "fewer errors"


def test_redraw_a_saved_race_without_training(fake_mnist, capsys):
    results = evolve.main(QUICK, data=fake_mnist)
    run = Path("runs/p02/evolucion")
    assert evolve.load_results(run) == results  # lo guardado vuelve tal cual
    evolve.main(["--redraw", str(run), "--lang", "en"])  # sin datos: no entrena
    assert (run / "carrera-en.png").stat().st_size > 0
    assert "carrera-en.png" in capsys.readouterr().out


def test_english_chart_while_racing(fake_mnist):
    evolve.main([*QUICK, "--lang", "en"], data=fake_mnist)
    assert (Path("runs/p02/evolucion") / "carrera-en.png").stat().st_size > 0


def test_redraw_without_a_race_exits_cleanly():
    with pytest.raises(SystemExit) as error:
        evolve.main(["--redraw", "no/existe"])
    assert "No pude leer la carrera" in str(error.value)
