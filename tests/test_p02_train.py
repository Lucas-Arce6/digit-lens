"""Tests del programa train.py: qué imprime y qué deja guardado (con dígitos de mentira)."""

import csv
import importlib.util
from pathlib import Path

import pytest
import torch


def _load_train():
    """train.py del Proyecto 2, cargado por su ruta y con un nombre propio.

    El Proyecto 1 también tiene un train.py: corriendo todo el taller junto, `import train`
    agarraría el que pytest haya cargado primero (el de los autos).
    """
    path = Path(__file__).resolve().parents[1] / "train.py"
    spec = importlib.util.spec_from_file_location("p02_train", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


train = _load_train()

QUICK = ["--set", "device=cpu", "--set", "epochs=2", "--set", "batch_size=32"]


def test_train_saves_everything(fake_mnist):
    train.main([*QUICK, "--set", "hidden_size=16"], data=fake_mnist)
    run = Path("runs/p02/mlp")
    with (run / "historia.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 2
    assert {"epoch", "train_loss", "train_acc", "val_loss", "val_acc", "seconds"} <= set(rows[0])
    for name in ("entrenamiento.png", "errores.png", "neuronas.png"):
        assert (run / name).stat().st_size > 0
    saved = torch.load(Path("checkpoints/p02/mlp.pt"), weights_only=True)  # sin código ajeno
    assert saved["config"]["model"] == "mlp"
    assert saved["state_dict"]["hidden.weight"].shape == (16, 784)
    assert 0.0 <= saved["test_acc"] <= 1.0


def test_cnn_has_no_neurons_gallery(fake_mnist):
    train.main([*QUICK, "--set", "model=cnn"], data=fake_mnist)
    assert Path("runs/p02/cnn/entrenamiento.png").exists()
    assert not Path("runs/p02/cnn/neuronas.png").exists()  # eso es de la red simple


def test_prints_epochs_and_summary(fake_mnist, capsys):
    train.main(QUICK, data=fake_mnist)
    out = capsys.readouterr().out
    assert "época" in out
    assert "test" in out
    assert "%" in out
    assert "corrido 3 píxeles" in out
    assert "runs/p02/mlp/" in out  # con barras de un solo tipo, también en Windows


def test_bad_knob_exits_cleanly(fake_mnist):
    with pytest.raises(SystemExit) as error:
        train.main(["--set", "model=rnn"], data=fake_mnist)
    assert "cnn" in str(error.value)


def test_cuda_without_gpu_exits_cleanly(fake_mnist, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    with pytest.raises(SystemExit) as error:
        train.main(["--set", "device=cuda"], data=fake_mnist)
    assert "device=cpu" in str(error.value)


def test_short_epochs_print_in_ms(capsys):
    # Con tandas enormes una época tarda milisegundos: "0,0 s" diría que no tardó nada.
    from digits.training import EpochStats

    train.print_epoch(EpochStats(1, 0.5, 0.9, 0.4, 0.91, 0.034), is_best=True)
    assert "34 ms" in capsys.readouterr().out


def test_augment_explains_the_training_curve(fake_mnist, monkeypatch):
    # Con dibujos movidos, entrenamiento se mide sobre dibujos más difíciles: puede quedar
    # por debajo de validación sin que sea un error. El gráfico tiene que decirlo.
    subtitles = []

    def fake_chart(history, best_epoch, path, title, subtitle=""):
        subtitles.append(subtitle)

    monkeypatch.setattr(train, "save_training_chart", fake_chart)
    train.main([*QUICK, "--set", "augment=sí"], data=fake_mnist)
    assert subtitles and all("movidos" in s for s in subtitles)
    subtitles.clear()
    train.main(QUICK, data=fake_mnist)
    assert all(s == "" for s in subtitles)


def test_train_saves_where_out_says(fake_mnist):
    # La red de la app se entrena con --out models/cnn.pt: viaja con el proyecto.
    train.main([*QUICK, "--set", "model=cnn", "--out", "modelos/red.pt"], data=fake_mnist)
    saved = torch.load(Path("modelos/red.pt"), weights_only=True)
    assert saved["config"]["model"] == "cnn"
    assert 0.0 <= saved["shifted_acc"] <= 1.0  # la app muestra los dos exámenes
    assert not Path("checkpoints/p02/cnn.pt").exists()


def test_train_saves_digit_scores(fake_mnist):
    # El acierto por número en el examen de MNIST: con él, la app compara tu letra número por
    # número. El test de mentira tiene 20 de cada número: el promedio de los 10 da el total.
    result = train.main([*QUICK, "--set", "model=cnn", "--out", "red.pt"], data=fake_mnist)
    scores = torch.load(Path("red.pt"), weights_only=True)["test_acc_by_digit"]
    assert len(scores) == 10 and all(0.0 <= score <= 1.0 for score in scores)
    assert sum(scores) / 10 == pytest.approx(result.test_acc)
