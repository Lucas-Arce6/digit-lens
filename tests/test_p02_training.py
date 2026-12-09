"""Tests del entrenamiento: que aprenda, que guarde la mejor época de verdad y que repita."""

import math

import pytest
import torch

from digits import training
from digits.config import Config
from digits.models import MLP
from digits.training import fit, snapshot

needs_gpu = pytest.mark.skipif(not torch.cuda.is_available(), reason="hace falta una GPU con CUDA")

# Chico y en CPU: 600 dígitos de mentira, tandas de 32, red de 32 neuronas.
QUICK = {
    "device": "cpu",
    "batch_size": 32,
    "hidden_size": 32,
    "conv1_channels": 4,
    "conv2_channels": 8,
}


@pytest.mark.parametrize("model", ["mlp", "cnn"])
def test_fit_learns_fake_digits(fake_mnist, model):
    result = fit(Config(model=model, epochs=3, **QUICK), fake_mnist)
    first, last = result.history[0], result.history[-1]
    assert last.val_acc > 0.9
    assert last.train_loss < first.train_loss  # el error baja: se está corrigiendo
    assert 0.0 <= result.test_acc <= 1.0 and 0.0 <= result.shifted_acc <= 1.0
    assert len(result.test_predictions) == len(fake_mnist.test)


def test_snapshot_is_a_copy():
    model = MLP(hidden_size=8)
    photo = snapshot(model)
    before = model.hidden.weight.detach().clone()
    with torch.no_grad():
        model.hidden.weight.add_(1.0)  # la red sigue aprendiendo después de la foto...
    assert torch.equal(photo["hidden.weight"], before)  # ...y la foto no cambia (.copy())


def test_keeps_the_best_epoch(fake_mnist, monkeypatch):
    # Los dígitos de mentira son fáciles (100% enseguida): le dictamos a validación unos
    # aciertos que suben y bajan, y anotamos los pesos que tenía la red en cada examen.
    scripted = iter([0.5, 0.9, 0.7, 0.6])
    photos = []
    real_evaluate = training.evaluate

    def scripted_evaluate(model, split, device, use_amp, transform=None):
        loss, acc, predictions = real_evaluate(model, split, device, use_amp, transform)
        if split.labels.shape == fake_mnist.val.labels.shape and len(photos) < 4:
            photos.append(snapshot(model))
            acc = next(scripted)
        return loss, acc, predictions

    monkeypatch.setattr(training, "evaluate", scripted_evaluate)
    seen = []
    result = fit(Config(epochs=4, **QUICK), fake_mnist, on_epoch=seen.append)

    assert [s.epoch for s in seen] == [1, 2, 3, 4]
    assert result.best_epoch == 2
    weights = snapshot(result.model)
    assert all(torch.equal(weights[k], photos[1][k]) for k in weights)  # la de la época 2...
    assert not all(torch.equal(weights[k], photos[3][k]) for k in weights)  # ...no la última


def test_amp_ignored_on_cpu(fake_mnist):
    result = fit(Config(epochs=1, use_amp=True, **QUICK), fake_mnist)
    assert result.use_amp is False
    assert result.device.type == "cpu"


def test_fit_is_repeatable(fake_mnist):
    cfg = Config(epochs=2, augment=True, **QUICK)
    first = [(s.train_loss, s.val_acc) for s in fit(cfg, fake_mnist).history]
    again = [(s.train_loss, s.val_acc) for s in fit(cfg, fake_mnist).history]
    assert first == again  # misma semilla, misma historia


def test_augment_runs(fake_mnist):
    result = fit(Config(epochs=1, augment=True, model="cnn", **QUICK), fake_mnist)
    assert len(result.history) == 1


@needs_gpu
def test_amp_on_gpu_learns_and_stays_finite(fake_mnist):
    cfg = Config(**{**QUICK, "device": "cuda"}, epochs=3, use_amp=True)
    result = fit(cfg, fake_mnist)
    assert result.use_amp is True
    assert all(math.isfinite(s.train_loss) and math.isfinite(s.val_loss) for s in result.history)
    assert result.history[-1].val_acc > 0.9
