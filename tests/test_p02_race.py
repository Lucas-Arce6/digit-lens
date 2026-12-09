"""Tests de la carrera: el reloj de ajedrez y los dos corredores (etapa 3)."""

import time

import pytest
import torch

from digits import race
from digits.config import Config
from digits.models import MLP
from digits.race import BackpropRunner, EvolutionRunner, Stopwatch, run_race, warm_up
from digits.training import evaluate

CPU = torch.device("cpu")


def quick_cfg(**changes) -> Config:
    base = {
        "device": "cpu",
        "batch_size": 32,
        "population": 20,
        "elite": 2,
        "fitness_size": 100,
        "race_seconds": 1.0,
        "check_every": 0.25,
        "race_sizes": "16",
    }
    return Config(**(base | changes))


def test_stopwatch_counts_only_while_running():
    watch = Stopwatch(CPU)
    with watch.running():
        time.sleep(0.05)
    time.sleep(0.1)  # el simulacro: con el reloj parado
    with watch.running():
        time.sleep(0.05)
    # Margen ancho: en Windows, con la compu ocupada, un sleep puede tardar de más.
    assert 0.09 < watch.elapsed < 0.25


class FakeRunner:
    """Un corredor de mentira: cada paso tarda 20 ms y marca su foto en un sesgo."""

    method = "fake"
    hidden_size = 4

    def __init__(self):
        self.model = MLP(4)
        self.steps = 0
        self.images_seen = 0
        with torch.no_grad():
            self.model.out.bias.zero_()

    @property
    def n_weights(self) -> int:
        return 1

    def step(self) -> None:
        time.sleep(0.02)
        self.steps += 1
        self.images_seen += 10
        with torch.no_grad():
            self.model.out.bias[0] = self.steps  # la foto número `steps`

    def champion(self):
        return self.model


def test_race_starts_at_zero_and_respects_the_clock(fake_mnist, monkeypatch):
    slow_exam = []

    def slow_evaluate(model, split, device, use_amp, transform=None):
        time.sleep(0.05)  # simulacro lento: no tiene que contar en la carrera
        slow_exam.append(1)
        return 0.0, 0.5, None

    monkeypatch.setattr(race, "evaluate", slow_evaluate)
    cfg = quick_cfg(race_seconds=0.3, check_every=0.1)
    start = time.perf_counter()
    result = run_race(FakeRunner(), cfg, fake_mnist.val, fake_mnist.test, CPU, False)
    wall = time.perf_counter() - start

    assert result.points[0].seconds == 0.0  # todos largan del mismo lugar
    seconds = [p.seconds for p in result.points]
    assert seconds == sorted(seconds)
    assert 0.3 <= result.seconds < 0.3 + 0.05  # se pasa como mucho por un paso
    assert result.points[-1].seconds == result.seconds  # el último simulacro, al final
    assert 4 <= len(result.points) <= 6  # en el 0 y más o menos cada 0,1 s
    assert wall > result.seconds + 0.05 * (len(slow_exam) - 1)  # el simulacro no se contó
    assert result.steps == round(result.images_seen / 10)


def test_race_keeps_the_best_snapshot_for_the_exam(fake_mnist, monkeypatch):
    # El simulacro dice que la mejor foto es la 2; el examen final tiene que rendirlo esa.
    val_by_snapshot = {0: 0.1, 1: 0.5, 2: 0.9, 3: 0.3}

    def fake_evaluate(model, split, device, use_amp, transform=None):
        snapshot = round(model.out.bias[0].item())
        if split is fake_mnist.val:
            return 0.0, val_by_snapshot.get(snapshot, 0.2), None
        return 0.0, snapshot / 100, None  # el examen "dice" qué foto lo rindió

    monkeypatch.setattr(race, "evaluate", fake_evaluate)
    cfg = quick_cfg(race_seconds=0.15, check_every=0.001)  # un simulacro por paso
    result = run_race(FakeRunner(), cfg, fake_mnist.val, fake_mnist.test, CPU, False)
    assert result.best_val_acc == 0.9
    assert result.test_acc == 0.02  # lo rindió la foto 2, no la última


# Pasos fijos, no segundos: que aprenda no puede depender de qué tan rápida esté la compu.
# La evolución necesita más pasos: cada generación solo sabe quién tuvo menos error.
LEARNING_STEPS = {BackpropRunner: 60, EvolutionRunner: 200}


@pytest.mark.parametrize("runner_class", [BackpropRunner, EvolutionRunner])
def test_both_runners_learn_the_fake_digits(fake_mnist, runner_class):
    runner = runner_class(quick_cfg(), 16, fake_mnist.train, CPU, use_amp=False)
    _, before, _ = evaluate(runner.champion(), fake_mnist.val, CPU, False)
    for _ in range(LEARNING_STEPS[runner_class]):
        runner.step()
    _, after, _ = evaluate(runner.champion(), fake_mnist.val, CPU, False)
    assert before < 0.3  # al azar, más o menos 1 de cada 10
    assert after > 0.6


@pytest.mark.parametrize("runner_class", [BackpropRunner, EvolutionRunner])
def test_race_reports_each_runner(fake_mnist, runner_class):
    cfg = quick_cfg(race_seconds=0.2, check_every=0.1)
    runner = runner_class(cfg, 16, fake_mnist.train, CPU, use_amp=False)
    result = run_race(runner, cfg, fake_mnist.val, fake_mnist.test, CPU, False)
    assert result.method == runner_class.method
    assert result.hidden_size == 16
    assert result.n_weights == 784 * 16 + 16 + 16 * 10 + 10
    assert result.points[0].seconds == 0.0
    assert result.steps > 0
    assert result.best_val_acc == max(p.val_acc for p in result.points)
    assert 0.0 <= result.test_acc <= 1.0


def test_evolution_counts_every_look(fake_mnist):
    # Cada generación, las 20 redes miran 100 dibujos cada una: 2.000 miradas.
    cfg = quick_cfg()
    runner = EvolutionRunner(cfg, 8, fake_mnist.train, CPU, use_amp=False)
    runner.step()
    runner.step()
    assert runner.steps == 2
    assert runner.images_seen == 2 * 20 * 100


def test_backprop_goes_through_every_drawing(fake_mnist):
    # 600 dibujos en tandas de 32: 19 correcciones por vuelta, y la vuelta siguiente arranca sola.
    cfg = quick_cfg()
    runner = BackpropRunner(cfg, 8, fake_mnist.train, CPU, use_amp=False)
    for _ in range(19):
        runner.step()
    assert runner.images_seen == 600
    runner.step()
    assert runner.images_seen == 632


def test_evolution_leader_is_the_best_scored_network(fake_mnist, monkeypatch):
    cfg = quick_cfg(elite=0)  # sin élite, la población puede perder a su mejor: el líder no
    runner = EvolutionRunner(cfg, 8, fake_mnist.train, CPU, use_amp=False)
    before = runner.population
    scores = torch.zeros(cfg.population)
    scores[7] = 1.0  # la red 7 es la de menos error
    monkeypatch.setattr(race, "fitness", lambda *args: scores)
    runner.step()
    torch.testing.assert_close(runner.leader.hidden_w[0], before.hidden_w[7])
    champion = runner.champion()
    assert isinstance(champion, MLP)
    torch.testing.assert_close(champion.hidden.weight, before.hidden_w[7])


def test_warm_up_runs_both_without_counting(fake_mnist):
    warm_up(quick_cfg(), 16, fake_mnist.train, CPU, use_amp=False)  # no explota ni deja nada
