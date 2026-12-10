"""La carrera de la etapa 3: dos formas de aprender, la misma red y el mismo tiempo de GPU.

- **Corregir errores** (`BackpropRunner`): la red de la etapa 2. Por cada tanda de 128
  dibujos, backprop le dice a cada uno de sus números hacia dónde moverse.
- **Evolución** (`EvolutionRunner`): 200 redes iguales a esa, criadas como los pilotos del
  Proyecto 1. Nadie le dice a ningún número hacia dónde ir: solo se sabe qué red tuvo menos
  error (el juego de "frío o caliente").

Los dos corredores tienen la misma forma: `step()` (una corrección, o una generación) y
`champion()` (la red que los representa ahora). `run_race` les toma el tiempo con un reloj de
ajedrez y, cada `check_every` segundos, les toma el simulacro (validación) con el reloj parado.
"""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass

import torch
from torch import nn

from digits.config import Config
from digits.data import Split, batches, to_inputs
from digits.evolution import Population, fitness, next_generation
from digits.models import MLP, count_parameters
from digits.training import correction_step, evaluate, snapshot

WARM_UP_STEPS = 3  # pasos de calentamiento sin reloj (como bench_warmup de la etapa 1)


class Stopwatch:
    """Un reloj de ajedrez: corre solo mientras el corredor entrena.

    Durante el simulacro se para, así medir no le come tiempo a nadie. Y como la GPU trabaja
    por su cuenta (la cocina donde dejás el pedido, etapa 1), antes de mirar la hora se la
    espera con `synchronize`: si no, el reloj mediría cuándo se pidió el trabajo, no cuándo se
    terminó.
    """

    def __init__(self, device: torch.device) -> None:
        self.device = device
        self.elapsed = 0.0  # segundos de entrenamiento acumulados

    def _wait_for_gpu(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    @contextmanager
    def running(self) -> Iterator[None]:
        self._wait_for_gpu()
        start = time.perf_counter()
        try:
            yield
        finally:
            self._wait_for_gpu()
            self.elapsed += time.perf_counter() - start


class BackpropRunner:
    """Corregir errores: una red simple que se corrige tanda por tanda (la de la etapa 2)."""

    method = "backprop"

    def __init__(
        self, cfg: Config, hidden_size: int, train: Split, device: torch.device, use_amp: bool
    ) -> None:
        torch.manual_seed(cfg.seed)  # los pesos iniciales al azar, siempre los mismos
        self.cfg, self.train, self.device, self.use_amp = cfg, train, device, use_amp
        self.hidden_size = hidden_size
        self.model = MLP(hidden_size).to(device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=cfg.lr)
        self.scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
        self.generator = torch.Generator().manual_seed(cfg.seed)  # el orden de las tandas
        self._order: Iterator[torch.Tensor] = iter(())
        self.steps = 0  # correcciones hechas
        self.images_seen = 0  # dibujos que miró para aprender

    @property
    def n_weights(self) -> int:
        return count_parameters(self.model)

    def step(self) -> None:
        """Una corrección con la tanda que sigue; al terminar una vuelta, baraja y arranca otra."""
        idx = next(self._order, None)
        if idx is None:  # vuelta nueva (época): mismo recorrido que en la etapa 2
            self._order = batches(len(self.train), self.cfg.batch_size, self.generator)
            idx = next(self._order)
        idx = idx.to(self.train.images.device)
        x = to_inputs(self.train.images[idx])
        y = self.train.labels[idx]
        self.model.train()  # el simulacro la deja en modo examen
        correction_step(self.model, x, y, self.optimizer, self.scaler, self.device, self.use_amp)
        self.steps += 1
        self.images_seen += len(idx)

    def champion(self) -> nn.Module:
        return self.model


class EvolutionRunner:
    """Evolución: `population` redes simples criadas como los pilotos del Proyecto 1."""

    method = "evolution"

    def __init__(
        self, cfg: Config, hidden_size: int, train: Split, device: torch.device, use_amp: bool
    ) -> None:
        self.cfg, self.train, self.use_amp = cfg, train, use_amp
        self.hidden_size = hidden_size
        # Todo el azar de la evolución (redes al nacer, dibujos, torneos, cruces y mutaciones)
        # sale de un sorteo que vive en el mismo lugar que las redes: en la GPU se sortean
        # millones de números por generación, y traerlos de la CPU sería lento.
        self.generator = torch.Generator(device=device).manual_seed(cfg.seed)
        self.population = Population.random(cfg.population, hidden_size, device, self.generator)
        self.leader = self.population.select(torch.tensor([0], device=device))
        self.steps = 0  # generaciones
        self.images_seen = 0  # dibujos mirados entre todas las redes

    @property
    def n_weights(self) -> int:
        return self.population.n_weights

    def step(self) -> None:
        """Una generación: calificar a todas con los mismos dibujos y criar la siguiente."""
        idx = torch.randint(
            0,
            len(self.train),
            (self.cfg.fitness_size,),
            device=self.train.images.device,
            generator=self.generator,
        )  # una muestra nueva en cada generación: así no se aprenden siempre los mismos
        x = to_inputs(self.train.images[idx])
        y = self.train.labels[idx]
        scores = fitness(self.population, x, y, self.use_amp)
        # El líder se guarda aparte (select copia): aunque no haya élite, no se pierde.
        self.leader = self.population.select(scores.argmax().reshape(1))
        self.population = next_generation(self.population, scores, self.cfg, self.generator)
        self.steps += 1
        self.images_seen += self.cfg.fitness_size * len(self.population)

    def champion(self) -> nn.Module:
        """La mejor red de la última generación calificada, como una red simple más."""
        return self.leader.to_mlp(0)


RUNNERS = (BackpropRunner, EvolutionRunner)


@dataclass(frozen=True)
class RacePoint:
    """Un simulacro durante la carrera."""

    seconds: float  # segundos de entrenamiento hasta ese momento (sin contar los simulacros)
    val_acc: float  # acierto en validación (0 a 1) del campeón en ese momento


@dataclass(frozen=True)
class RunResult:
    """Cómo le fue a una forma de aprender con un tamaño de red."""

    method: str  # "backprop" o "evolution"
    hidden_size: int  # neuronas de la capa oculta
    n_weights: int  # números ajustables de la red
    points: list[RacePoint]  # los simulacros, del segundo 0 al final
    steps: int  # correcciones (backprop) o generaciones (evolución)
    images_seen: int  # dibujos mirados para aprender (en la evolución, sumando todas las redes)
    seconds: float  # tiempo total de entrenamiento
    best_val_acc: float  # el mejor simulacro
    test_acc: float  # el examen final, rendido por la foto del mejor simulacro


def run_race(
    runner,
    cfg: Config,
    val: Split,
    test: Split,
    device: torch.device,
    use_amp: bool,
    on_point: Callable[[RacePoint], None] | None = None,
) -> RunResult:
    """Hace correr a `runner` durante `cfg.race_seconds` segundos de entrenamiento.

    Toma el simulacro en el segundo 0 (los dos largan del mismo lugar: al azar, ~10%), cada
    `cfg.check_every` segundos y al final. Se queda con la foto del mejor simulacro (no con la
    última, como en la etapa 2) y esa foto rinde el examen final. `val` y `test` tienen que
    estar ya en `device`.
    """
    watch = Stopwatch(device)
    points: list[RacePoint] = []
    best_acc, best_weights = -1.0, None

    def take_exam() -> None:
        nonlocal best_acc, best_weights
        model = runner.champion()
        _, acc, _ = evaluate(model, val, device, use_amp)
        points.append(RacePoint(watch.elapsed, acc))
        if acc > best_acc:  # estrictamente mejor: en un empate queda la primera
            best_acc, best_weights = acc, snapshot(model)
        if on_point is not None:
            on_point(points[-1])

    take_exam()
    next_check = cfg.check_every
    while watch.elapsed < cfg.race_seconds:
        with watch.running():
            runner.step()
        if watch.elapsed >= min(next_check, cfg.race_seconds):
            take_exam()
            while next_check <= watch.elapsed:
                next_check += cfg.check_every

    best = MLP(runner.hidden_size).to(device)
    best.load_state_dict(best_weights)
    _, test_acc, _ = evaluate(best, test, device, use_amp)
    return RunResult(
        method=runner.method,
        hidden_size=runner.hidden_size,
        n_weights=runner.n_weights,
        points=points,
        steps=runner.steps,
        images_seen=runner.images_seen,
        seconds=watch.elapsed,
        best_val_acc=best_acc,
        test_acc=test_acc,
    )


def warm_up(
    cfg: Config, hidden_size: int, train: Split, device: torch.device, use_amp: bool
) -> None:
    """Unos pasos de cada corredor sin reloj, antes de las carreras de cada tamaño.

    La primera vez que la GPU hace una cuenta de una forma nueva, PyTorch prepara sus
    herramientas y pide la memoria (como prender el horno): eso no tiene que caerle en el reloj
    a nadie. Se calienta con el mismo tamaño que va a correr: la evolución de 512 neuronas pide
    2 GB, y después de calentar los encuentra listos (PyTorch se los guarda).
    """
    for runner_class in RUNNERS:
        runner = runner_class(cfg, hidden_size, train, device, use_amp)
        for _ in range(WARM_UP_STEPS):
            runner.step()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
