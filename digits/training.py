"""Entrenar corrigiendo errores (backprop), época por época.

La analogía: un alumno que hace ejercicios de a tandas. Por cada tanda de 128 dibujos:
1. **adivina** (la red da sus puntajes del 0 al 9);
2. **le corrigen** (el "error" dice cuán lejos estuvo de la respuesta: chico si puso el puntaje
   más alto en el número correcto y bien seguro, grande si se equivocó con confianza);
3. **ajusta** cada uno de sus números un poquito, en la dirección que achica ese error. El
   "cuánto" de ese poquito es el ritmo de aprendizaje (`lr`).

A diferencia de la evolución del Proyecto 1 (probar cambios al azar y quedarse con los mejores),
acá cada peso sabe hacia dónde moverse: PyTorch calcula, para cada uno de los ~100.000 números,
"si te muevo un pelito para arriba, ¿el error sube o baja?". Eso es backprop.

Una época es una vuelta completa a los dibujos de entrenamiento. Al final de cada una, la red
rinde examen en validación; se guarda una foto de la mejor (no de la última).
"""

import time
from collections.abc import Callable
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from digits.config import Config
from digits.data import Mnist, Split, batches, random_moves, shifted, to_inputs
from digits.device import pick_device
from digits.models import build_model

EVAL_BATCH = 1000  # para evaluar no hace falta corregir nada: tandas grandes, más rápido


@dataclass(frozen=True)
class EpochStats:
    """Cómo le fue a la red en una época (aciertos de 0 a 1)."""

    epoch: int
    train_loss: float  # error promedio mientras practicaba (medido sobre la marcha)
    train_acc: float  # acierto mientras practicaba
    val_loss: float  # error en validación, al terminar la época
    val_acc: float  # acierto en validación: con esto se elige la mejor época
    seconds: float  # lo que tardó la época (practicar + rendir validación)


@dataclass
class TrainResult:
    """Lo que devuelve un entrenamiento completo."""

    model: nn.Module  # con los pesos de la mejor época, en modo evaluación
    history: list[EpochStats]
    best_epoch: int
    test_acc: float  # el examen final, con dibujos que nunca vio
    shifted_acc: float  # el mismo examen con cada dibujo corrido `test_shift` píxeles
    test_predictions: torch.Tensor  # lo que dijo para cada dibujo de test (en CPU)
    device: torch.device
    use_amp: bool  # si de verdad se usó fp16 (solo con GPU)


def snapshot(model: nn.Module) -> dict[str, torch.Tensor]:
    """Una foto de los pesos: una copia aparte, en la memoria de la compu.

    Como el `.copy()` del Proyecto 1: si guardáramos `model.state_dict()` sin copiar, la "foto"
    sería un link a los pesos vivos, y las épocas siguientes la irían pisando.
    """
    return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}


def _autocast(device: torch.device, use_amp: bool):
    """fp16 donde no molesta (multiplicar planillas); PyTorch deja en fp32 lo delicado."""
    return torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp)


@torch.no_grad()  # rendir examen no corrige nada: no hace falta anotar para el backprop
def evaluate(
    model: nn.Module,
    split: Split,
    device: torch.device,
    use_amp: bool,
    transform: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[float, float, torch.Tensor]:
    """Error promedio, acierto (0 a 1) y lo que dijo la red para cada dibujo de `split`.

    `transform` cambia los dibujos antes de mostrarlos (por ejemplo, correrlos).
    """
    model.eval()
    loss_sum, correct, predictions = 0.0, 0, []
    for idx in batches(len(split), EVAL_BATCH, None):
        idx = idx.to(split.images.device)
        x = to_inputs(split.images[idx]).to(device)
        y = split.labels[idx].to(device)
        if transform is not None:
            x = transform(x)
        with _autocast(device, use_amp):
            logits = model(x)
        loss_sum += F.cross_entropy(logits.float(), y, reduction="sum").item()
        guess = logits.argmax(dim=1)  # el número con el puntaje más alto
        correct += (guess == y).sum().item()
        predictions.append(guess.cpu())
    return loss_sum / len(split), correct / len(split), torch.cat(predictions)


def accuracy_by_digit(predictions: torch.Tensor, labels: torch.Tensor) -> list[float | None]:
    """El acierto de cada número por separado: de los 7 del examen, ¿qué parte leyó como 7?

    Diez números de 0 a 1 (None para un número que no aparece). El acierto total puede ser 99% y
    esconder un número flojo: acá se ve cuál.
    """
    predictions, labels = predictions.cpu(), labels.cpu()
    scores: list[float | None] = []
    for digit in range(10):
        mine = labels == digit
        scores.append((predictions[mine] == digit).float().mean().item() if mine.any() else None)
    return scores


def correction_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Una corrección con una tanda: adivinar, medir el error y ajustar todos los pesos.

    Devuelve el error de la tanda y los puntajes que dio la red (para contar aciertos). La usan
    el entrenamiento por épocas (etapa 2) y la carrera contra la evolución (etapa 3).
    """
    # 1. Adivinar.
    with _autocast(device, use_amp):
        logits = model(x)
        # 2. Corregir: cross entropy, el error de "estar seguro de la respuesta equivocada".
        loss = F.cross_entropy(logits, y)

    # 3. Ajustar. backward() calcula hacia dónde moverse cada peso (backprop) y step() los
    # mueve un paso de tamaño `lr`. El scaler agranda el error antes del backward para que
    # en fp16 los números chiquitos no se redondeen a cero, y lo achica antes del paso.
    optimizer.zero_grad(set_to_none=True)  # borrar las correcciones de la tanda anterior
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    return loss, logits


def train_one_epoch(
    model: nn.Module,
    split: Split,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    cfg: Config,
    device: torch.device,
    use_amp: bool,
    generator: torch.Generator,
) -> tuple[float, float]:
    """Una vuelta a los dibujos de entrenamiento, corrigiendo una vez por tanda.

    Devuelve el error promedio y el acierto medidos mientras practicaba.
    """
    model.train()
    # Las cuentas se acumulan en la GPU y se leen una vez al final: leerlas en cada tanda
    # obligaría a esperar a la GPU 430 veces por época (la lección del synchronize).
    loss_sum = torch.zeros((), device=device)
    correct = torch.zeros((), device=device, dtype=torch.long)
    for idx in batches(len(split), cfg.batch_size, generator):
        idx = idx.to(split.images.device)
        x = to_inputs(split.images[idx]).to(device)
        y = split.labels[idx].to(device)
        if cfg.augment:  # practicar con el papel un poco movido
            x = random_moves(x, cfg.max_shift, cfg.max_rotation, generator)
        loss, logits = correction_step(model, x, y, optimizer, scaler, device, use_amp)
        loss_sum += loss.detach().float() * len(y)
        correct += (logits.argmax(dim=1) == y).sum()
    return loss_sum.item() / len(split), correct.item() / len(split)


def fit(
    cfg: Config, data: Mnist, on_epoch: Callable[[EpochStats], None] | None = None
) -> TrainResult:
    """Entrena la red de `cfg.model` con `data` y se queda con la mejor época en validación.

    `on_epoch` se llama al final de cada época (para imprimir la fila o regrabar el gráfico).
    """
    torch.manual_seed(cfg.seed)  # los pesos iniciales al azar, siempre los mismos
    generator = torch.Generator().manual_seed(cfg.seed)  # el orden de las tandas y los movidos
    device = pick_device(cfg.device)
    use_amp = cfg.use_amp and device.type == "cuda"  # fp16 solo rinde (y anda bien) en la GPU

    model = build_model(cfg).to(device)
    # Adam: un ajustador que, además del paso `lr`, lleva la cuenta de hacia dónde se venía
    # moviendo cada peso y lo acompaña (como un ciclista que no frena en cada pozo).
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    scaler = torch.amp.GradScaler(device.type, enabled=use_amp)
    train, val, test = (split.to(device) for split in (data.train, data.val, data.test))

    history: list[EpochStats] = []
    best_acc, best_epoch, best_weights = -1.0, 0, snapshot(model)
    for epoch in range(1, cfg.epochs + 1):
        start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train, optimizer, scaler, cfg, device, use_amp, generator
        )
        val_loss, val_acc, _ = evaluate(model, val, device, use_amp)  # .item() ya espera a la GPU
        stats = EpochStats(
            epoch, train_loss, train_acc, val_loss, val_acc, time.perf_counter() - start
        )
        history.append(stats)
        if val_acc > best_acc:  # estrictamente mejor: en un empate queda la primera
            best_acc, best_epoch, best_weights = val_acc, epoch, snapshot(model)
        if on_epoch is not None:
            on_epoch(stats)

    model.load_state_dict(best_weights)  # el campeón es el de validación, no el último
    _, test_acc, predictions = evaluate(model, test, device, use_amp)
    shift_generator = torch.Generator().manual_seed(cfg.seed)  # siempre el mismo examen corrido
    _, shifted_acc, _ = evaluate(
        model, test, device, use_amp, lambda x: shifted(x, cfg.test_shift, shift_generator)
    )
    return TrainResult(
        model, history, best_epoch, test_acc, shifted_acc, predictions, device, use_amp
    )
