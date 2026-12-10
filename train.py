"""Etapa 2: entrenar una red con MNIST y ver cómo baja el error y sube el acierto.

Imprime una fila por época mientras entrena y, al final, el examen de test (dibujos que nunca
vio) y el mismo examen con los dibujos corridos. Deja en `runs/p02/<red>/` la historia (CSV), el
gráfico del entrenamiento (se regraba en cada época: se puede mirar mientras entrena), la galería
de errores y, en la red simple, qué busca cada neurona. La red queda en `checkpoints/p02/`.
Correr desde la carpeta neural_networks, con el .venv activado:

    python proyectos/p02_numeros/train.py                          # la red simple
    python proyectos/p02_numeros/train.py --set model=cnn          # la convolucional
    python proyectos/p02_numeros/train.py --set lr=0.1             # tocar una perilla

La red de la app (etapa 4) sale de la receta medida en la etapa 2 y se guarda con el proyecto:

    python proyectos/p02_numeros/train.py --set model=cnn --set conv1_channels=16
        --set conv2_channels=32 --set augment=sí --set lr=0.003 --set epochs=20
        --out proyectos/p02_numeros/models/cnn.pt

La primera vez baja MNIST (unos 11 MB) a `data/mnist/`.
"""

import argparse
import csv
from dataclasses import asdict, fields
from pathlib import Path

import torch

from digits.config import Config
from digits.data import DATA_DIR, Mnist, load_mnist
from digits.device import pick_device
from digits.models import build_model, count_parameters
from digits.report import save_mistakes_gallery, save_neurons_gallery, save_training_chart
from digits.text import decimal, percent, thousands
from digits.training import EpochStats, TrainResult, accuracy_by_digit, fit, snapshot

RUNS = Path("runs/p02")
CHECKPOINTS = Path("checkpoints/p02")
NAMES = {"mlp": "la red simple", "cnn": "la convolucional"}
COLUMNS = (
    ("época", 5),
    ("error entr.", 13),
    ("acierto entr.", 15),
    ("error valid.", 14),
    ("acierto valid.", 16),
    ("tiempo", 9),
)


def _seconds(value: float) -> str:
    """'11,5 s', o en milisegundos si es menos de 1 s: con tandas enormes una época tarda
    milisegundos, y "0,0 s" se leería como si no hubiera tardado nada."""
    return f"{value * 1000:.0f} ms" if value < 1 else f"{decimal(value)} s"


def print_header(cfg: Config, data: Mnist, device: torch.device, use_amp: bool) -> None:
    """La ficha: qué red, cuántos números ajustables, dónde corre y con cuántos dibujos."""
    params = count_parameters(build_model(cfg))
    where = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    amp = "sí" if use_amp else ("no" if device.type == "cuda" else "no (solo con GPU)")
    print(f"\nEntrenando {NAMES[cfg.model]} ({cfg.model}): {thousands(params)} números ajustables")
    print(f"Dónde: {where} · fp16: {amp} · ritmo (lr): {cfg.lr} · tanda: {cfg.batch_size}")
    print(
        f"Dibujos: {thousands(len(data.train))} para entrenar · {thousands(len(data.val))} de "
        f"validación · {thousands(len(data.test))} de test"
        + (" · practicando con dibujos movidos" if cfg.augment else "")
    )
    print("\n" + "".join(f"{name:>{width}}" for name, width in COLUMNS))


def print_epoch(stats: EpochStats, is_best: bool) -> None:
    """Una fila de la tabla: cómo le fue en la época (la mejor hasta ahora, marcada)."""
    values = (
        str(stats.epoch),
        decimal(stats.train_loss, 3),
        percent(stats.train_acc, 2),
        decimal(stats.val_loss, 3),
        percent(stats.val_acc, 2),
        _seconds(stats.seconds),
    )
    row = "".join(f"{value:>{width}}" for value, (_, width) in zip(values, COLUMNS))
    print(row + ("   la mejor hasta ahora" if is_best else ""), flush=True)


def print_summary(cfg: Config, result: TrainResult, data: Mnist, run: Path, ckpt: Path) -> None:
    best = result.history[result.best_epoch - 1]
    total = sum(s.seconds for s in result.history)
    wrong = len(data.test) - round(result.test_acc * len(data.test))
    print(f"\nMejor época: {result.best_epoch} (acierto en validación {percent(best.val_acc, 2)})")
    print(
        f"Examen final, {thousands(len(data.test))} dibujos de test que nunca vio: "
        f"{percent(result.test_acc, 2)} ({thousands(wrong)} errores)"
    )
    print(
        f"El mismo examen con cada dibujo corrido {cfg.test_shift} píxeles: "
        f"{percent(result.shifted_acc, 2)}"
    )
    print(
        f"Tiempo entrenando: {_seconds(total)} ({_seconds(total / len(result.history))} por época)"
    )
    print(
        f"\nGuardado en {run.as_posix()}/ (historia.csv y gráficos) y la red en {ckpt.as_posix()}"
    )


def save_history(history: list[EpochStats], path: Path) -> None:
    """La historia en una planilla (CSV): una fila por época."""
    path.parent.mkdir(parents=True, exist_ok=True)
    names = [f.name for f in fields(EpochStats)]
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=names)
        writer.writeheader()
        writer.writerows(asdict(s) for s in history)


def main(argv: list[str] | None = None, data: Mnist | None = None) -> TrainResult:
    parser = argparse.ArgumentParser(description="Entrenar una red con MNIST (etapa 2).")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="perilla=valor",
        help="cambiar una perilla de Config, por ejemplo --set model=cnn",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        metavar="RUTA",
        help="dónde guardar la red (si no, checkpoints/p02/<red>.pt)",
    )
    args = parser.parse_args(argv)
    try:
        cfg = Config.with_overrides(args.set)
        device = pick_device(cfg.device)  # si pediste la GPU y no hay, frena acá con el porqué
        if data is None:
            if not DATA_DIR.exists():
                print("Bajando MNIST (unos 11 MB, solo la primera vez)...")
            data = load_mnist(cfg)
    except (ValueError, RuntimeError) as error:
        raise SystemExit(f"\nNo pude entrenar: {error}") from None

    run = RUNS / cfg.model
    title = f"Entrenando {NAMES[cfg.model]} con MNIST"
    # Con dibujos movidos, "entrenamiento" se mide sobre dibujos más difíciles que los de
    # validación: que quede por debajo no es un error. El gráfico lo aclara.
    subtitle = (
        "Practicando con dibujos movidos: el acierto de entrenamiento se mide sobre dibujos "
        "movidos (más difíciles) y puede quedar por debajo del de validación"
        if cfg.augment
        else ""
    )
    print_header(cfg, data, device, cfg.use_amp and device.type == "cuda")
    history: list[EpochStats] = []

    def on_epoch(stats: EpochStats) -> None:
        is_best = all(stats.val_acc > s.val_acc for s in history)
        history.append(stats)
        print_epoch(stats, is_best)
        best = max(history, key=lambda s: s.val_acc).epoch  # empate: la primera
        save_training_chart(history, best, run / "entrenamiento.png", title, subtitle)

    result = fit(cfg, data, on_epoch)

    save_history(result.history, run / "historia.csv")
    save_training_chart(
        result.history, result.best_epoch, run / "entrenamiento.png", title, subtitle
    )
    save_mistakes_gallery(
        data.test.images, result.test_predictions, data.test.labels, run / "errores.png"
    )
    if cfg.model == "mlp":
        save_neurons_gallery(result.model.hidden.weight, run / "neuronas.png")
    ckpt = args.out if args.out is not None else CHECKPOINTS / f"{cfg.model}.pt"
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": snapshot(result.model),
            "config": asdict(cfg),
            "test_acc": result.test_acc,
            "shifted_acc": result.shifted_acc,
            # El acierto de cada número en el examen (etapa 5: tu letra contra MNIST, por número).
            "test_acc_by_digit": accuracy_by_digit(result.test_predictions, data.test.labels),
        },
        ckpt,
    )
    print_summary(cfg, result, data, run, ckpt)
    return result


if __name__ == "__main__":
    main()
