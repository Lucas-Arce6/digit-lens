"""Etapa 3: evolución contra corregir errores, con la misma red y el mismo tiempo de GPU.

Para cada tamaño de red simple (8, 32, 128 y 512 neuronas, de fábrica) corren dos formas de
aprender, una después de la otra, `race_seconds` segundos de GPU cada una:
- **corregir errores**: la red de la etapa 2 (backprop con Adam, tandas de 128);
- **evolución**: 200 redes como esa, criadas como los pilotos del Proyecto 1.

Imprime una fila por corrida y, al final, cuántos errores más hace la evolución en el examen.
Deja en `runs/p02/evolucion/` los simulacros (carrera.csv), una fila por corrida (resumen.csv)
y el gráfico (carrera.png, se regraba después de cada corrida). Correr desde la carpeta
neural_networks, con el .venv activado:

    python proyectos/p02_numeros/evolve.py                                  # ~3 minutos
    python proyectos/p02_numeros/evolve.py --set race_sizes=8,128 --set race_seconds=10
    python proyectos/p02_numeros/evolve.py --set mutation_strength=0.3      # la de los autos
    python proyectos/p02_numeros/evolve.py --lang en                        # gráfico en inglés

Para volver a dibujar el gráfico de una carrera ya corrida, sin entrenar (etapa 6: el del
README, en inglés):

    python proyectos/p02_numeros/evolve.py --redraw runs/p02/evolucion --lang en
"""

import argparse
import csv
import math
from dataclasses import asdict, fields
from pathlib import Path

import torch

from digits.config import Config
from digits.data import DATA_DIR, load_mnist
from digits.device import pick_device
from digits.race import RUNNERS, RacePoint, RunResult, run_race, warm_up
from digits.report import METHOD_NAMES, more_errors, save_evolution_chart
from digits.text import decimal, percent, thousands

RUNS = Path("runs/p02/evolucion")
COLUMNS = (
    ("neuronas", 9),
    ("números", 10),
    ("forma de aprender", 20),
    ("pasos", 9),
    ("dibujos mirados", 18),
    ("mejor simulacro", 17),
    ("examen", 9),
)
SUMMARY_FIELDS = [f.name for f in fields(RunResult) if f.name != "points"]


def print_header(cfg: Config, device: torch.device, use_amp: bool) -> None:
    where = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    print(
        f"\nLa misma red simple, dos formas de aprender, {decimal(cfg.race_seconds, 0)} s de "
        f"GPU cada una · {where} · fp16: {'sí' if use_amp else 'no'}"
    )
    print(f"Corregir errores: Adam, ritmo (lr) {cfg.lr}, tandas de {cfg.batch_size} dibujos")
    print(
        f"Evolución: {cfg.population} redes por generación, élite {cfg.elite}, torneo de "
        f"{cfg.tournament_size}, muta {decimal(cfg.mutation_rate * 100, 0)}% de los números "
        f"(empujón de ±{cfg.mutation_strength}), puntaje con {thousands(cfg.fitness_size)} "
        "dibujos"
    )
    print(
        "\npasos: correcciones (corregir errores) o generaciones (evolución). Dibujos mirados: "
        "en la evolución, sumando todas las redes"
    )
    print("\n" + "".join(f"{name:>{width}}" for name, width in COLUMNS))


def print_row_start(hidden_size: int, n_weights: int, method: str) -> None:
    """La primera parte de la fila, antes de correr: así se ve qué está corriendo."""
    values = (str(hidden_size), thousands(n_weights), METHOD_NAMES[method])
    start = "".join(f"{value:>{width}}" for value, (_, width) in zip(values, COLUMNS))
    print(start, end="", flush=True)


def print_row_end(result: RunResult) -> None:
    values = (
        thousands(result.steps),
        thousands(result.images_seen),
        percent(result.best_val_acc, 2),
        percent(result.test_acc, 2),
    )
    print("".join(f"{value:>{width}}" for value, (_, width) in zip(values, COLUMNS[3:])))


def print_verdict(results: list[RunResult], cfg: Config) -> None:
    """Por tamaño: los errores en el examen de cada forma de aprender y cuántas veces más."""
    print("\nErrores en el examen (10.000 dibujos que ninguna vio), por tamaño de red:")
    for size in cfg.race_hidden_sizes():
        runs = {r.method: r for r in results if r.hidden_size == size}
        backprop, evolution = runs["backprop"], runs["evolution"]
        print(
            f"  {size:>4} neuronas: corregir errores {percent(1 - backprop.test_acc)}, "
            f"evolución {percent(1 - evolution.test_acc)} "
            f"(la evolución: {more_errors(backprop.test_acc, evolution.test_acc)})"
        )


def save_points(results: list[RunResult], path: Path) -> None:
    """Todos los simulacros en una planilla: una fila por simulacro."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["method", "hidden_size", "n_weights", "seconds", "val_acc"])
        for r in results:
            for p in r.points:
                writer.writerow([r.method, r.hidden_size, r.n_weights, p.seconds, p.val_acc])


def save_summary(results: list[RunResult], path: Path) -> None:
    """Una fila por corrida (método y tamaño)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=SUMMARY_FIELDS)
        writer.writeheader()
        for r in results:
            row = asdict(r)
            del row["points"]
            writer.writerow(row)


def load_results(folder: Path) -> list[RunResult]:
    """Una carrera guardada (resumen.csv y carrera.csv) → las corridas, como las dejó `main`."""
    points: dict[tuple[str, int], list[RacePoint]] = {}
    with (folder / "carrera.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            key = (row["method"], int(row["hidden_size"]))
            points.setdefault(key, []).append(
                RacePoint(seconds=float(row["seconds"]), val_acc=float(row["val_acc"]))
            )
    results = []
    with (folder / "resumen.csv").open(newline="", encoding="utf-8") as file:
        for row in csv.DictReader(file):
            results.append(
                RunResult(
                    method=row["method"],
                    hidden_size=int(row["hidden_size"]),
                    n_weights=int(row["n_weights"]),
                    points=points[(row["method"], int(row["hidden_size"]))],
                    steps=int(row["steps"]),
                    images_seen=int(row["images_seen"]),
                    seconds=float(row["seconds"]),
                    best_val_acc=float(row["best_val_acc"]),
                    test_acc=float(row["test_acc"]),
                )
            )
    return results


def chart_name(lang: str) -> str:
    """carrera.png en castellano, carrera-en.png en inglés."""
    return "carrera.png" if lang == "es" else f"carrera-{lang}.png"


def redraw(folder: Path, lang: str) -> Path:
    """Vuelve a dibujar el gráfico de una carrera guardada, sin entrenar."""
    try:
        results = load_results(folder)
    except (OSError, KeyError, ValueError) as error:
        raise SystemExit(
            f"\nNo pude leer la carrera de {folder.as_posix()}: {error}. Tiene que tener el "
            "resumen.csv y el carrera.csv que deja evolve.py"
        ) from None
    if not results:
        raise SystemExit(f"\nLa carrera de {folder.as_posix()} está vacía")
    # El reloj de la carrera: la corrida más larga, sin lo que se pasó del último paso (cada corrida
    # termina un poquito después del límite: 20,0028 s → 20,0).
    seconds = math.floor(max(r.seconds for r in results) * 10) / 10
    path = folder / chart_name(lang)
    save_evolution_chart(results, path, seconds, lang)
    print(f"Gráfico de {len(results)} corridas en {path.as_posix()}")
    return path


def main(argv: list[str] | None = None, data=None) -> list[RunResult]:
    parser = argparse.ArgumentParser(description="Evolución contra corregir errores (etapa 3).")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="perilla=valor",
        help="cambiar una perilla de Config, por ejemplo --set race_seconds=10",
    )
    parser.add_argument(
        "--lang", choices=("es", "en"), default="es", help="idioma del gráfico (es)"
    )
    parser.add_argument(
        "--redraw",
        type=Path,
        metavar="CARPETA",
        help="solo volver a dibujar el gráfico de una carrera guardada (no entrena)",
    )
    args = parser.parse_args(argv)
    if args.redraw is not None:
        redraw(args.redraw, args.lang)
        return load_results(args.redraw)
    try:
        cfg = Config.with_overrides(args.set)
        device = pick_device(cfg.device)  # si pediste la GPU y no hay, frena acá con el porqué
        if data is None:
            if not DATA_DIR.exists():
                print("Bajando MNIST (unos 11 MB, solo la primera vez)...")
            data = load_mnist(cfg)
    except (ValueError, RuntimeError) as error:
        raise SystemExit(f"\nNo pude largar la carrera: {error}") from None

    use_amp = cfg.use_amp and device.type == "cuda"
    train, val, test = (split.to(device) for split in (data.train, data.val, data.test))
    print_header(cfg, device, use_amp)

    results: list[RunResult] = []
    try:
        for size in cfg.race_hidden_sizes():
            # Sin reloj: que prender la GPU para este tamaño no le cuente a nadie.
            warm_up(cfg, size, train, device, use_amp)
            for runner_class in RUNNERS:
                runner = runner_class(cfg, size, train, device, use_amp)
                print_row_start(size, runner.n_weights, runner_class.method)
                results.append(run_race(runner, cfg, val, test, device, use_amp))
                print_row_end(results[-1])
                del runner
                save_points(results, RUNS / "carrera.csv")
                save_evolution_chart(
                    results, RUNS / chart_name(args.lang), cfg.race_seconds, args.lang
                )
            if device.type == "cuda":
                # 200 redes de 512 neuronas ocupan 2 GB: se devuelven antes del tamaño que sigue
                # (después del calentamiento de ese tamaño, nunca con el reloj corriendo).
                torch.cuda.empty_cache()
    except torch.cuda.OutOfMemoryError:
        raise SystemExit(
            '\nNo entró en la memoria de la GPU. Achicá "race_sizes", "population" o '
            '"fitness_size" (cada red mira esos dibujos a la vez).'
        ) from None

    save_summary(results, RUNS / "resumen.csv")
    print_verdict(results, cfg)
    print(
        f"\nGuardado en {RUNS.as_posix()}/ (carrera.csv con los simulacros, resumen.csv y el "
        f"gráfico {chart_name(args.lang)})"
    )
    return results


if __name__ == "__main__":
    main()
