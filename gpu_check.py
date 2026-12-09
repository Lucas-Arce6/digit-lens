"""Etapa 1: ¿PyTorch ve la GPU? Y la carrera: la misma cuenta en la CPU y en la GPU.

Imprime la ficha de la GPU y una tabla con cuánto tarda cada corredor, y guarda el gráfico en
`runs/p02/carrera.png`. Correr desde la carpeta neural_networks, con el .venv activado:

    python proyectos/p02_numeros/gpu_check.py
    python proyectos/p02_numeros/gpu_check.py --set bench_size=256     # planillas chicas
    python proyectos/p02_numeros/gpu_check.py --set device=cpu         # solo la CPU
"""

import argparse
from pathlib import Path

import torch

from digits.benchmark import RaceResult, half_precision_error, race
from digits.config import Config
from digits.device import GpuReport, gpu_report, pick_device
from digits.report import format_times, save_race_chart

CHART = Path("runs/p02/carrera.png")
ERROR_SIZE = 1024  # tamaño de las planillas para medir el error de fp16 (alcanza y es rápido)


def _num(value: float, decimals: int = 1) -> str:
    """Número con coma decimal, como se escribe acá: 5,9."""
    return f"{value:.{decimals}f}".replace(".", ",")


def format_duration(seconds: float) -> str:
    """'343,2 ms', '1,50 s', o en microsegundos (µs, millonésimas) si es menos de 1 ms.

    Con planillas chicas la GPU tarda microsegundos: en milisegundos se leería "0,0 ms", como
    si no hubiera tardado nada.
    """
    if seconds < 1e-3:
        return f"{seconds * 1e6:.0f} µs"
    return f"{_num(seconds * 1000)} ms" if seconds < 1 else f"{_num(seconds, 2)} s"


def format_count(count: int) -> str:
    """Una cantidad grande en palabras: '137 mil millones', '34 millones', '524 mil'."""
    for size, word in ((1e9, "mil millones"), (1e6, "millones"), (1e3, "mil")):
        if count >= size:
            return f"{count / size:.0f} {word}"
    return str(count)


def print_report(report: GpuReport, device: torch.device, asked: str) -> None:
    """La ficha: versión de PyTorch, qué placa ve y dónde va a correr la carrera."""
    print(f"\nPyTorch {report.torch_version}")
    if report.cuda_available:
        major, minor = report.capability
        print(
            f"GPU: {report.gpu_name} (generación {major}.{minor}), con CUDA {report.cuda_version}"
        )
        print(
            f"Memoria de la GPU: {_num(report.vram_total_gb)} GB, "
            f"libres {_num(report.vram_free_gb)} GB (el resto lo usan Windows y otros programas)"
        )
        bf16 = "sí" if report.bf16_native else "no (recién desde la generación 8.0)"
        print(f"fp16: sí · bf16: {bf16}")
    if device.type == "cpu":
        why = "pediste device=cpu" if asked == "cpu" else "no hay GPU con CUDA"
        print(f"La carrera corre solo en la CPU: {why}.")


def print_race(results: list[RaceResult], size: int) -> None:
    """La tabla de la carrera."""
    print(
        f"\nLa carrera: multiplicar dos planillas de {size} x {size} números "
        f"({format_count(2 * size**3)} de cuentas)\n"
    )
    print(f"{'corredor':<11}{'una cuenta':>12}{'billones/s':>12}{'más rápido':>12}")
    for r in results:
        print(
            f"{r.label:<11}{format_duration(r.seconds):>12}{_num(r.tflops, 2):>12}"
            f"{format_times(r.speedup):>12}"
        )


def main(argv: list[str] | None = None) -> list[RaceResult]:
    parser = argparse.ArgumentParser(description="¿PyTorch ve la GPU? Y la carrera CPU contra GPU.")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="perilla=valor",
        help="cambiar una perilla de Config, por ejemplo --set bench_size=8192",
    )
    args = parser.parse_args(argv)
    try:
        cfg = Config.with_overrides(args.set)
        device = pick_device(cfg.device)  # si pediste la GPU y no hay, frena acá con el porqué
        report = gpu_report()
        print_report(report, device, cfg.device)
        results = race(cfg)
    except (ValueError, RuntimeError) as error:
        raise SystemExit(f"\nNo pude correr la carrera: {error}") from None

    print_race(results, cfg.bench_size)
    if device.type == "cuda":  # corrió la GPU: cuánto se pierde con fp16
        error = half_precision_error(ERROR_SIZE, device, cfg.seed)
        print(f"\nError de fp16 contra fp32: {_num(error * 100, 3)}% (regla de cm contra mm)")

    subtitle = f"La misma cuenta: multiplicar dos planillas de {cfg.bench_size} x {cfg.bench_size}"
    subtitle += " números" + (f" · {report.gpu_name}" if device.type == "cuda" else "")
    save_race_chart(results, CHART, subtitle)
    print(f"\nGráfico: {CHART}")
    return results


if __name__ == "__main__":
    main()
