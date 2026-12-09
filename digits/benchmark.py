"""La carrera: la misma cuenta grande hecha por la CPU y por la GPU (en fp32 y en fp16).

La cuenta es multiplicar dos planillas de números (matrices) de `bench_size` x `bench_size`. Es
exactamente lo que hace una red neuronal por dentro: cada capa multiplica la planilla de lo que
entra por la planilla de sus pesos. Por eso, lo rápido que sale esta cuenta es lo rápido que va
a entrenar la red.

fp32 y fp16 son dos tamaños de número: fp32 guarda unos 7 dígitos, fp16 unos 3. Es como medir
con regla de milímetros o de centímetros: con centímetros se pierde un poco de precisión, pero la
GPU hace el doble de cuentas en el mismo tiempo (y la RTX 2060 tiene circuitos especiales para
fp16, los "tensor cores").
"""

import math
import statistics
import time
from dataclasses import dataclass

import torch

from digits.config import Config
from digits.device import GB, pick_device

FP32_BYTES = 4
VRAM_MARGIN = 0.9  # no usar toda la memoria libre: PyTorch y Windows necesitan un poco


@dataclass(frozen=True)
class RaceResult:
    """Un corredor de la carrera y cómo le fue."""

    label: str  # "CPU, fp32", "GPU, fp32" o "GPU, fp16"
    seconds: float  # lo que tarda una multiplicación
    tflops: float  # billones de cuentas por segundo (una "cuenta" = multiplicar o sumar)
    speedup: float  # cuántas veces más rápido que la CPU (la CPU da 1.0)


def _random_matrices(
    size: int, device: torch.device, dtype: torch.dtype, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Dos planillas de números al azar, creadas directamente en el dispositivo."""
    generator = torch.Generator(device=device).manual_seed(seed)
    a = torch.randn(size, size, generator=generator, device=device)
    b = torch.randn(size, size, generator=generator, device=device)
    return a.to(dtype), b.to(dtype)


def _wait_for(device: torch.device) -> None:
    """Espera a que la GPU termine lo que tiene encargado.

    La GPU trabaja "en segundo plano": PyTorch le encarga la cuenta y sigue de largo sin
    esperarla. Si no la esperamos antes de parar el reloj, medimos lo que cuesta encargar la
    cuenta, no lo que cuesta hacerla (y la GPU parecería infinitamente rápida).
    """
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def time_matmul(
    size: int, device: torch.device, dtype: torch.dtype, repeats: int, warmup: int, seed: int
) -> float:
    """Segundos que tarda una multiplicación de dos planillas de `size` x `size`.

    Primero hace `warmup` vueltas sin cronometrar (la primera vez la GPU se "despierta" y
    PyTorch elige cómo hacer la cuenta), después cronometra `repeats` y devuelve la del medio
    (la mediana), que no se deja engañar por una vuelta rara.
    """
    a, b = _random_matrices(size, device, dtype, seed)
    for _ in range(warmup):
        a @ b
    times = []
    for _ in range(repeats):
        _wait_for(device)
        start = time.perf_counter()
        a @ b
        _wait_for(device)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def check_fits(size: int, device: torch.device) -> None:
    """En la GPU, avisa antes de empezar si las tres planillas (a, b y el resultado) no entran."""
    if device.type != "cuda":
        return
    free, _ = torch.cuda.mem_get_info(device)
    usable = free * VRAM_MARGIN
    need = 3 * size**2 * FP32_BYTES
    if need <= usable:
        return
    fits = max(256, math.isqrt(int(usable // (3 * FP32_BYTES))) // 256 * 256)
    raise ValueError(
        f"Con planillas de {size} x {size}, las tres ocupan {need / GB:.1f} GB y la GPU tiene "
        f"{free / GB:.1f} GB libres. Probá con --set bench_size={fits}"
    )


def race(cfg: Config) -> list[RaceResult]:
    """Corre la carrera: la CPU siempre (es la referencia) y la GPU en fp32 y fp16 si hay."""
    device = pick_device(cfg.device)
    check_fits(cfg.bench_size, device)
    runners = [("CPU, fp32", torch.device("cpu"), torch.float32)]
    if device.type == "cuda":
        runners += [("GPU, fp32", device, torch.float32), ("GPU, fp16", device, torch.float16)]

    work = 2 * cfg.bench_size**3  # una multiplicación y una suma por cada par que se cruza
    results: list[RaceResult] = []
    for label, runner_device, dtype in runners:
        seconds = time_matmul(
            cfg.bench_size, runner_device, dtype, cfg.bench_repeats, cfg.bench_warmup, cfg.seed
        )
        cpu_seconds = results[0].seconds if results else seconds
        results.append(RaceResult(label, seconds, work / seconds / 1e12, cpu_seconds / seconds))
    return results


def half_precision_error(size: int, device: torch.device, seed: int) -> float:
    """Cuánto se equivoca la cuenta en fp16 respecto de fp32 (0.001 = un 0,1%).

    Es el precio de medir con regla de centímetros: para entrenar una red alcanza y sobra.
    """
    a, b = _random_matrices(size, device, torch.float32, seed)
    exact = a @ b
    short = (a.half() @ b.half()).float()
    return ((short - exact).norm() / exact.norm()).item()
