"""Dónde se hacen las cuentas: la CPU (el procesador) o la GPU (la placa de video).

Analogía: la CPU es un equipo de 6 contadores muy rápidos y versátiles; la GPU es un estadio con
miles de ayudantes más lentos que solo saben sumar y multiplicar, pero todos a la vez. Una red
neuronal es casi todo multiplicar planillas de números, así que el estadio gana por mucho.
"""

from dataclasses import dataclass

import torch

GB = 1024**3


def pick_device(name: str) -> torch.device:
    """Convierte la perilla `device` en un dispositivo de PyTorch.

    "auto" usa la GPU si PyTorch la ve y si no la CPU; "cuda" exige la GPU (con un mensaje claro
    si no está); "cpu" siempre anda.
    """
    if name == "cpu":
        return torch.device("cpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda":
        raise RuntimeError(
            "Pediste la GPU (device=cuda), pero PyTorch no ve ninguna con CUDA. "
            "Probá con --set device=cpu, o revisá el driver de NVIDIA y que PyTorch se haya "
            "instalado con CUDA (la versión tiene que terminar en +cu132)."
        )
    return torch.device("cpu")


@dataclass(frozen=True)
class GpuReport:
    """Lo que PyTorch sabe de la placa de video (todo None si no ve ninguna)."""

    torch_version: str
    cuda_available: bool
    cuda_version: str | None
    gpu_name: str | None
    capability: tuple[int, int] | None  # la "generación" de la placa: la RTX 2060 es 7.5
    vram_total_gb: float | None  # memoria de la placa
    vram_free_gb: float | None  # la que queda libre (Windows y otros programas usan una parte)
    bf16_native: bool  # bf16 (otro formato corto de números) recién desde la generación 8.0


def gpu_report() -> GpuReport:
    """Junta en una ficha la versión de PyTorch y los datos de la GPU."""
    if not torch.cuda.is_available():
        return GpuReport(
            torch_version=torch.__version__,
            cuda_available=False,
            cuda_version=None,
            gpu_name=None,
            capability=None,
            vram_total_gb=None,
            vram_free_gb=None,
            bf16_native=False,
        )
    free, total = torch.cuda.mem_get_info()
    capability = torch.cuda.get_device_capability(0)
    return GpuReport(
        torch_version=torch.__version__,
        cuda_available=True,
        cuda_version=torch.version.cuda,
        gpu_name=torch.cuda.get_device_name(0),
        capability=capability,
        vram_total_gb=total / GB,
        vram_free_gb=free / GB,
        bf16_native=capability >= (8, 0),
    )
