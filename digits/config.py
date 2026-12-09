"""Todas las perillas del Proyecto 2 en un solo lugar.

Cada programa arranca de una `Config` y se le pueden tocar perillas desde la línea de comandos,
como en el Proyecto 1:

    python proyectos/p02_numeros/gpu_check.py --set bench_size=8192 --set device=cpu
"""

from dataclasses import dataclass, fields, replace

DEVICES = ("auto", "cuda", "cpu")
MAX_BENCH_SIZE = 16384  # 3 planillas de 16384² números = 3,2 GB; la CPU ya tarda ~30 s por cuenta


@dataclass(frozen=True)
class Config:
    # --- General ---
    seed: int = 0  # semilla: misma semilla, mismos números al azar
    device: str = "auto"  # dónde se hacen las cuentas: "auto" (la GPU si hay), "cuda" o "cpu"

    # --- Etapa 1: la carrera CPU contra GPU ---
    bench_size: int = 4096  # lado de las planillas que se multiplican (4096 x 4096 números)
    bench_repeats: int = 10  # cuántas multiplicaciones se cronometran (se toma la del medio)
    bench_warmup: int = 3  # vueltas de calentamiento que no se cuentan

    def __post_init__(self) -> None:
        if self.device not in DEVICES:
            raise ValueError(
                f'"device" tiene que ser {", ".join(DEVICES)}, y llegó "{self.device}"'
            )
        for name in ("bench_size", "bench_repeats"):
            if getattr(self, name) < 1:
                raise ValueError(f'"{name}" tiene que ser 1 o más, y llegó {getattr(self, name)}')
        if self.bench_size > MAX_BENCH_SIZE:
            raise ValueError(
                f'"bench_size" puede ser como mucho {MAX_BENCH_SIZE}: más grande, la CPU tarda '
                f"minutos por cuenta y las planillas no entran en memoria (llegó {self.bench_size})"
            )
        if self.bench_warmup < 0:
            raise ValueError(f'"bench_warmup" no puede ser negativo, y llegó {self.bench_warmup}')

    @classmethod
    def with_overrides(cls, pairs: list[str], base: "Config | None" = None) -> "Config":
        """Devuelve una Config con algunas perillas cambiadas, a partir de textos "campo=valor".

        Convierte cada valor al tipo del valor de fábrica (int, float o str): así
        "bench_size=512" queda como el entero 512. Las perillas que no se nombran quedan como en
        `base` (de fábrica, si no llega ninguna).
        """
        defaults = cls()
        types = {f.name: type(getattr(defaults, f.name)) for f in fields(cls)}
        changes = {}
        for pair in pairs:
            if "=" not in pair:
                raise ValueError(
                    f'"{pair}": escribilo como campo=valor, por ejemplo bench_size=512'
                )
            name, raw = (part.strip() for part in pair.split("=", 1))
            if name not in types:
                raise ValueError(f'la perilla "{name}" no existe. Las que hay: {", ".join(types)}')
            try:
                changes[name] = types[name](raw)
            except ValueError:
                kind = {int: "un número entero", float: "un número"}.get(types[name], "un texto")
                raise ValueError(f'"{name}" tiene que ser {kind}, y llegó "{raw}"') from None
        return replace(base if base is not None else defaults, **changes)
