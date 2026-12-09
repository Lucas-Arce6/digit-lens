"""Todas las perillas del Proyecto 2 en un solo lugar.

Cada programa arranca de una `Config` y se le pueden tocar perillas desde la línea de comandos,
como en el Proyecto 1:

    python proyectos/p02_numeros/gpu_check.py --set bench_size=8192 --set device=cpu
    python proyectos/p02_numeros/train.py --set model=cnn --set use_amp=no
"""

from dataclasses import dataclass, fields, replace

DEVICES = ("auto", "cuda", "cpu")
MODELS = ("mlp", "cnn")  # la red simple (como la de los autos, pero grande) y la convolucional
TRUE_WORDS = ("true", "sí", "si", "1")
FALSE_WORDS = ("false", "no", "0")
MAX_SHIFT = 6  # MNIST deja ~4 píxeles de margen: corrido más de 6, el número se sale de la imagen
MAX_ROTATION = 45.0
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

    # --- Etapa 2: entrenar con MNIST ---
    model: str = "mlp"  # qué red: "mlp" (la simple) o "cnn" (la convolucional, la de la app)
    hidden_size: int = 128  # neuronas de la capa oculta de la red simple
    conv1_channels: int = 8  # lupitas de la primera capa de la convolucional
    conv2_channels: int = 16  # lupitas de la segunda capa
    epochs: int = 10  # vueltas completas a los 55.000 dibujos de entrenamiento
    batch_size: int = 128  # dibujos por tanda: la red se corrige una vez por tanda
    lr: float = 0.001  # ritmo de aprendizaje: qué tan grande es cada corrección
    use_amp: bool = True  # fp16 (regla de cm) donde no molesta; solo con GPU
    augment: bool = False  # practicar con dibujos movidos (corridos y girados un poco al azar)
    max_shift: int = 2  # con augment: cuántos píxeles se puede correr cada dibujo, como mucho
    max_rotation: float = 10.0  # con augment: cuántos grados se puede girar, como mucho
    val_size: int = 5000  # dibujos apartados para elegir la mejor época (la "pista que no vio")
    train_limit: int = 0  # entrenar con solo estos dibujos (0 = todos): para ver el sobreajuste
    test_shift: int = 3  # el examen corrido: cada dibujo de test, corrido estos píxeles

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
        if self.model not in MODELS:
            raise ValueError(f'"model" tiene que ser {" o ".join(MODELS)}, y llegó "{self.model}"')
        for name in (
            "hidden_size",
            "conv1_channels",
            "conv2_channels",
            "epochs",
            "batch_size",
            "val_size",
        ):
            if getattr(self, name) < 1:
                raise ValueError(f'"{name}" tiene que ser 1 o más, y llegó {getattr(self, name)}')
        if self.lr <= 0:
            raise ValueError(f'"lr" tiene que ser mayor que 0, y llegó {self.lr}')
        if self.train_limit < 0:
            raise ValueError(
                f'"train_limit" no puede ser negativo (0 = todos), y llegó {self.train_limit}'
            )
        for name in ("max_shift", "test_shift"):
            if not 0 <= getattr(self, name) <= MAX_SHIFT:
                raise ValueError(
                    f'"{name}" va de 0 a {MAX_SHIFT} píxeles (más, el número se sale de la '
                    f"imagen), y llegó {getattr(self, name)}"
                )
        if not 0 <= self.max_rotation <= MAX_ROTATION:
            raise ValueError(
                f'"max_rotation" va de 0 a {MAX_ROTATION:.0f} grados, y llegó {self.max_rotation}'
            )

    @classmethod
    def with_overrides(cls, pairs: list[str], base: "Config | None" = None) -> "Config":
        """Devuelve una Config con algunas perillas cambiadas, a partir de textos "campo=valor".

        Convierte cada valor al tipo del valor de fábrica (int, float, bool o str): así
        "bench_size=512" queda como el entero 512 y "use_amp=no" como False. Las perillas que no se nombran quedan como en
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
            if types[name] is bool:
                changes[name] = _parse_bool(name, raw)
                continue
            try:
                changes[name] = types[name](raw)
            except ValueError:
                kind = {int: "un número entero", float: "un número"}.get(types[name], "un texto")
                raise ValueError(f'"{name}" tiene que ser {kind}, y llegó "{raw}"') from None
        return replace(base if base is not None else defaults, **changes)


def _parse_bool(name: str, raw: str) -> bool:
    """'sí'/'no' (o true/false, 1/0) a True/False.

    Ojo: en Python, bool("false") da True (cualquier texto no vacío es "verdadero"). Por eso no
    se puede convertir como los números.
    """
    word = raw.lower()
    if word in TRUE_WORDS:
        return True
    if word in FALSE_WORDS:
        return False
    raise ValueError(f'"{name}" tiene que ser sí o no (o true/false, 1/0), y llegó "{raw}"')
