"""Todas las perillas del Proyecto 2 en un solo lugar.

Cada programa arranca de una `Config` y se le pueden tocar perillas desde la línea de comandos,
como en el Proyecto 1:

    python proyectos/p02_numeros/gpu_check.py --set bench_size=8192 --set device=cpu
    python proyectos/p02_numeros/train.py --set model=cnn --set use_amp=no
    python proyectos/p02_numeros/evolve.py --set race_sizes=8,128 --set race_seconds=10
    python proyectos/p02_numeros/serve.py --set center_drawing=no
"""

from dataclasses import dataclass, fields, replace

DEVICES = ("auto", "cuda", "cpu")
MODELS = ("mlp", "cnn")  # la red simple (como la de los autos, pero grande) y la convolucional
TRUE_WORDS = ("true", "sí", "si", "yes", "1")  # "yes": para quien lee el README en inglés
FALSE_WORDS = ("false", "no", "0")
MAX_SHIFT = 6  # MNIST deja ~4 píxeles de margen: corrido más de 6, el número se sale de la imagen
MAX_ROTATION = 45.0
MAX_BENCH_SIZE = 16384  # 3 planillas de 16384² números = 3,2 GB; la CPU ya tarda ~30 s por cuenta
# Redes × neuronas que entran en la GPU durante la evolución: 200 redes de 512 neuronas usan
# ~2,2 GB en el momento de más memoria (medido) (padres, madres e hijos a la vez). El doble ya no entra
# holgado en los 6 GB de la RTX 2060.
MAX_POPULATION_NEURONS = 200 * 512
PEN_RATIO_RANGE = (0.02, 0.5)  # más fino, el trazo desaparece al achicarlo; más grueso, un borrón
MAX_EXAM_PER_DIGIT = 50  # 500 dibujos: más, y el cansancio empieza a medir más que tu letra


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

    # --- Etapa 3: evolución contra corregir errores ---
    # La evolución es la del Proyecto 1 (élite, torneo, cruce y mutación) con redes simples en
    # vez de autos. Ver evolution.py y race.py.
    population: int = 200  # cuántas redes por generación (como los 200 autos)
    elite: int = 10  # las mejores pasan intactas a la generación siguiente (0 = ninguna)
    tournament_size: int = 3  # cuántas redes se sortean en cada torneo; la de menos error es madre
    mutation_rate: float = 0.1  # qué parte de los números de cada hija muta (0.1 = 1 de cada 10)
    # Cuánto cambia cada número que muta. En los autos era 0.3; acá cada neurona escucha 784
    # píxeles (en los autos, 6 sensores), sus pesos nacen ~30 veces más chicos y 0.3 los rompe.
    mutation_strength: float = 0.01
    fitness_size: int = 1000  # con cuántos dibujos se califica a cada red en cada generación
    race_seconds: float = 20.0  # segundos de GPU para cada forma de aprender, en cada tamaño
    check_every: float = 1.0  # cada cuántos segundos de carrera se toma el simulacro
    race_sizes: str = "8,32,128,512"  # neuronas de las redes que corren, separadas por coma

    # --- Etapa 4: la app ---
    # Preparar el dibujo como los de MNIST: recortarlo, achicarlo a 20×20 y centrarlo en 28×28
    # por su centro de peso. Apagado, la red ve el lienzo entero achicado tal cual.
    center_drawing: bool = True
    # Grosor del trazo con que se redibuja el número, contra su lado más largo. En los "1" de
    # MNIST la tinta equivale a un trazo de 0,15 del alto (medido con la cantidad de tinta).
    pen_ratio: float = 0.15

    # --- Etapa 5: el examen de tu letra ---
    # Cuántas veces se pide cada número en un examen: 10 → 100 dibujos, unos 10 minutos. Con
    # tan pocos, el acierto de cada número es aproximado (un error mueve 10 puntos).
    exam_per_digit: int = 10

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
        self._check_evolution()
        low, high = PEN_RATIO_RANGE
        if not low <= self.pen_ratio <= high:
            raise ValueError(
                f'"pen_ratio" va de {low} (trazo finito) a {high} (trazo muy grueso), y llegó '
                f"{self.pen_ratio}"
            )
        if not 1 <= self.exam_per_digit <= MAX_EXAM_PER_DIGIT:
            raise ValueError(
                f'"exam_per_digit" va de 1 a {MAX_EXAM_PER_DIGIT} dibujos por número, y llegó '
                f"{self.exam_per_digit}"
            )

    def _check_evolution(self) -> None:
        """Las perillas de la etapa 3."""
        if self.population < 2:
            raise ValueError(
                f'"population" tiene que ser 2 o más (con una sola red no hay a quién cruzar), '
                f"y llegó {self.population}"
            )
        if not 0 <= self.elite < self.population:
            raise ValueError(
                f'"elite" va de 0 a menos que "population" ({self.population}): si pasan todas '
                f"intactas no nace ninguna hija y nada cambia nunca. Llegó {self.elite}"
            )
        for name in ("tournament_size", "fitness_size"):
            if getattr(self, name) < 1:
                raise ValueError(f'"{name}" tiene que ser 1 o más, y llegó {getattr(self, name)}')
        if not 0 <= self.mutation_rate <= 1:
            raise ValueError(
                f'"mutation_rate" va de 0 (nada muta) a 1 (todo muta), y llegó {self.mutation_rate}'
            )
        if self.mutation_strength < 0:
            raise ValueError(
                f'"mutation_strength" no puede ser negativo, y llegó {self.mutation_strength}'
            )
        for name in ("race_seconds", "check_every"):
            if getattr(self, name) <= 0:
                raise ValueError(
                    f'"{name}" tiene que ser mayor que 0 segundos, y llegó {getattr(self, name)}'
                )
        largest = max(self.race_hidden_sizes())
        if self.population * largest > MAX_POPULATION_NEURONS:
            raise ValueError(
                f"{self.population} redes de {largest} neuronas no entran en la memoria de la "
                f'GPU (6 GB). Achicá "race_sizes" o "population": redes × neuronas, como '
                f"mucho {MAX_POPULATION_NEURONS} (200 redes de 512)"
            )

    def race_hidden_sizes(self) -> tuple[int, ...]:
        """`race_sizes` ("8,32,128,512") como números: (8, 32, 128, 512)."""
        parts = [part.strip() for part in self.race_sizes.split(",")]
        if not all(part.isdigit() and int(part) > 0 for part in parts):
            raise ValueError(
                f'"race_sizes" son neuronas separadas por coma, por ejemplo 8,32,128, y llegó '
                f'"{self.race_sizes}"'
            )
        return tuple(int(part) for part in parts)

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
