"""La base de datos: tus dibujos guardados con la respuesta correcta (SQLite, SQL a mano).

Una base de datos es un cuaderno de planillas que se consulta con preguntas escritas en SQL:
"de los dibujos del examen, ¿cuántos acertó la red, número por número?". SQLite guarda todo en
un solo archivo (`data/p02/drawings.db`) y viene con Python (`sqlite3`): no hay que instalar
nada ni levantar un servidor aparte.

Las tablas están en `schema.sql`. Las preguntas del boletín están acá abajo, escritas a mano y
con nombre (`SQL_OVERALL`, `SQL_BY_DIGIT`...): la página las muestra tal cual.

Regla de oro: los valores viajan **aparte** de la consulta, como parámetros (`?` o `:nombre`), y
nunca pegados al texto. Si se pegaran, un texto como `'); DROP TABLE drawings; --` se volvería
parte de la orden y borraría la tabla (inyección de SQL). Como parámetro, es solo un texto más.
"""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np

SCHEMA = Path(__file__).with_name("schema.sql")
DEFAULT_DB = Path("data/p02/drawings.db")  # fuera de git, como MNIST
SIDE = 28  # la grilla que se guarda: 28×28 bytes
CONFUSIONS_SHOWN = 5  # las confusiones más comunes que muestra el boletín
MISTAKES_SHOWN = 40  # los dibujos errados que muestra el boletín, como mucho


@dataclass(frozen=True)
class Setup:
    """La red y las perillas con que se corrigió un dibujo.

    El boletín compara solo dibujos con el mismo `Setup`: si mezclara los corregidos por otra
    red, o sin preparar el dibujo, el número no diría nada de tu letra.
    """

    model: str  # la versión de la red (la huella de su archivo, `Lens.version`)
    center_drawing: bool
    pen_ratio: float

    def params(self) -> dict:
        """Los valores para las consultas que filtran por red y perillas."""
        return {
            "model": self.model,
            "center_drawing": int(self.center_drawing),
            "pen_ratio": self.pen_ratio,
        }


@dataclass(frozen=True)
class Exam:
    """Un examen: el orden de los números pedidos y cuántos turnos ya tienen dibujo."""

    id: int
    plan: tuple[int, ...]  # el número que se pide en cada turno
    answered: int  # turnos ya dibujados; el próximo es plan[answered]

    @property
    def done(self) -> bool:
        return self.answered >= len(self.plan)

    @property
    def asked(self) -> int | None:
        """El número que toca dibujar ahora (None si el examen terminó)."""
        return None if self.done else self.plan[self.answered]


class ExamConflict(Exception):
    """Un turno que no toca: ya dibujado (doble clic, otra pestaña) o el examen ya terminó."""


class UnknownExam(LookupError):
    """No hay un examen con ese número."""


@dataclass(frozen=True)
class DigitScore:
    digit: int
    total: int  # dibujos de este número
    correct: int  # cuántos leyó bien la red


@dataclass(frozen=True)
class Confusion:
    truth: int  # lo que era
    predicted: int  # lo que leyó la red
    times: int


@dataclass(frozen=True)
class Mistake:
    id: int
    truth: int
    predicted: int
    confidence: float
    image: bytes  # la grilla de 28×28 que vio la red


@dataclass(frozen=True)
class ExamScore:
    id: int
    started_at: str
    total: int  # dibujos hechos
    correct: int
    planned: int  # dibujos que tenía el examen


@dataclass(frozen=True)
class Report:
    """El boletín "tu letra contra MNIST": solo dibujos del examen con una misma red y perillas."""

    total: int
    correct: int
    by_digit: list[DigitScore]  # los 10 números, aunque alguno no tenga dibujos
    confusions: list[Confusion]  # las más comunes primero
    mistakes: list[Mistake]
    exams: list[ExamScore]
    free_total: int  # el modo libre, aparte: no cuenta para tu letra
    free_correct: int


# --- Las preguntas del boletín ----------------------------------------------------------------
# `predicted = truth` vale 1 si la red acertó y 0 si no: sumarlo cuenta los aciertos.
# COALESCE(x, 0) da 0 cuando no hay ninguna fila (si no, SUM daría "vacío").
# Las cinco líneas del WHERE dejan solo los dibujos de exámenes terminados (la vista
# `finished_exams` de schema.sql), corregidos con esta red y estas perillas.

SQL_OVERALL = """\
SELECT COUNT(*)                            AS total,
       COALESCE(SUM(predicted = truth), 0) AS correct
FROM drawings
WHERE mode = 'exam'
  AND exam_id IN (SELECT id FROM finished_exams)
  AND model = :model
  AND center_drawing = :center_drawing
  AND pen_ratio = :pen_ratio"""

# GROUP BY arma un montoncito por número y cuenta cada montoncito por separado.
SQL_BY_DIGIT = """\
SELECT truth                  AS digit,
       COUNT(*)               AS total,
       SUM(predicted = truth) AS correct
FROM drawings
WHERE mode = 'exam'
  AND exam_id IN (SELECT id FROM finished_exams)
  AND model = :model
  AND center_drawing = :center_drawing
  AND pen_ratio = :pen_ratio
GROUP BY truth
ORDER BY truth"""

# Solo los errores, agrupados por "era tal, leyó tal": las confusiones más repetidas primero.
SQL_CONFUSIONS = """\
SELECT truth, predicted, COUNT(*) AS times
FROM drawings
WHERE mode = 'exam'
  AND exam_id IN (SELECT id FROM finished_exams)
  AND model = :model
  AND center_drawing = :center_drawing
  AND pen_ratio = :pen_ratio
  AND predicted != truth
GROUP BY truth, predicted
ORDER BY times DESC, truth, predicted
LIMIT :limit"""

# Los dibujos errados, con su grilla, para verlos: de cada número, los que erró más segura primero.
SQL_MISTAKES = """\
SELECT id, truth, predicted, confidence, image
FROM drawings
WHERE mode = 'exam'
  AND exam_id IN (SELECT id FROM finished_exams)
  AND model = :model
  AND center_drawing = :center_drawing
  AND pen_ratio = :pen_ratio
  AND predicted != truth
ORDER BY truth, confidence DESC
LIMIT :limit"""

# JOIN junta las dos planillas: a cada dibujo le pega la fila de su examen (por exam_id).
SQL_EXAMS = """\
SELECT exams.id,
       exams.started_at,
       COUNT(*)                                 AS total,
       SUM(drawings.predicted = drawings.truth) AS correct,
       length(exams.plan)                       AS planned
FROM exams
JOIN drawings ON drawings.exam_id = exams.id
WHERE exams.id IN (SELECT id FROM finished_exams)
  AND drawings.model = :model
  AND drawings.center_drawing = :center_drawing
  AND drawings.pen_ratio = :pen_ratio
GROUP BY exams.id
ORDER BY exams.id"""

# El modo libre, aparte: con las barras a la vista, uno corrige el trazo hasta que acierta.
SQL_FREE = """\
SELECT COUNT(*)                            AS total,
       COALESCE(SUM(predicted = truth), 0) AS correct
FROM drawings
WHERE mode = 'free'
  AND model = :model
  AND center_drawing = :center_drawing
  AND pen_ratio = :pen_ratio"""

REPORT_SQL = {
    "overall": SQL_OVERALL,
    "by_digit": SQL_BY_DIGIT,
    "confusions": SQL_CONFUSIONS,
    "mistakes": SQL_MISTAKES,
    "exams": SQL_EXAMS,
    "free": SQL_FREE,
}

SQL_INSERT_DRAWING = """\
INSERT INTO drawings (mode, exam_id, position, truth, predicted, confidence,
                      model, center_drawing, pen_ratio, image, strokes)
VALUES (:mode, :exam_id, :position, :truth, :predicted, :confidence,
        :model, :center_drawing, :pen_ratio, :image, :strokes)"""

# --- Volver a corregir (rescore.py) -----------------------------------------------------------
# Los trazos de cada dibujo de los exámenes terminados: con ellos se los puede preparar y
# corregir otra vez.
SQL_EXAM_STROKES = """\
SELECT id, strokes
FROM drawings
WHERE mode = 'exam'
  AND exam_id IN (SELECT id FROM finished_exams)
ORDER BY id"""

# La nota nueva de un dibujo, y quién lo corrigió (la red y las perillas): así el boletín de
# siempre (`report`) lo encuentra con el Setup nuevo.
SQL_REGRADE = """\
UPDATE drawings
SET predicted      = :predicted,
    confidence     = :confidence,
    image          = :image,
    model          = :model,
    center_drawing = :center_drawing,
    pen_ratio      = :pen_ratio
WHERE id = :id"""


@dataclass(frozen=True)
class Grade:
    """La corrección nueva de un dibujo guardado: lo que leyó la red y la grilla que vio."""

    id: int
    predicted: int
    confidence: float
    image: np.ndarray


def exam_plan(per_digit: int, rng: np.random.Generator) -> str:
    """El orden de un examen: cada número `per_digit` veces, mezclados. "7302918..."

    Mezclados para no dibujar diez 0 seguidos: al quinto ya sale de memoria y no mide tu letra.
    """
    digits = np.repeat(np.arange(10), per_digit)
    return "".join(str(digit) for digit in rng.permutation(digits))


def report(conn: sqlite3.Connection, setup: Setup) -> Report:
    """El boletín: corre las preguntas de arriba con los dibujos de esta red y estas perillas.

    Recibe una conexión (no la ruta) para poder correrlo también sobre una copia en memoria
    (`rescore.py`).
    """
    conn.row_factory = sqlite3.Row
    where = setup.params()
    overall = conn.execute(SQL_OVERALL, where).fetchone()
    found = {row["digit"]: row for row in conn.execute(SQL_BY_DIGIT, where)}
    # GROUP BY solo devuelve los números que tienen dibujos: los que faltan van en 0 de 0.
    by_digit = [
        DigitScore(d, found[d]["total"], found[d]["correct"]) if d in found else DigitScore(d, 0, 0)
        for d in range(10)
    ]
    confusions = [
        Confusion(row["truth"], row["predicted"], row["times"])
        for row in conn.execute(SQL_CONFUSIONS, {**where, "limit": CONFUSIONS_SHOWN})
    ]
    mistakes = [
        Mistake(row["id"], row["truth"], row["predicted"], row["confidence"], row["image"])
        for row in conn.execute(SQL_MISTAKES, {**where, "limit": MISTAKES_SHOWN})
    ]
    exams = [
        ExamScore(row["id"], row["started_at"], row["total"], row["correct"], row["planned"])
        for row in conn.execute(SQL_EXAMS, where)
    ]
    free = conn.execute(SQL_FREE, where).fetchone()
    return Report(
        total=overall["total"],
        correct=overall["correct"],
        by_digit=by_digit,
        confusions=confusions,
        mistakes=mistakes,
        exams=exams,
        free_total=free["total"],
        free_correct=free["correct"],
    )


class Store:
    """El archivo de la base, con las operaciones que usa la app."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as conn:
            conn.executescript(SCHEMA.read_text(encoding="utf-8"))  # arma las tablas si faltan

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        """Abre la base, y al salir guarda los cambios (o los deshace si hubo un error) y cierra.

        Una conexión por pedido: la API atiende cada pedido en su propio hilo, y una conexión de
        sqlite3 no se comparte entre hilos.
        """
        conn = sqlite3.connect(self.path, timeout=10)
        conn.row_factory = sqlite3.Row  # filas con nombre: row["truth"] en vez de row[5]
        conn.execute("PRAGMA foreign_keys = ON")  # que REFERENCES exams (id) se cumpla de verdad
        try:
            with conn:  # todo o nada: commit si salió bien, rollback si hubo un error
                yield conn
        finally:
            conn.close()

    def count(self) -> int:
        """Cuántos dibujos hay guardados, de todos los modos."""
        with self.connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM drawings").fetchone()[0]

    def save_drawing(
        self,
        *,
        truth: int,
        predicted: int,
        confidence: float,
        image: np.ndarray,
        strokes: str,
        setup: Setup,
    ) -> int:
        """Guarda un dibujo del modo libre (lo confirmaste o lo corregiste) y devuelve su número."""
        with self.connect() as conn:
            return _insert(
                conn, "free", None, None, truth, predicted, confidence, image, strokes, setup
            )

    def exams_started(self) -> int:
        """Cuántos exámenes se empezaron (terminados o no)."""
        with self.connect() as conn:
            return conn.execute("SELECT COUNT(*) FROM exams").fetchone()[0]

    def start_exam(self, plan: str) -> Exam:
        """Empieza un examen con ese orden de números (ver `exam_plan`)."""
        with self.connect() as conn:
            exam_id = conn.execute("INSERT INTO exams (plan) VALUES (?)", (plan,)).lastrowid
        return Exam(exam_id, tuple(int(digit) for digit in plan), 0)

    def exam(self, exam_id: int) -> Exam:
        """Un examen leído de la base: su orden y por qué turno va."""
        with self.connect() as conn:
            return _read_exam(conn, exam_id)

    def answer_exam(
        self,
        exam_id: int,
        position: int,
        *,
        predicted: int,
        confidence: float,
        image: np.ndarray,
        strokes: str,
        setup: Setup,
    ) -> Exam:
        """Guarda el dibujo de un turno del examen. Lo que era (`truth`) es lo que se pidió.

        `position` es el turno que estaba mirando la página: si no es el que toca, `ExamConflict`.
        """
        with self.connect() as conn:
            exam = _read_exam(conn, exam_id)
            if exam.done:
                raise ExamConflict(f"el examen {exam_id} ya terminó")
            if position != exam.answered:
                raise ExamConflict(
                    f"el turno {position} no toca: el examen {exam_id} va por el {exam.answered}"
                )
            truth = exam.plan[position]
            try:
                _insert(
                    conn,
                    "exam",
                    exam_id,
                    position,
                    truth,
                    predicted,
                    confidence,
                    image,
                    strokes,
                    setup,
                )
            except sqlite3.IntegrityError as error:
                if "UNIQUE" not in str(error):
                    raise  # otra regla rota (un CHECK): un error de verdad, no un turno repetido
                # Otra pestaña guardó este turno justo antes (UNIQUE (exam_id, position)).
                raise ExamConflict(f"el turno {position} ya está dibujado") from None
        return Exam(exam.id, exam.plan, exam.answered + 1)

    def exam_results(self, exam_id: int) -> list[tuple[int, int]]:
        """La corrección de un examen, turno por turno: (lo que se pidió, lo que leyó la red)."""
        with self.connect() as conn:
            _read_exam(conn, exam_id)
            rows = conn.execute(
                "SELECT truth, predicted FROM drawings WHERE exam_id = ? ORDER BY position",
                (exam_id,),
            )
            return [(row["truth"], row["predicted"]) for row in rows]

    def report(self, setup: Setup) -> Report:
        with self.connect() as conn:
            return report(conn, setup)


def _read_exam(conn: sqlite3.Connection, exam_id: int) -> Exam:
    row = conn.execute("SELECT plan FROM exams WHERE id = ?", (exam_id,)).fetchone()
    if row is None:
        raise UnknownExam(f"no hay un examen {exam_id}")
    answered = conn.execute(
        "SELECT COUNT(*) FROM drawings WHERE exam_id = ?", (exam_id,)
    ).fetchone()[0]
    return Exam(exam_id, tuple(int(digit) for digit in row["plan"]), answered)


def _insert(
    conn: sqlite3.Connection,
    mode: str,
    exam_id: int | None,
    position: int | None,
    truth: int,
    predicted: int,
    confidence: float,
    image: np.ndarray,
    strokes: str,
    setup: Setup,
) -> int:
    values = {
        "mode": mode,
        "exam_id": exam_id,
        "position": position,
        "truth": int(truth),
        "predicted": int(predicted),
        "confidence": float(confidence),
        **setup.params(),
        "image": _image_bytes(image),
        "strokes": strokes,
    }
    return conn.execute(SQL_INSERT_DRAWING, values).lastrowid


def _image_bytes(image: np.ndarray) -> bytes:
    """La grilla como 784 bytes seguidos, fila por fila (BLOB)."""
    return np.ascontiguousarray(image, dtype=np.uint8).tobytes()


# --- Abrir la base sin poder cambiarla (rescore.py y query.py) ---------------------------------


def open_read_only(path: Path) -> sqlite3.Connection:
    """Abre la base de solo lectura: un DELETE o un DROP TABLE dan error y no tocan nada.

    El "solo lectura" va en la dirección del archivo: `file:///C:/.../drawings.db?mode=ro`.
    Además se prohíbe sumar otra base (ATTACH, y VACUUM INTO, que lo usa por dentro): esa otra
    sí se abriría para escribir.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"no hay una base de dibujos en {path.as_posix()}")
    conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
    conn.setlimit(sqlite3.SQLITE_LIMIT_ATTACHED, 0)
    conn.row_factory = sqlite3.Row
    return conn


def memory_copy(path: Path) -> sqlite3.Connection:
    """Una copia de la base en la memoria: se la puede cambiar entera sin tocar el archivo.

    Como fotocopiar el examen antes de corregirlo con otra birome: el original queda limpio.
    """
    source = open_read_only(path)
    copy = sqlite3.connect(":memory:")
    try:
        source.backup(copy)
    finally:
        source.close()
    # Si la base es de antes de una regla nueva (como la vista `finished_exams`), la copia la suma.
    copy.executescript(SCHEMA.read_text(encoding="utf-8"))
    copy.row_factory = sqlite3.Row
    return copy


def exam_strokes(conn: sqlite3.Connection) -> list[tuple[int, str]]:
    """Los dibujos del examen como (número de dibujo, trazos en JSON), para volver a corregirlos."""
    return [(row["id"], row["strokes"]) for row in conn.execute(SQL_EXAM_STROKES)]


def save_grades(conn: sqlite3.Connection, grades: list[Grade], setup: Setup) -> None:
    """Anota las notas nuevas en `conn` (pensado para una copia: ver `memory_copy`)."""
    conn.executemany(
        SQL_REGRADE,
        [
            {
                "id": grade.id,
                "predicted": int(grade.predicted),
                "confidence": float(grade.confidence),
                "image": _image_bytes(grade.image),
                **setup.params(),
            }
            for grade in grades
        ],
    )
