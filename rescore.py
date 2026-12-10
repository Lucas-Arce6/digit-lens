"""Etapa 5: volver a corregir tu examen con otra red u otras perillas, sin volver a dibujar.

Cada dibujo del examen se guardó con sus trazos (las coordenadas que mandó la página), no solo
con la grilla de 28×28. Es como guardar las hojas del examen: se le pueden dar a otro profesor
(otra red) o leerlas con otros anteojos (otras perillas) y comparar las notas. La letra es la
misma; lo único que cambia es quién corrige.

Correr desde la carpeta neural_networks, con el .venv activado (o con el botón "Números: volver
a corregir el examen" de VS Code):

    python proyectos/p02_numeros/rescore.py --set center_drawing=no   # sin preparar el dibujo
    python proyectos/p02_numeros/rescore.py --set pen_ratio=0.05      # redibujar con trazo fino
    python proyectos/p02_numeros/rescore.py --model checkpoints/p02/cnn.pt   # otra red

Corrige todos los dibujos del examen dos veces (A: la app de fábrica; B: con tus cambios) y
muestra las dos notas lado a lado, número por número. Trabaja sobre una copia de la base en la
memoria: la base de verdad no se toca.
"""

import argparse
import json
import sqlite3
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from digits.config import Config
from digits.db import (
    DEFAULT_DB,
    DigitScore,
    Grade,
    Report,
    Setup,
    exam_strokes,
    memory_copy,
    report,
    save_grades,
)
from digits.lens import SHIPPED_MODEL, Lens, Look
from digits.preprocess import SIDE, EmptyDrawing, prepare_strokes
from digits.text import percent, thousands

COLUMN = 10  # ancho de las columnas A y B: "100 de 100"


@dataclass(frozen=True)
class Grader:
    """Quien corrige: una red y las perillas con que prepara cada dibujo antes de mirarlo."""

    lens: Lens
    cfg: Config

    @property
    def setup(self) -> Setup:
        return Setup(self.lens.version, self.cfg.center_drawing, self.cfg.pen_ratio)

    def describe(self) -> str:
        prepare = "sí" if self.cfg.center_drawing else "no"
        return f"red {self.lens.version}, preparar el dibujo: {prepare}, trazo {self.cfg.pen_ratio}"


def look_again(strokes: str, grader: Grader) -> Look:
    """Los trazos guardados (JSON) → lo que lee esta red con estas perillas.

    El mismo camino que un dibujo nuevo en la app: preparar (`prepare_strokes`) y mirar (`look`).
    """
    try:
        drawing = json.loads(strokes)
        lines, width, height = drawing["strokes"], drawing["width"], drawing["height"]
    except (ValueError, KeyError, TypeError):
        raise ValueError(f"no pude leer los trazos guardados: {strokes[:40]!r}") from None
    try:
        image = prepare_strokes(lines, width, height, grader.cfg)
    except EmptyDrawing:
        # Sin preparar el dibujo, uno hecho todo afuera del lienzo no deja tinta adentro: la red
        # ve una hoja en blanco (y erra). En la app ese dibujo ni se habría podido mandar.
        image = np.zeros((SIDE, SIDE), dtype=np.uint8)
    return grader.lens.look(image)


def regrade(conn: sqlite3.Connection, grader: Grader) -> Report:
    """Vuelve a corregir cada dibujo del examen en `conn` (una copia) y arma el mismo boletín.

    Las notas nuevas se anotan con el `Setup` de quien corrige: así `report` (la misma función
    que usa la página) las encuentra sin una consulta especial.
    """
    grades = []
    for drawing_id, strokes in exam_strokes(conn):
        look = look_again(strokes, grader)
        confidence = float(look.confidences[look.digit])
        grades.append(Grade(drawing_id, look.digit, confidence, look.image))
    save_grades(conn, grades, grader.setup)
    return report(conn, grader.setup)


def comparison(a: Grader, first: Report, b: Grader, second: Report) -> str:
    """Las dos notas lado a lado: número por número, el total y las confusiones."""
    exams = len(first.exams)
    lines = [
        (
            f"Tu examen corregido dos veces: {thousands(first.total)} dibujos de {exams} "
            f"{'examen' if exams == 1 else 'exámenes'}, la misma letra."
        ),
        f"  A, la app de fábrica: {a.describe()}",
        f"  B, con tus cambios:   {b.describe()}",
        "",
        f"{'número':>6}  {'A':>{COLUMN}}  {'B':>{COLUMN}}  {'B - A':>6}",
    ]
    for score_a, score_b in zip(first.by_digit, second.by_digit, strict=True):
        lines.append(
            f"{score_a.digit:>6}  {_count(score_a):>{COLUMN}}  {_count(score_b):>{COLUMN}}  "
            f"{_signed(score_b.correct - score_a.correct):>6}"
        )
    total_a = f"{first.correct} de {first.total}"
    total_b = f"{second.correct} de {second.total}"
    lines += [
        (
            f"{'total':>6}  {total_a:>{COLUMN}}  {total_b:>{COLUMN}}  "
            f"{_signed(second.correct - first.correct):>6}"
        ),
        f"{'':>6}  {_share(first):>{COLUMN}}  {_share(second):>{COLUMN}}",
        "",
        "Lo que más confunde:",
        f"  A: {_confusions(first)}",
        f"  B: {_confusions(second)}",
    ]
    if a.setup == b.setup:
        lines += [
            "",
            "Las dos columnas dan igual porque B no cambió nada. Probá, por ejemplo,",
            "--set center_drawing=no, --set pen_ratio=0.05 o --model otra_red.pt",
        ]
    return "\n".join(lines)


def _count(score: DigitScore) -> str:
    return f"{score.correct} de {score.total}" if score.total else "-"


def _signed(difference: int) -> str:
    """+2, -3, o nada si dio igual (así salta a la vista dónde cambió)."""
    return f"{difference:+d}" if difference else ""


def _share(result: Report) -> str:
    return f"({percent(result.correct / result.total)})"


def _confusions(result: Report) -> str:
    if not result.confusions:
        return "ninguna"
    return ", ".join(
        f"un {c.truth} leído como {c.predicted} ({c.times} {'vez' if c.times == 1 else 'veces'})"
        for c in result.confusions
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Volver a corregir los dibujos del examen con otra red u otras perillas."
    )
    parser.add_argument(
        "--db", type=Path, default=DEFAULT_DB, help="la base de dibujos (data/p02/drawings.db)"
    )
    parser.add_argument(
        "--model", type=Path, default=SHIPPED_MODEL, help="la red de la columna B (la de la app)"
    )
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="perilla=valor",
        help="cambiar una perilla en la columna B, por ejemplo --set center_drawing=no",
    )
    args = parser.parse_args(argv)
    try:
        factory = Grader(Lens.load(SHIPPED_MODEL), Config())
        variant = Grader(Lens.load(args.model), Config.with_overrides(args.set))
        # Una copia para cada corrector: las notas de A no se mezclan con las de B.
        with closing(memory_copy(args.db)) as conn:
            first = regrade(conn, factory)
        if first.total == 0:
            raise ValueError(
                f"todavía no hay dibujos del examen en {args.db.as_posix()}: hacé uno en la "
                f"pestaña Examen de la app"
            )
        with closing(memory_copy(args.db)) as conn:
            second = regrade(conn, variant)
    except (ValueError, OSError, sqlite3.Error) as error:
        raise SystemExit(f"\nNo pude volver a corregir: {error}") from None
    print(comparison(factory, first, variant, second))


if __name__ == "__main__":
    main()
