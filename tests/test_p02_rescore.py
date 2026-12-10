"""Tests de rescore.py: volver a corregir el examen con otra red u otras perillas.

La base de prueba tiene un examen de dos turnos (un 7 y un 1) guardado con notas viejas y
equivocadas ("leyó 0"): si rescore.py lee los trazos de nuevo, las notas tienen que cambiar.
"""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

import rescore
from digits.config import Config
from digits.db import Setup, Store, memory_copy
from digits.lens import SHIPPED_MODEL, Lens

SEVEN = {"width": 280, "height": 280, "strokes": [[[60, 50], [220, 50], [120, 250]]]}
ONE = {"width": 280, "height": 280, "strokes": [[[140, 40], [140, 240]]]}
OLD = Setup(model="redvieja0000", center_drawing=True, pen_ratio=0.15)
BLANK = np.zeros((28, 28), dtype=np.uint8)


@pytest.fixture(scope="module")
def lens():
    return Lens.load(SHIPPED_MODEL)


def save_exam(store: Store, drawings: list[tuple[int, dict]]) -> None:
    """Guarda un examen entero con notas viejas: la red "leyó 0" en todos los turnos."""
    exam = store.start_exam("".join(str(truth) for truth, _ in drawings))
    for position, (_, drawing) in enumerate(drawings):
        store.answer_exam(
            exam.id,
            position,
            predicted=0,
            confidence=0.5,
            image=BLANK,
            strokes=json.dumps(drawing),
            setup=OLD,
        )


@pytest.fixture
def db(tmp_path) -> Path:
    path = tmp_path / "drawings.db"
    store = Store(path)
    save_exam(store, [(7, SEVEN), (1, ONE)])
    store.save_drawing(  # uno del modo libre: no se vuelve a corregir
        truth=7, predicted=0, confidence=0.5, image=BLANK, strokes=json.dumps(SEVEN), setup=OLD
    )
    return path


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_regrade_reads_the_strokes_again(db, lens):
    with closing(memory_copy(db)) as conn:
        result = rescore.regrade(conn, rescore.Grader(lens, Config()))
    assert (result.total, result.correct) == (2, 2)  # las notas viejas decían 0: ahora, 7 y 1
    assert result.by_digit[7].correct == 1 and result.by_digit[1].correct == 1
    assert result.mistakes == []


def test_regrade_signs_with_the_new_setup(db, lens):
    with closing(memory_copy(db)) as conn:
        rescore.regrade(conn, rescore.Grader(lens, Config(center_drawing=False)))
        rows = conn.execute("SELECT mode, model, center_drawing FROM drawings ORDER BY id")
        signed = [tuple(row) for row in rows]
    assert signed == [
        ("exam", lens.version, 0),
        ("exam", lens.version, 0),
        ("free", "redvieja0000", 1),  # el modo libre queda como estaba
    ]


def test_regrade_keeps_the_new_grid(db, lens):
    with closing(memory_copy(db)) as conn:
        rescore.regrade(conn, rescore.Grader(lens, Config()))
        images = [row[0] for row in conn.execute("SELECT image FROM drawings WHERE mode = 'exam'")]
    assert all(len(image) == 784 and any(image) for image in images)  # ya no son hojas en blanco


def test_unfinished_exams_are_not_regraded(db, lens):
    store = Store(db)
    exam = store.start_exam("77")  # empieza y deja a medias
    store.answer_exam(
        exam.id, 0, predicted=0, confidence=0.5, image=BLANK, strokes=json.dumps(SEVEN), setup=OLD
    )
    with closing(memory_copy(db)) as conn:
        result = rescore.regrade(conn, rescore.Grader(lens, Config()))
        left = conn.execute("SELECT model FROM drawings WHERE exam_id = ?", (exam.id,)).fetchone()
    assert result.total == 2 and len(result.exams) == 1
    assert left[0] == "redvieja0000"


def test_an_older_database_still_works(db, lens):
    # Una base de antes de la vista finished_exams: la copia en memoria se la suma.
    with sqlite3.connect(db) as conn:
        conn.execute("DROP VIEW finished_exams")
    conn.close()
    with closing(memory_copy(db)) as copy:
        assert rescore.regrade(copy, rescore.Grader(lens, Config())).total == 2


def test_no_ink_on_the_canvas_is_a_blank_page(lens):
    # Sin preparar el dibujo, un trazo hecho todo afuera del lienzo no deja tinta adentro.
    outside = {"width": 280, "height": 280, "strokes": [[[400, 400], [500, 500]]]}
    look = rescore.look_again(
        json.dumps(outside), rescore.Grader(lens, Config(center_drawing=False))
    )
    assert look.image.shape == (28, 28) and not look.image.any()


def test_broken_strokes_are_reported(lens):
    with pytest.raises(ValueError, match="trazos"):
        rescore.look_again("{no es json", rescore.Grader(lens, Config()))


def test_the_database_is_not_touched(db, capsys):
    before = digest(db)
    rescore.main(["--db", str(db), "--set", "center_drawing=no"])
    assert digest(db) == before


def test_main_prints_both_columns(db, capsys):
    rescore.main(["--db", str(db), "--set", "pen_ratio=0.05"])
    out = capsys.readouterr().out
    assert "2 dibujos de 1 examen" in out
    assert "trazo 0.15" in out and "trazo 0.05" in out  # A de fábrica, B con el cambio
    assert "2 de 2" in out and "100,0%" in out


def test_without_changes_it_says_so(db, capsys):
    rescore.main(["--db", str(db)])
    assert "--set" in capsys.readouterr().out  # sugiere qué cambiar


def test_missing_db_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit) as error:
        rescore.main(["--db", str(tmp_path / "nada.db")])
    assert "no hay una base" in str(error.value)


def test_no_exam_yet_exits_cleanly(tmp_path):
    Store(tmp_path / "vacia.db")
    with pytest.raises(SystemExit) as error:
        rescore.main(["--db", str(tmp_path / "vacia.db")])
    assert "todavía no hay dibujos del examen" in str(error.value)


def test_bad_knob_exits_cleanly(db):
    with pytest.raises(SystemExit) as error:
        rescore.main(["--db", str(db), "--set", "pen_ratio=3"])
    assert "pen_ratio" in str(error.value)
