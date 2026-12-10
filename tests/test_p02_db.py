"""Tests de la base: guardar dibujos, el examen en orden y el boletín "tu letra contra MNIST"."""

import sqlite3
from collections import Counter

import numpy as np
import pytest

from digits.db import (
    DEFAULT_DB,
    ExamConflict,
    Setup,
    Store,
    UnknownExam,
    exam_plan,
    report,
)

APP = Setup(model="abc123def456", center_drawing=True, pen_ratio=0.15)
OTHER_NET = Setup(model="000000000000", center_drawing=True, pen_ratio=0.15)
RAW = Setup(model="abc123def456", center_drawing=False, pen_ratio=0.15)
STROKES = '{"width":280,"height":280,"strokes":[[[10,10],[20,20]]]}'


def grid(value: int = 0) -> np.ndarray:
    return np.full((28, 28), value, dtype=np.uint8)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "dibujos" / "drawings.db")


def save_free(store: Store, truth: int, predicted: int, setup: Setup = APP) -> int:
    return store.save_drawing(
        truth=truth, predicted=predicted, confidence=0.9, image=grid(), strokes=STROKES, setup=setup
    )


def answer(store: Store, exam_id: int, position: int, predicted: int, setup: Setup = APP):
    return store.answer_exam(
        exam_id,
        position,
        predicted=predicted,
        confidence=0.8,
        image=grid(position),
        strokes=STROKES,
        setup=setup,
    )


def run_exam(store: Store, plan: str, said: str, setup: Setup = APP) -> int:
    """Un examen entero: `plan` son los números pedidos y `said` lo que dijo la red en cada turno."""
    exam = store.start_exam(plan)
    for position, digit in enumerate(said):
        answer(store, exam.id, position, int(digit), setup)
    return exam.id


def test_the_database_creates_itself(tmp_path):
    path = tmp_path / "una" / "carpeta" / "nueva.db"
    Store(path)
    assert path.is_file()
    Store(path)  # abrirla de nuevo no rompe ni borra nada
    tables = {row[0] for row in sqlite3.connect(path).execute("SELECT name FROM sqlite_master")}
    assert {"drawings", "exams"} <= tables


def test_default_path_is_outside_git():
    assert DEFAULT_DB.parts[:2] == ("data", "p02")


def test_save_and_read_back(store):
    drawing_id = store.save_drawing(
        truth=7, predicted=1, confidence=0.6, image=grid(200), strokes=STROKES, setup=APP
    )
    with store.connect() as conn:
        row = conn.execute("SELECT * FROM drawings WHERE id = ?", (drawing_id,)).fetchone()
    assert (row["mode"], row["truth"], row["predicted"]) == ("free", 7, 1)
    assert row["confidence"] == pytest.approx(0.6)
    assert row["image"] == bytes([200]) * 784  # la grilla de 28×28, byte por byte
    assert (row["model"], row["center_drawing"], row["pen_ratio"]) == ("abc123def456", 1, 0.15)
    assert row["strokes"] == STROKES
    assert row["created_at"].endswith("Z")  # la hora en UTC
    assert store.count() == 1


def test_values_travel_as_parameters_not_as_sql(store):
    # Si el texto se pegara adentro de la consulta, esto borraría la tabla (inyección de SQL).
    evil = "'); DROP TABLE drawings; --"
    store.save_drawing(truth=1, predicted=1, confidence=1.0, image=grid(), strokes=evil, setup=APP)
    with store.connect() as conn:
        assert conn.execute("SELECT strokes FROM drawings").fetchone()[0] == evil


def test_the_database_refuses_impossible_rows(store):
    with pytest.raises(sqlite3.IntegrityError):
        store.save_drawing(
            truth=12, predicted=1, confidence=0.5, image=grid(), strokes=STROKES, setup=APP
        )
    with pytest.raises(sqlite3.IntegrityError):  # una grilla que no es de 28×28
        store.save_drawing(
            truth=1, predicted=1, confidence=0.5, image=np.zeros(5, np.uint8), strokes="", setup=APP
        )
    assert store.count() == 0


def test_exam_plan_has_each_digit_the_same_times():
    plan = exam_plan(10, np.random.default_rng(0))
    assert len(plan) == 100
    assert Counter(plan) == {str(digit): 10 for digit in range(10)}
    assert plan != "".join(sorted(plan))  # mezclado, no 000...111...
    assert plan == exam_plan(10, np.random.default_rng(0))  # misma semilla, mismo orden


def test_exam_goes_in_order(store):
    exam = store.start_exam("372")
    assert (exam.answered, exam.asked, exam.done) == (0, 3, False)
    exam = answer(store, exam.id, 0, predicted=3)
    assert (exam.answered, exam.asked) == (1, 7)
    assert store.exam(exam.id) == exam  # lo mismo leído de nuevo de la base (otra pestaña)
    exam = answer(store, exam.id, 1, predicted=1)
    exam = answer(store, exam.id, 2, predicted=2)
    assert exam.done and exam.asked is None
    assert store.exam_results(exam.id) == [(3, 3), (7, 1), (2, 2)]  # (pedido, lo que dijo)


def test_exam_saves_what_was_asked_as_the_truth(store):
    exam_id = run_exam(store, "58", "50")
    with store.connect() as conn:
        rows = conn.execute(
            "SELECT mode, position, truth FROM drawings WHERE exam_id = ? ORDER BY position",
            (exam_id,),
        ).fetchall()
    assert [tuple(row) for row in rows] == [("exam", 0, 5), ("exam", 1, 8)]


def test_old_position_is_a_conflict(store):
    # Un doble clic o dos pestañas: el mismo turno no se guarda dos veces.
    exam = store.start_exam("12")
    answer(store, exam.id, 0, predicted=1)
    with pytest.raises(ExamConflict):
        answer(store, exam.id, 0, predicted=1)
    with pytest.raises(ExamConflict):
        answer(store, exam.id, 5, predicted=1)  # un turno que todavía no toca
    assert store.exam(exam.id).answered == 1


def test_finished_exam_is_a_conflict(store):
    exam_id = run_exam(store, "4", "4")
    with pytest.raises(ExamConflict):
        answer(store, exam_id, 1, predicted=4)


def test_unknown_exam(store):
    with pytest.raises(UnknownExam):
        store.exam(99)
    with pytest.raises(UnknownExam):
        answer(store, 99, 0, predicted=1)


def test_report_counts_and_groups(store):
    # Pedidos: 1 1 7 7 7 9 · La red dijo: 1 1 1 1 7 4 → 3 de 6; dos 7 leídos como 1.
    run_exam(store, "117779", "111174")
    with store.connect() as conn:
        result = report(conn, APP)
    assert (result.total, result.correct) == (6, 3)
    assert [d.digit for d in result.by_digit] == list(range(10))  # los 10, aunque falten
    by_digit = {d.digit: (d.correct, d.total) for d in result.by_digit}
    assert by_digit[1] == (2, 2) and by_digit[7] == (1, 3) and by_digit[9] == (0, 1)
    assert by_digit[0] == (0, 0)
    assert [(c.truth, c.predicted, c.times) for c in result.confusions] == [(7, 1, 2), (9, 4, 1)]
    assert [(m.truth, m.predicted) for m in result.mistakes] == [(7, 1), (7, 1), (9, 4)]
    assert all(len(m.image) == 784 for m in result.mistakes)


def test_report_lists_each_exam(store):
    run_exam(store, "12", "12")
    run_exam(store, "34", "30")
    with store.connect() as conn:
        exams = report(conn, APP).exams
    assert [(e.id, e.total, e.correct, e.planned) for e in exams] == [(1, 2, 2, 2), (2, 2, 1, 2)]
    assert exams[0].started_at.endswith("Z")


def test_report_does_not_mix_networks_or_knobs(store):
    run_exam(store, "11", "11", APP)
    run_exam(store, "11", "77", OTHER_NET)  # otra red
    run_exam(store, "11", "77", RAW)  # la misma red sin preparar el dibujo
    with store.connect() as conn:
        mine = report(conn, APP)
        raw = report(conn, RAW)
    assert (mine.total, mine.correct) == (2, 2)
    assert (raw.total, raw.correct) == (2, 0)
    assert len(mine.exams) == 1


def test_report_ignores_unfinished_exams(store):
    # A medias, el boletín diría qué leyó la red antes de tiempo, y los números no están parejos.
    run_exam(store, "17", "17")
    run_exam(store, "777", "11")  # 2 de 3 turnos
    with store.connect() as conn:
        result = report(conn, APP)
    assert (result.total, result.correct) == (2, 2)
    assert result.confusions == [] and result.mistakes == []
    assert [e.id for e in result.exams] == [1]


def test_a_broken_rule_is_not_a_repeated_turn(store):
    exam = store.start_exam("12")
    with pytest.raises(sqlite3.IntegrityError):
        answer(store, exam.id, 0, predicted=12)  # CHECK (predicted BETWEEN 0 AND 9)
    assert store.exam(exam.id).answered == 0


def test_free_drawings_are_reported_apart(store):
    # Con las barras a la vista uno corrige el trazo hasta que acierta: no cuenta para tu letra.
    save_free(store, truth=3, predicted=3)
    save_free(store, truth=5, predicted=6)
    run_exam(store, "8", "0")
    with store.connect() as conn:
        result = report(conn, APP)
    assert (result.free_total, result.free_correct) == (2, 1)
    assert (result.total, result.correct) == (1, 0)


def test_empty_report(store):
    with store.connect() as conn:
        result = report(conn, APP)
    assert (result.total, result.correct, result.free_total) == (0, 0, 0)
    assert result.confusions == [] and result.mistakes == [] and result.exams == []
    assert all(d.total == 0 for d in result.by_digit)
