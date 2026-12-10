"""Tests de query.py: la consola SQL de solo lectura."""

import hashlib
import json
from contextlib import closing
from pathlib import Path

import numpy as np
import pytest

import query
from digits.db import Setup, Store, open_read_only

SETUP = Setup(model="7f3fd0223554", center_drawing=True, pen_ratio=0.15)
SEVEN = {"width": 280, "height": 280, "strokes": [[[60, 50], [220, 50], [120, 250]]]}


@pytest.fixture
def db(tmp_path) -> Path:
    path = tmp_path / "drawings.db"
    Store(path).save_drawing(
        truth=7,
        predicted=7,
        confidence=0.998765,
        image=np.full((28, 28), 9, dtype=np.uint8),
        strokes=json.dumps(SEVEN),
        setup=SETUP,
    )
    return path


@pytest.fixture
def conn(db):
    with closing(open_read_only(db)) as conn:
        yield conn


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_answers_a_query(conn):
    out = query.run(conn, "SELECT truth, predicted, confidence, exam_id FROM drawings")
    assert "truth" in out and "predicted" in out
    assert "0.9988" in out  # los decimales, cortos
    assert "NULL" in out  # el dibujo libre no tiene examen
    assert "(1 fila)" in out


def test_grids_show_their_size_and_long_text_is_cut(conn):
    out = query.run(conn, "SELECT image, strokes FROM drawings")
    assert "<784 bytes>" in out
    assert "…" in out  # los trazos son un texto largo
    assert "120" not in out  # el final de los trazos no entra


def test_cannot_change_the_database(db, conn):
    before = digest(db)
    for sql in ("DELETE FROM drawings", "DROP TABLE drawings", "UPDATE drawings SET truth = 1"):
        assert "solo lectura" in query.run(conn, sql)
    assert digest(db) == before
    assert "(1 fila)" in query.run(conn, "SELECT id FROM drawings")


@pytest.mark.parametrize("sql", ["ATTACH DATABASE '{path}' AS otra", "VACUUM INTO '{path}'"])
def test_cannot_write_another_file(conn, tmp_path, sql):
    other = tmp_path / "otra.db"
    out = query.run(conn, sql.format(path=other.as_posix()))
    assert "SQLite no la aceptó" in out
    assert not other.exists()


def test_bad_sql_is_explained_not_raised(conn):
    assert "SQLite no la aceptó" in query.run(conn, "SELEC nada")
    assert "SQLite no la aceptó" in query.run(conn, "SELECT 1; SELECT 2")  # de a una


def test_empty_result(conn):
    assert "(ninguna fila)" in query.run(conn, "SELECT id FROM drawings WHERE truth = 3")


def test_long_results_are_cut(conn):
    sql = (
        "WITH RECURSIVE n(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM n WHERE x < 60) "
        "SELECT x FROM n"
    )
    out = query.run(conn, sql)
    assert "60 filas" in out and "10 más" in out
    shown = [line.strip() for line in out.splitlines()]
    assert "50" in shown and "51" not in shown


def test_main_runs_one_query(db, capsys):
    query.main(["--db", str(db), "SELECT COUNT(*) AS dibujos FROM drawings"])
    out = capsys.readouterr().out
    assert "dibujos" in out and "(1 fila)" in out


def test_console_until_an_empty_line(db, capsys, monkeypatch):
    typed = iter(["SELECT COUNT(*) AS examenes FROM exams", ""])
    monkeypatch.setattr("builtins.input", lambda prompt="": next(typed))
    query.main(["--db", str(db)])
    out = capsys.readouterr().out
    assert "drawings (" in out and "exams (" in out  # las tablas, para saber qué preguntar
    assert "examenes" in out


def test_console_ends_with_end_of_input(db, monkeypatch):
    def no_more(prompt=""):
        raise EOFError  # Ctrl+Z y Enter en Windows, Ctrl+D en Linux

    monkeypatch.setattr("builtins.input", no_more)
    query.main(["--db", str(db)])  # termina sin error


def test_missing_db_exits_cleanly(tmp_path):
    with pytest.raises(SystemExit) as error:
        query.main(["--db", str(tmp_path / "nada.db"), "SELECT 1"])
    assert "no hay una base" in str(error.value)
