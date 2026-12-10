"""Tests de la API de la etapa 5: guardar dibujos, el modo examen y el boletín "tu letra"."""

import base64
from collections import Counter
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import create_app
from digits.config import Config
from digits.db import Store
from digits.lens import Lens

SHIPPED = Path(__file__).resolve().parents[1] / "models" / "cnn.pt"
SEVEN = {"width": 280, "height": 280, "strokes": [[[60, 50], [220, 50], [120, 250]]]}
ONE = {"width": 280, "height": 280, "strokes": [[[140, 40], [140, 240]]]}


@pytest.fixture(scope="module")
def lens():
    return Lens.load(SHIPPED)


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "drawings.db")


@pytest.fixture
def client(lens, store):
    # Un examen cortito: cada número una sola vez (10 dibujos).
    return TestClient(create_app(lens, Config(exam_per_digit=1), store))


def start_exam(client) -> dict:
    response = client.post("/api/exams")
    assert response.status_code == 200
    return response.json()


def answer(client, exam_id: int, position: int, drawing: dict = ONE):
    return client.post(
        f"/api/exams/{exam_id}/answers", json={"position": position, "drawing": drawing}
    )


def test_model_info_says_saving_is_on(client, lens):
    info = client.get("/api/model").json()
    assert info["saving"] is True
    assert info["version"] == lens.version and len(info["version"]) == 12
    assert info["exam_per_digit"] == 1
    assert len(info["test_acc_by_digit"]) == 10


def test_confirm_a_free_drawing(client):
    response = client.post("/api/drawings", json={"truth": 7, "drawing": SEVEN})
    assert response.status_code == 200
    saved = response.json()
    assert saved["digit"] == 7 and saved["count"] == 1
    free = client.get("/api/report").json()["free"]
    assert free == {"total": 1, "correct": 1}


def test_correct_a_free_drawing(client):
    client.post("/api/drawings", json={"truth": 3, "drawing": SEVEN})  # "no, era el 3"
    report = client.get("/api/report").json()
    assert report["free"] == {"total": 1, "correct": 0}
    assert report["total"] == 0  # el modo libre no cuenta para tu letra


@pytest.mark.parametrize(
    "body",
    [
        {"truth": 10, "drawing": SEVEN},
        {"truth": -1, "drawing": SEVEN},
        {"truth": 7},
        {"truth": 7, "drawing": {"width": 280, "height": 280, "strokes": []}},
    ],
)
def test_bad_saves_are_422_and_save_nothing(client, store, body):
    assert client.post("/api/drawings", json=body).status_code == 422
    assert store.count() == 0


def test_a_whole_exam(client):
    exam = start_exam(client)
    assert (exam["size"], exam["answered"], exam["done"]) == (10, 0, False)
    assert exam["results"] is None
    asked = []
    for position in range(10):
        asked.append(exam["asked"])
        exam = answer(client, exam["id"], position).json()
        if position < 9:
            # Durante el examen, la API no dice qué leyó la red: ni el número ni la corrección.
            assert exam["results"] is None and not exam["done"]
            assert "digit" not in exam
    assert Counter(asked) == {digit: 1 for digit in range(10)}
    assert exam["done"] and exam["answered"] == 10 and exam["asked"] is None
    # Recién al terminar, la corrección: siempre se dibujó un 1, así que solo acertó el turno "1".
    results = exam["results"]
    assert [turn["asked"] for turn in results] == asked
    assert all(turn["said"] == 1 for turn in results)


def test_report_after_an_exam(client):
    exam = start_exam(client)
    for position in range(10):
        answer(client, exam["id"], position)
    report = client.get("/api/report").json()
    assert (report["total"], report["correct"]) == (10, 1)
    assert report["by_digit"][1] == {"digit": 1, "total": 1, "correct": 1}
    assert report["by_digit"][7] == {"digit": 7, "total": 1, "correct": 0}
    assert len(report["confusions"]) == 5  # las cinco más comunes
    assert all(c["predicted"] == 1 for c in report["confusions"])
    assert len(report["mistakes"]) == 9
    assert all(len(base64.b64decode(m["image"])) == 28 * 28 for m in report["mistakes"])
    assert [(e["total"], e["correct"], e["planned"]) for e in report["exams"]] == [(10, 1, 10)]
    assert report["mnist"]["acc"] == pytest.approx(0.9915)
    assert len(report["mnist"]["by_digit"]) == 10
    assert report["setup"]["center_drawing"] is True


def test_report_hides_an_exam_in_progress(client):
    exam = start_exam(client)
    for position in range(3):
        assert answer(client, exam["id"], position, SEVEN).status_code == 200
    report = client.get("/api/report").json()
    assert report["total"] == 0  # nada de lo que leyó la red, hasta terminar
    assert report["confusions"] == [] and report["mistakes"] == [] and report["exams"] == []


def test_huge_exam_id_is_a_bad_request(client):
    assert client.get(f"/api/exams/{2**64}").status_code == 422
    assert client.get("/api/exams/0").status_code == 422


def test_report_shows_its_sql(client):
    sql = client.get("/api/report").json()["sql"]
    assert "GROUP BY truth" in sql["by_digit"]
    assert "JOIN" in sql["exams"]
    assert set(sql) == {"overall", "by_digit", "confusions", "mistakes", "exams", "free"}


def test_resume_an_exam(client):
    exam = start_exam(client)
    answer(client, exam["id"], 0)
    answer(client, exam["id"], 1)
    again = client.get(f"/api/exams/{exam['id']}").json()  # recargaste la página
    assert again["answered"] == 2 and again["results"] is None


def test_the_same_turn_twice_is_409(client):
    exam = start_exam(client)
    assert answer(client, exam["id"], 0).status_code == 200
    assert answer(client, exam["id"], 0).status_code == 409  # doble clic
    assert answer(client, exam["id"], 4).status_code == 409  # un turno que no toca
    assert client.get(f"/api/exams/{exam['id']}").json()["answered"] == 1


def test_finished_exam_is_409(client):
    exam = start_exam(client)
    for position in range(10):
        answer(client, exam["id"], position)
    assert answer(client, exam["id"], 10).status_code == 409


def test_unknown_exam_is_404(client):
    assert client.get("/api/exams/99").status_code == 404
    assert answer(client, 99, 0).status_code == 404


def test_empty_exam_drawing_is_422(client):
    exam = start_exam(client)
    empty = {"width": 280, "height": 280, "strokes": [[]]}
    assert answer(client, exam["id"], 0, empty).status_code == 422
    assert client.get(f"/api/exams/{exam['id']}").json()["answered"] == 0


def test_report_only_counts_this_setup(lens, store, client):
    exam = start_exam(client)
    for position in range(10):
        answer(client, exam["id"], position)
    # La misma base, abierta con el preparado apagado: esos 10 dibujos no son de este Setup.
    raw = TestClient(create_app(lens, Config(center_drawing=False), store))
    report = raw.get("/api/report").json()
    assert report["total"] == 0 and report["setup"]["center_drawing"] is False


def test_without_a_store_nothing_is_saved(lens):
    # La demo online (etapa 6) no guarda dibujos de desconocidos: sin base, no hay dónde.
    bare = TestClient(create_app(lens, Config()))
    assert bare.get("/api/model").json()["saving"] is False
    assert bare.post("/api/drawings", json={"truth": 7, "drawing": SEVEN}).status_code in (404, 405)
    assert bare.post("/api/exams").status_code in (404, 405)
    assert bare.get("/api/report").status_code == 404
