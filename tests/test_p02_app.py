"""Tests de la API: la página, la ficha de la red y la predicción (sin levantar un servidor)."""

import base64
import math
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import MAX_COORDINATE, MAX_POINTS, MAX_STROKES, create_app
from digits.config import Config
from digits.lens import Lens

SHIPPED = Path(__file__).resolve().parents[1] / "models" / "cnn.pt"
SEVEN = {"width": 280, "height": 280, "strokes": [[[60, 50], [220, 50], [120, 250]]]}


@pytest.fixture(scope="module")
def lens():
    return Lens.load(SHIPPED)


@pytest.fixture
def client(lens):
    return TestClient(create_app(lens, Config()))


def test_page_is_served(client):
    response = client.get("/")
    assert response.status_code == 200
    assert "text/html" in response.headers["content-type"]


def test_model_info(client, lens):
    info = client.get("/api/model").json()
    assert info["model"] == "cnn"
    assert info["test_acc"] == pytest.approx(lens.test_acc)
    assert [layer["channels"] for layer in info["layers"]] == [16, 32]
    assert len(info["kernels"]) == 16 and len(info["kernels"][0]) == 3
    assert info["center_drawing"] is True


def test_predict_returns_everything(client):
    response = client.post("/api/predict", json=SEVEN)
    assert response.status_code == 200
    body = response.json()
    assert body["digit"] == 7
    assert len(body["confidences"]) == 10
    assert math.isclose(sum(body["confidences"]), 1.0, rel_tol=1e-4)
    assert len(base64.b64decode(body["image"])) == 28 * 28  # la grilla que vio, fila por fila
    for layer in body["layers"]:
        data = base64.b64decode(layer["data"])
        assert len(data) == layer["channels"] * layer["side"] * layer["side"]
        assert max(data) == 255


def test_empty_drawing_is_422(client):
    for strokes in ([], [[]]):
        response = client.post(
            "/api/predict", json={"width": 280, "height": 280, "strokes": strokes}
        )
        assert response.status_code == 422
        assert response.json()["detail"] == "empty drawing"


def test_too_many_points_is_422(client):
    many = [[[i % 280, i % 280] for i in range(MAX_POINTS + 1)]]
    response = client.post("/api/predict", json={"width": 280, "height": 280, "strokes": many})
    assert response.status_code == 422


@pytest.mark.parametrize(
    "drawing",
    [
        {"width": 0, "height": 280, "strokes": [[[1, 1]]]},
        {"width": 280, "height": 100_000, "strokes": [[[1, 1]]]},
        {"width": 280, "height": 280, "strokes": [[[1, "NaN"]]]},
        {"width": 280, "height": 280, "strokes": [[[-1e308, 0], [1e308, 0]]]},  # se desbordaba
        {"width": 280, "height": 280, "strokes": [[[1e9, 1]]]},
        {"width": 280, "height": 280, "strokes": [[[1, 2, 3]]]},
        {"width": 280, "height": 280, "strokes": "un siete"},
        {"width": 280, "height": 280},
    ],
)
def test_bad_drawings_are_422(client, drawing):
    assert client.post("/api/predict", json=drawing).status_code == 422


def test_too_many_points_in_one_stroke_stops_at_the_stroke(client):
    # El tope va trazo por trazo: un trazo de millones de puntos se corta al pasar los 5.000,
    # sin esperar a revisarlos todos.
    many = [[[i % 280, i % 280] for i in range(MAX_POINTS + 1)]]
    errors = client.post(
        "/api/predict", json={"width": 280, "height": 280, "strokes": many}
    ).json()["detail"]
    assert errors[0]["type"] == "too_long"


def test_a_huge_request_is_refused_without_reading_it(client):
    # Sin tope, un solo pedido de 20 MB suma más de 700 MB de memoria: el servidor gratis tiene
    # 512 y se cae. Los topes de puntos no alcanzan: se revisan recién con todo el pedido leído.
    huge = b'{"width": 280, "height": 280, "strokes": [[' + b"[1, 2], " * 125_000 + b"[1, 2]]]}"
    assert client.post("/api/predict", content=huge).status_code == 413
    # Aunque no avise cuánto pesa (lo manda de a pedazos).
    pieces = (huge[i : i + 10_000] for i in range(0, len(huge), 10_000))
    assert client.post("/api/predict", content=pieces).status_code == 413


def test_the_longest_drawing_always_fits(client):
    # Todos los trazos y todos los puntos que se permiten, con todos los decimales que puede
    # mandar un navegador: lo tiene que contestar la red, no frenarlo el tope de tamaño.
    each = MAX_POINTS // MAX_STROKES
    point = [-12345.678901234567, 98765.432109876543]
    longest = {"width": 4096, "height": 4096, "strokes": [[point] * each] * MAX_STROKES}
    longest["strokes"][0] = [[10, 10], [200, 200]] + [point] * (each - 2)
    assert client.post("/api/predict", json=longest).status_code == 200


def test_coordinates_off_the_canvas_are_fine(client):
    # Un trazo que se sale del lienzo (el navegador lo sigue aunque salga) no es un error.
    edge = {"width": 280, "height": 280, "strokes": [[[-MAX_COORDINATE, 10], [MAX_COORDINATE, 20]]]}
    assert client.post("/api/predict", json=edge).status_code == 200


def test_center_off_with_nothing_on_the_canvas_is_422(lens):
    raw = TestClient(create_app(lens, Config(center_drawing=False)))
    outside = {"width": 280, "height": 280, "strokes": [[[900, 900], [950, 990]]]}
    response = raw.post("/api/predict", json=outside)
    assert response.status_code == 422
    assert response.json()["detail"] == "empty drawing"


def test_single_tap_is_200(client):
    tap = {"width": 280, "height": 280, "strokes": [[[140, 140]]]}
    assert client.post("/api/predict", json=tap).status_code == 200


def test_center_off_changes_what_the_network_sees(lens):
    corner = {"width": 280, "height": 280, "strokes": [[[5, 5], [5, 45], [30, 45]]]}
    centered = TestClient(create_app(lens, Config())).post("/api/predict", json=corner).json()
    raw = TestClient(create_app(lens, Config(center_drawing=False)))
    assert raw.get("/api/model").json()["center_drawing"] is False
    seen = base64.b64decode(raw.post("/api/predict", json=corner).json()["image"])
    assert seen != base64.b64decode(centered["image"])
    assert max(seen[28 * 10 :]) == 0  # de la fila 10 para abajo, nada: quedó en la esquina
