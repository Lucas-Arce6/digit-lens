"""Tests de serve.py: arranca con la red del proyecto y frena limpio si algo falta."""

import socket
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import serve

REAL_PORT_CHECK = serve.check_port_is_free


@pytest.fixture
def started(monkeypatch):
    """Reemplaza uvicorn.run: guarda la app y la dirección en vez de levantar el servidor.

    También saltea el chequeo del puerto: si Lucas tiene la app abierta en el 8000, los tests
    tienen que andar igual.
    """
    calls = {}

    def fake_run(app, host, port, **kwargs):
        calls.update(app=app, host=host, port=port)

    monkeypatch.setattr(serve.uvicorn, "run", fake_run)
    monkeypatch.setattr(serve, "check_port_is_free", lambda port, host="": None)
    return calls


def test_serve_starts_with_the_shipped_model(started, capsys):
    serve.main(["--no-browser", "--port", "8765"])
    assert started["host"] == "127.0.0.1" and started["port"] == 8765  # solo esta compu
    assert TestClient(started["app"]).get("/api/model").status_code == 200
    out = capsys.readouterr().out
    assert "http://127.0.0.1:8765" in out
    assert "99" in out  # el acierto de la red, para saber cuál se cargó


def test_missing_model_exits_cleanly(started, tmp_path):
    with pytest.raises(SystemExit) as error:
        serve.main(["--no-browser", "--model", str(tmp_path / "nada.pt")])
    assert "No pude arrancar la app" in str(error.value)
    assert "No encuentro la red" in str(error.value)
    assert not started


def test_bad_knob_exits_cleanly(started):
    with pytest.raises(SystemExit) as error:
        serve.main(["--no-browser", "--set", "pen_ratio=3"])
    assert "pen_ratio" in str(error.value)


def test_knob_reaches_the_app(started):
    serve.main(["--no-browser", "--set", "center_drawing=no"])
    assert TestClient(started["app"]).get("/api/model").json()["center_drawing"] is False


def test_busy_port_exits_cleanly(started, monkeypatch):
    monkeypatch.setattr(serve, "check_port_is_free", REAL_PORT_CHECK)
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        with pytest.raises(SystemExit) as error:
            serve.main(["--no-browser", "--port", str(port)])
    assert "ocupado" in str(error.value)
    assert not started


def test_opens_the_browser(started, monkeypatch):
    opened = []
    monkeypatch.setattr(serve, "open_browser_soon", opened.append)
    serve.main(["--port", "8766"])
    assert opened == ["http://127.0.0.1:8766"]


def test_drawings_go_where_db_says(started, capsys):
    serve.main(["--no-browser", "--db", "otra/dibujos.db"])
    assert Path("otra/dibujos.db").is_file()  # la base se crea sola, con su carpeta
    assert TestClient(started["app"]).get("/api/model").json()["saving"] is True
    assert "Dibujos guardados: 0, en otra/dibujos.db" in capsys.readouterr().out


def test_default_db_is_in_data(started):
    # Cada test corre en su carpeta temporal: la base de verdad nunca se toca.
    serve.main(["--no-browser"])
    assert Path("data/p02/drawings.db").is_file()


def test_unopenable_db_exits_cleanly(started, tmp_path):
    with pytest.raises(SystemExit) as error:
        serve.main(["--no-browser", "--db", str(tmp_path)])  # una carpeta, no un archivo
    assert "base de dibujos" in str(error.value)
    assert not started


def test_host_reaches_uvicorn(started):
    # Adentro de Docker la app escucha en 0.0.0.0; la dirección para abrir sigue siendo la misma.
    serve.main(["--no-browser", "--host", "0.0.0.0"])
    assert started["host"] == "0.0.0.0"
