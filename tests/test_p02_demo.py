"""Tests de la demo online (etapa 6): la API sin base, el permiso para la página de GitHub
Pages (CORS), la página armada con build_page.py y el render.yaml."""

import re
import shlex
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import build_page
import serve
from app.main import create_app
from digits.config import Config
from digits.lens import Lens
from digits.origin import check_origin

ROOT = Path(__file__).resolve().parents[1]
PAGES = "https://lucas-arce6.github.io"
SEVEN = {"width": 280, "height": 280, "strokes": [[[60, 50], [220, 50], [120, 250]]]}


@pytest.fixture(scope="module")
def lens():
    return Lens.load(ROOT / "models" / "cnn.pt")


@pytest.fixture
def started(monkeypatch):
    """serve.main sin levantar el servidor (como en test_p02_serve.py)."""
    calls = {}
    monkeypatch.setattr(serve.uvicorn, "run", lambda app, host, port, **kw: calls.update(app=app))
    monkeypatch.setattr(serve, "check_port_is_free", lambda port, host="": None)
    return calls


def preflight(client, origin):
    """La pregunta que hace el navegador antes de mandar un dibujo desde otro sitio."""
    return client.options(
        "/api/predict",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )


# --- El portero (CORS) --------------------------------------------------------------------------
def test_the_page_on_github_pages_can_use_the_api(lens):
    client = TestClient(create_app(lens, Config(), allow_origins=[PAGES]))
    assert preflight(client, PAGES).headers["access-control-allow-origin"] == PAGES
    answer = client.post("/api/predict", json=SEVEN, headers={"Origin": PAGES})
    assert answer.status_code == 200 and answer.json()["digit"] == 7
    assert answer.headers["access-control-allow-origin"] == PAGES


def test_other_sites_cannot(lens):
    client = TestClient(create_app(lens, Config(), allow_origins=[PAGES]))
    assert "access-control-allow-origin" not in preflight(client, "https://otro.sitio").headers
    answer = client.post("/api/predict", json=SEVEN, headers={"Origin": "https://otro.sitio"})
    assert "access-control-allow-origin" not in answer.headers


def test_without_a_list_nobody_else_can(lens):
    # La app de la compu (serve.py sin --allow-origin) solo la usa su propia página.
    client = TestClient(create_app(lens, Config()))
    assert "access-control-allow-origin" not in preflight(client, PAGES).headers


@pytest.mark.parametrize("origin", [PAGES, "http://127.0.0.1:8001"])
def test_good_origins(origin):
    assert check_origin(origin) == origin


def test_origins_go_lowercase_like_the_browser_sends_them():
    assert check_origin("https://Lucas-Arce6.github.io") == PAGES
    assert check_origin(" HTTP://127.0.0.1:8001 ") == "http://127.0.0.1:8001"


@pytest.mark.parametrize(
    "origin",
    [
        f"{PAGES}/",  # con barra final: el navegador nunca manda así su dirección
        f"{PAGES}/digit-lens",  # con ruta
        "lucas-arce6.github.io",  # sin esquema
        "ftp://lucas-arce6.github.io",
        "https://",
        f"{PAGES}?a=1",
        f"{PAGES}:443",  # el puerto de siempre: el navegador no lo manda
        "http://127.0.0.1:80",
        "https://lucas@lucas-arce6.github.io",  # con usuario
        "https://lucas-arce6.github.io:puerto",
    ],
)
def test_bad_origins(origin):
    with pytest.raises(ValueError, match="no es la dirección de un sitio"):
        check_origin(origin)


# --- serve.py como en Render --------------------------------------------------------------------
def test_no_db_saves_nothing(started, capsys):
    serve.main(["--no-browser", "--no-db"])
    client = TestClient(started["app"])
    assert client.get("/api/model").json()["saving"] is False
    assert client.post("/api/exams").status_code in (404, 405)
    assert not Path("data").exists()  # ni siquiera crea la base vacía
    assert "no guarda dibujos" in capsys.readouterr().out


def test_allow_origin_reaches_the_app(started, capsys):
    serve.main(["--no-browser", "--no-db", "--allow-origin", PAGES])
    client = TestClient(started["app"])
    assert preflight(client, PAGES).headers["access-control-allow-origin"] == PAGES
    assert f"La página de {PAGES} puede usar la API" in capsys.readouterr().out


def test_bad_allow_origin_exits_cleanly(started):
    with pytest.raises(SystemExit) as error:
        serve.main(["--no-browser", "--allow-origin", f"{PAGES}/"])
    assert "no es la dirección de un sitio" in str(error.value)
    assert not started


def render_command() -> list[str]:
    """El comando con que Render arranca la imagen (`dockerCommand` de render.yaml)."""
    text = (ROOT / "render.yaml").read_text(encoding="utf-8")
    match = re.search(r"^\s*dockerCommand:\s*(.+)$", text, re.MULTILINE)
    assert match, "render.yaml no tiene dockerCommand"
    return shlex.split(match.group(1))


def test_render_starts_the_demo_as_planned(started):
    command = render_command()
    assert command[:2] == ["python", "serve.py"]
    serve.main(command[2:])  # el mismo comando, con uvicorn de mentira
    client = TestClient(started["app"])
    assert client.get("/api/model").json()["saving"] is False  # no guarda dibujos
    assert preflight(client, PAGES).headers["access-control-allow-origin"] == PAGES
    assert not Path("data").exists()


def test_render_listens_where_render_looks():
    text = (ROOT / "render.yaml").read_text(encoding="utf-8")
    command = render_command()
    # Render manda los pedidos al puerto 10000 y, adentro de la caja, hay que escuchar en 0.0.0.0.
    assert command[command.index("--port") + 1] == "10000"
    assert command[command.index("--host") + 1] == "0.0.0.0"
    assert re.search(r"^\s*plan:\s*free\s*$", text, re.MULTILINE)
    assert re.search(r"^\s*healthCheckPath:\s*/api/model\s*$", text, re.MULTILINE)


# --- La página para GitHub Pages ----------------------------------------------------------------
def test_page_knows_where_the_api_is(tmp_path):
    index = build_page.build_page("https://digit-lens.onrender.com", tmp_path / "page")
    html = index.read_text(encoding="utf-8")
    assert '<meta name="digit-lens-api" content="https://digit-lens.onrender.com">' in html
    assert build_page.EMPTY_API not in html
    # Todo lo demás viaja tal cual: el código, los estilos y la letra.
    for name in (
        "app.js",
        "styles.css",
        "fonts/recursive-latin.woff2",
        "fonts/Recursive-OFL.txt",
        "fonts/Archivo.woff2",
    ):
        assert (tmp_path / "page" / name).read_bytes() == (build_page.STATIC / name).read_bytes()


def test_page_shows_a_card_when_the_link_is_shared(tmp_path):
    site = "https://lucas-arce6.github.io/digit-lens"
    index = build_page.build_page(PAGES, tmp_path / "page", f"{site}/")
    html = index.read_text(encoding="utf-8")
    assert f'<meta property="og:url" content="{site}/">' in html
    assert f'<meta property="og:image" content="{site}/preview.png">' in html
    picture = (tmp_path / "page" / "preview.png").read_bytes()
    assert picture[:8] == b"\x89PNG\r\n\x1a\n"
    assert struct.unpack(">II", picture[16:24]) == (1200, 630)  # la medida que piden
    plain = build_page.build_page(PAGES, tmp_path / "sola").read_text(encoding="utf-8")
    assert "og:" not in plain  # sin --site, sin etiquetas para compartir


def test_the_published_page_wears_the_frame_of_the_portfolio(tmp_path):
    # /frame.js lo publica el portfolio, en el mismo dominio: la barra de arriba y la espera. Va
    # primero, para que la barra aparezca con la página. En la compu no está, y no hace falta.
    site = "https://lucas-arce6.github.io/digit-lens"
    html = build_page.build_page(PAGES, tmp_path / "page", site).read_text(encoding="utf-8")
    frame = '<script src="/frame.js" data-project="digit-lens"></script>'
    assert html[html.index("<body>") :].splitlines()[1].strip() == frame
    plain = build_page.build_page(PAGES, tmp_path / "sola").read_text(encoding="utf-8")
    assert "/frame.js" not in plain and "/frame.js" not in INDEX


def test_the_page_says_who_made_it_and_where_the_code_is():
    assert "Lucas Arce" in INDEX
    assert 'href="https://github.com/Lucas-Arce6/digit-lens"' in INDEX
    assert 'href="https://www.linkedin.com/in/arce-lucas"' in INDEX
    assert 'rel="icon"' in INDEX


def test_the_app_page_talks_to_its_own_server():
    # La página de serve.py no cambia: dirección vacía = la API está donde está la página.
    html = (build_page.STATIC / "index.html").read_text(encoding="utf-8")
    assert html.count(build_page.EMPTY_API) == 1


def test_page_never_overwrites_a_folder_with_things(tmp_path):
    (tmp_path / "page").mkdir()
    (tmp_path / "page" / "importante.txt").write_text("no me borres")
    with pytest.raises(ValueError, match="ya tiene cosas"):
        build_page.build_page(PAGES, tmp_path / "page")
    assert (tmp_path / "page" / "importante.txt").read_text() == "no me borres"


def test_page_rejects_a_bad_api(tmp_path):
    with pytest.raises(ValueError, match="no es la dirección de un sitio"):
        build_page.build_page("digit-lens.onrender.com", tmp_path / "page")
    assert not (tmp_path / "page").exists()


def test_build_page_program(capsys):
    build_page.main(["--api", "https://digit-lens.onrender.com"])
    assert Path("build/page/index.html").is_file()  # en la carpeta del test (conftest)
    assert "https://digit-lens.onrender.com" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:  # la segunda vez, la carpeta ya tiene cosas
        build_page.main(["--api", "https://digit-lens.onrender.com"])
    assert "No pude armar la página" in str(error.value)


def test_the_workflow_builds_the_page_for_the_render_api():
    workflow = (ROOT / ".github" / "workflows" / "page.yml").read_text(encoding="utf-8")
    api = re.search(r"API_URL:\s*(\S+)", workflow).group(1)
    assert check_origin(api).startswith("https://")
    assert "build_page.py --api" in workflow and '--site "$SITE_URL"' in workflow
    # Y la API deja pasar a la página que arma ese workflow (la de GitHub Pages).
    assert PAGES in render_command()


def test_serve_builds_in_a_temporary_folder(monkeypatch):
    served = {}

    def fake_serve(folder, port):
        served.update(port=port, html=(folder / "index.html").read_text(encoding="utf-8"))

    monkeypatch.setattr(build_page, "serve_folder", fake_serve)
    build_page.main(["--api", "http://127.0.0.1:8010", "--serve", "8011"])
    assert served["port"] == 8011
    assert 'content="http://127.0.0.1:8010"' in served["html"]
    assert not Path("build").exists()  # nada queda en la carpeta del proyecto


def test_render_uses_one_thread():
    text = (ROOT / "render.yaml").read_text(encoding="utf-8")
    assert re.search(r"key:\s*OMP_NUM_THREADS\s*\n\s*value:\s*\"1\"", text)


# --- La página: lo que no se puede olvidar (app.js no tiene tests propios) ----------------------
APP_JS = (ROOT / "app" / "static" / "app.js").read_text(encoding="utf-8")
INDEX = (ROOT / "app" / "static" / "index.html").read_text(encoding="utf-8")


def test_every_request_goes_to_the_api_address():
    # Un fetch sin la dirección de la API, en la demo online, le pediría a GitHub Pages.
    calls = re.findall(r"fetch\(([^,)]*)", APP_JS)
    assert calls, "no encontré ningún fetch en app.js"
    for argument in calls:
        assert (
            argument.strip().startswith(("API", "`${API}")) or argument.strip() == '"/api/model"'
        ), argument
    # El único sin API es el de la compu: el de la ficha cuando la página y la API viven juntas.
    assert APP_JS.count('fetch("/api/model")') == 1
    assert "if (!REMOTE) {" in APP_JS


def test_the_page_talks_to_the_frame():
    # La barra cambia el idioma, y un link del portfolio puede pedirlo (?lang=es).
    assert 'addEventListener("demo:lang", (event) => applyLanguage(event.detail));' in APP_JS
    asked = APP_JS[APP_JS.index("function pickLanguage") :].split("\n}\n")[0]
    assert asked.index('get("lang")') < asked.index("LANG_KEY")
    # Mientras el servidor despierta, la grabación va en el lugar de la respuesta.
    assert 'demoFrame?.wait(el.waiting, "server")' in APP_JS
    css = (ROOT / "app" / "static" / "styles.css").read_text(encoding="utf-8")
    assert "[data-framed] .masthead" in css


def test_every_element_app_js_uses_is_on_the_page():
    # Si falta uno, la app se cae al arrancar (el elemento es null).
    ids = set(re.findall(r'\$\("([\w-]+)"\)', APP_JS))
    assert {"demo-note", "wake-note", "api-link"} <= ids
    for element_id in ids:
        assert f'id="{element_id}"' in INDEX, element_id
