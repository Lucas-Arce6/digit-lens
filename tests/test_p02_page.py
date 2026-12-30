"""La página en un navegador de verdad: lo que solo se sabe midiéndola.

Un Chrome (o Edge) sin ventana abre una página en blanco, la sala de pruebas, que le va pidiendo
trabajos a este archivo: abrir la app en un marco del tamaño de un celular o de una compu, dibujar en
ella y contestar con lo que midió. Es un control remoto con un solo botón: "hacé esto y contame". Sin
librerías nuevas: el navegador ya está en la compu y en las máquinas de GitHub. Donde no hay, estos
tests se saltean.
"""

import json
import os
import queue
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path

import pytest
import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import HTMLResponse

from app.main import STATIC, create_app
from digits.config import Config
from digits.db import Store
from digits.lens import Lens

SHIPPED = Path(__file__).resolve().parents[1] / "models" / "cnn.pt"
PROGRAMS = ["google-chrome", "google-chrome-stable", "chromium", "chrome", "msedge"]
FOLDERS = [
    os.environ.get(name, "") for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA")
]
WINDOWS = ["Google/Chrome/Application/chrome.exe", "Microsoft/Edge/Application/msedge.exe"]
MAC = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

# Lo que corre en la sala de pruebas. `open` abre la app en un marco y espera a que lea el ejemplo.
ROOM = r"""<!doctype html><meta charset="utf-8"><title>sala de pruebas</title><script>
const until = async (ask, what, ms = 15000) => {
  for (const end = performance.now() + ms; performance.now() < end; ) {
    const answer = ask();
    if (answer) return answer;
    await new Promise((done) => setTimeout(done, 15));
  }
  throw new Error(`esperaba ${what}`);
};
const pause = (ms) => new Promise((done) => setTimeout(done, ms));
// `api`: con qué servidor habla ("" el de la demo, "/saving" el que guarda, "/raw" sin el preparado).
// `calm`: como quien pidió menos movimiento; el ejemplo aparece hecho y no hay que esperarlo.
// `before(page)`: corre adentro de la página antes que app.js.
const open = async ({ width = 1440, height = 900, lang = "es", framed = false, api = "", calm = true,
  hash = "", before = () => {}, ready = true } = {}) => {
  document.querySelector("iframe")?.remove();
  localStorage.clear(); // como alguien que entra por primera vez
  const asked = []; // los pedidos que hizo la página
  window.prepare = (page) => {
    if (framed) {
      page.document.documentElement.dataset.framed = "";
      page.document.head.insertAdjacentHTML("beforeend", "<style>body { padding-top: 60px }</style>"); // lo que ocupa la barra
    }
    const media = page.matchMedia.bind(page);
    page.matchMedia = (query) => (query.includes("reduced-motion") ? { matches: calm } : media(query));
    const real = page.fetch.bind(page);
    page.fetch = (where, options) => {
      asked.push(String(where));
      return real(String(where).replace("/api/", `${api}/api/`), options);
    };
    before(page);
  };
  const box = Object.assign(document.createElement("iframe"), { width, height, src: `/app?lang=${lang}${hash}` });
  box.style.border = 0;
  document.body.append(box);
  await new Promise((done) => (box.onload = done));
  const page = box.contentWindow;
  const state = page.eval("state"); // lo que app.js sabe
  const $ = (one) => page.document.querySelector(one);
  const $$ = (many) => [...page.document.querySelectorAll(many)];
  // Un trazo con el dedo. Las posiciones van de 0 a 1, como en la app. Sin `lift`, no lo levanta.
  const draw = (points, { lift = true } = {}) => {
    const pad = $("#pad").getBoundingClientRect();
    const at = ([x, y]) => ({ pointerId: 7, bubbles: true, clientX: pad.left + x * pad.width, clientY: pad.top + y * pad.height });
    const send = (kind, point) => $("#pad").dispatchEvent(new page.PointerEvent(kind, at(point)));
    send("pointerdown", points[0]);
    for (const [i, end] of points.entries()) {
      const from = points[Math.max(0, i - 1)];
      for (let k = 1; k <= 8; k++) send("pointermove", from.map((v, axis) => v + ((end[axis] - v) * k) / 8));
    }
    if (lift) send("pointerup", points.at(-1));
  };
  // Quieto y contestado: la respuesta es de lo que está dibujado ahora.
  const answered = () => until(() => state.result && !state.dirty && !state.inFlight && state.timer === null, "la respuesta");
  // Pasa por todo lo que hay en la compu, y en cada parte llama a `look`.
  const walk = async (look) => {
    const shown = (one) => until(() => $(one).checkVisibility(), one);
    draw([[.3, .2], [.7, .2], [.45, .8]]);
    await answered();
    await shown("#confirm");
    look("¿acertó?");
    page.location.hash = "#examen";
    await shown("#exam-intro");
    look("antes");
    $("#exam-start").click();
    await shown("#exam-panel");
    look("turno");
    while (!$("#exam-done").checkVisibility()) {
      draw([[.3, .2], [.7, .2], [.45, .8]]);
      const turn = $("#exam-count").textContent;
      $("#exam-next").click();
      await until(() => $("#exam-done").checkVisibility() || $("#exam-count").textContent !== turn, "otro turno");
    }
    look("corrección");
    page.location.hash = "#tu-letra";
    await shown("#report-body");
    look("boletín");
  };
  if (ready && hash === "") await until(() => state.strokes.length === 2 && state.pointerId === null, "el ejemplo").then(answered);
  await page.document.fonts.ready;
  return { page, $, $$, state, draw, answered, walk, asked, until };
};
(async () => {
  for (;;) {
    const { code } = await (await fetch("/room/next")).json();
    let answer;
    try {
      answer = { value: await new (async () => {}).constructor("open", code)(open) };
    } catch (error) {
      answer = { error: String(error?.stack ?? error) };
    }
    await fetch("/room/answer", { method: "POST", body: JSON.stringify(answer) });
  }
})();
</script>"""

SEVEN = "[[.3, .2], [.7, .2], [.45, .8]]"
CORNER = "[[.76, .74], [.9, .74], [.82, .95]]"  # un 7 chiquito, abajo a la derecha


def find_browser() -> str | None:
    paths = [Path(folder) / one for folder in FOLDERS if folder for one in WINDOWS] + [Path(MAC)]
    found = [shutil.which(name) for name in PROGRAMS] + [str(p) for p in paths if p.is_file()]
    return next(filter(None, found), None)


@pytest.fixture(scope="module")
def ask(tmp_path_factory):
    """`ask(código)`: lo corre en la sala de pruebas y devuelve lo que contestó."""
    program = find_browser()
    if program is None:
        pytest.skip("no hay Chrome ni Edge para mirar la página")
    jobs: queue.Queue[str] = queue.Queue()
    answers: queue.Queue[dict] = queue.Queue()
    app = FastAPI(max_body_size=1_000_000)

    @app.get("/room")
    def room() -> HTMLResponse:
        return HTMLResponse(ROOM)

    @app.get("/room/next")
    def next_job() -> dict[str, str]:
        return {"code": jobs.get()}

    @app.post("/room/answer")
    async def answer(request: Request) -> Response:
        answers.put(json.loads(await request.body()))
        return Response()

    @app.get("/app")
    def page() -> HTMLResponse:
        # La página tal cual, más un aviso a la sala de pruebas antes de que arranque app.js.
        html = (STATIC / "index.html").read_text(encoding="utf-8")
        return HTMLResponse(
            html.replace("</head>", "<script>parent.prepare(window)</script></head>")
        )

    lens = Lens.load(SHIPPED)
    store = Store(tmp_path_factory.mktemp("base") / "p02.db")
    app.mount("/saving", create_app(lens, Config(exam_per_digit=1), store))
    app.mount("/raw", create_app(lens, Config(center_drawing=False)))
    app.mount("/", create_app(lens, Config()))
    server = uvicorn.Server(uvicorn.Config(app, port=0, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    deadline = time.monotonic() + 20
    while not server.started:
        assert thread.is_alive() and time.monotonic() < deadline, "no arrancó el servidor de prueba"
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    chrome = subprocess.Popen(
        [
            program,
            "--headless=new",
            "--hide-scrollbars",  # como en un celular: no ocupan ancho
            "--window-size=1960,1100",
            "--no-first-run",
            "--disable-gpu",
            f"--user-data-dir={tmp_path_factory.mktemp('chrome')}",
            *(["--no-sandbox"] if os.name == "posix" else []),
            f"http://127.0.0.1:{port}/room",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    def run(code: str):
        jobs.put(code)
        try:
            answer = answers.get(timeout=60)
        except queue.Empty:
            pytest.fail("el navegador no contestó en un minuto")
        assert "error" not in answer, answer["error"]
        return answer.get("value")

    yield run
    chrome.terminate()
    try:
        chrome.wait(timeout=10)
    except subprocess.TimeoutExpired:
        chrome.kill()
    jobs.put("")  # el pedido que quedó esperando
    server.should_exit = True
    thread.join(timeout=5)


# --- El ejemplo del principio -------------------------------------------------------------------
def test_the_page_opens_with_a_nine_that_draws_itself(ask):
    # Con el círculo la red dice 0; con el palo, 9. Es lo primero que ve alguien, sin tocar nada.
    seen = ask(
        """
        const { $, state, until } = await open({ calm: false, ready: false });
        const caption = $("#draw-caption").textContent;
        const loop = await until(() => state.strokes.length === 1 && state.result?.digit === 0 && $("#verdict-digit").textContent, "que lea un 0");
        const whole = await until(() => state.result?.digit === 9 && $("#verdict-digit").textContent, "que lea un 9");
        return { caption, loop, whole, hint: $("#pad-hint").hidden, sure: state.result.confidences[9] };
        """
    )
    assert seen.pop("sure") > 0.9
    assert seen == {"caption": "Un ejemplo", "loop": "0", "whole": "9", "hint": True}


def test_with_less_motion_the_example_is_already_there(ask):
    strokes = ask("return (await open({ calm: true })).state.strokes.map((one) => one.length);")
    assert strokes == [40, 22]


@pytest.mark.parametrize("calm", ["true", "false"], ids=["terminado", "a medio dibujar"])
def test_the_first_stroke_erases_the_example(ask, calm):
    # El lienzo es de la persona: apoya el dedo y el ejemplo se va, aunque se esté dibujando.
    seen = ask(
        f"""
        const {{ $, state, draw, answered, until }} = await open({{ calm: {calm}, ready: {calm} }});
        await until(() => state.strokes.length > 0, "que empiece el ejemplo");
        draw({SEVEN});
        await new Promise((done) => setTimeout(done, 900)); // de sobra para que el ejemplo siguiera
        await answered();
        return {{ strokes: state.strokes.length, digit: state.result.digit, caption: $("#draw-caption").textContent }};
        """
    )
    assert seen == {"strokes": 1, "digit": 7, "caption": "Tu dibujo"}


def test_the_example_is_never_saved(ask):
    # Con la base prendida, "¿Acertó?" pregunta por un dibujo de la persona, no por el ejemplo.
    seen = ask(
        f"""
        const {{ page, $, state, draw, answered, until, asked }} = await open({{ api: "/saving" }});
        const sample = {{ asks: !$("#confirm").hidden, sample: state.sample }};
        page.document.dispatchEvent(new page.KeyboardEvent("keydown", {{ key: "Enter", bubbles: true }}));
        await new Promise((done) => setTimeout(done, 200));
        const saved = asked.filter((one) => one.endsWith("/api/drawings")).length;
        draw({SEVEN});
        await answered();
        await until(() => !$("#confirm").hidden, "la pregunta");
        return {{ ...sample, saved, mine: state.sample }};
        """
    )
    assert seen == {"asks": False, "sample": True, "saved": 0, "mine": False}


# --- La lupa ------------------------------------------------------------------------------------
LENS = """
    // Dónde hay tinta en un lienzo: de 0 a 1, contra su propio tamaño.
    const inkOf = (canvas, inked) => {
      const { width, height } = canvas;
      const { data } = canvas.getContext("2d").getImageData(0, 0, width, height);
      let [left, top, right, bottom] = [1, 1, 0, 0];
      for (let y = 0; y < height; y++) for (let x = 0; x < width; x++) {
        if (!inked(data.slice(4 * (y * width + x), 4 * (y * width + x) + 4))) continue;
        [left, top] = [Math.min(left, x / width), Math.min(top, y / height)];
        [right, bottom] = [Math.max(right, (x + 1) / width), Math.max(bottom, (y + 1) / height)];
      }
      return [left, top, right, bottom];
    };
    // Un recuadro de la lupa, de 0 a 1 contra el lienzo que tiene atrás.
    const against = (rect, canvas) => {
      const [a, b] = [$(rect).getBoundingClientRect(), $(canvas).getBoundingClientRect()];
      return [(a.left - b.left) / b.width, (a.top - b.top) / b.height, (a.right - b.left) / b.width, (a.bottom - b.top) / b.height];
    };
"""


@pytest.mark.parametrize("digit", [SEVEN, CORNER], ids=["grande", "chiquito en una esquina"])
@pytest.mark.parametrize("width", [1440, 768, 390])
def test_the_lens_shows_what_is_cropped_and_where_it_ends(ask, width, digit):
    # Lo que decía un renglón: el dibujo se recorta, se achica y se centra. El recuadro tiene que ser
    # el de la tinta, y el otro, el de lo que ve la red.
    seen = ask(
        f"""
        const {{ page, $, draw, answered }} = await open({{ width: {width}, height: 900 }});
        draw({digit});
        await answered();
        """
        + LENS
        + """
        const ends = $("#lens-edges").getAttribute("d").match(/[\\d.]+/g).map(Number);
        return {
          ink: inkOf($("#pad"), ([, , , a]) => a > 40), crop: against("#lens-crop", "#pad"),
          grid: page.eval("inkOnGrid(state.result.image)"), fit: against("#lens-fit", "#seen"),
          edges: ends.length, events: page.getComputedStyle($("#lens")).pointerEvents,
        };
        """
    )
    # Con un poco de aire alrededor (un punto y medio de cada cien), y sin salirse del lienzo.
    for side, (ink, crop) in enumerate(zip(seen["ink"], seen["crop"], strict=True)):
        air = (ink - crop) if side < 2 else (crop - ink)
        assert -0.004 <= air <= 0.03, seen
    grid = [seen["grid"][name] / 28 for name in ("left", "top", "right", "bottom")]
    assert seen["fit"] == pytest.approx(grid, abs=0.004)
    assert seen["edges"] == 8 and seen["events"] == "none"  # y se dibuja a través de ella


def test_without_the_preparing_the_lens_takes_the_whole_canvas(ask):
    # Con el recorte apagado la red recibe el lienzo entero: la lupa no puede decir otra cosa.
    seen = ask(
        f"""
        const {{ page, $, draw, answered }} = await open({{ api: "/raw" }});
        draw({CORNER});
        await answered();
        """
        + LENS
        + 'return [against("#lens-crop", "#pad"), against("#lens-fit", "#seen")];'
    )
    for square in seen:
        assert square == pytest.approx([0, 0, 1, 1], abs=0.004)


@pytest.mark.parametrize("status", ["0", "422"], ids=["sin red", "rechazado"])
def test_the_lens_joins_nothing_when_there_is_no_answer(ask, status):
    # La grilla que quedó es la del dibujo anterior: unirla con el nuevo sería mentir.
    seen = ask(
        f"""
        const broken = {{ now: false }};
        const before = (page) => {{
          const real = page.fetch;
          page.fetch = (...all) => !broken.now ? real(...all) : {status}
            ? Promise.resolve(new page.Response("{{}}", {{ status: {status} }})) : Promise.reject(new page.TypeError("sin red"));
        }};
        const {{ $, state, draw, answered, until }} = await open({{ before }});
        draw({SEVEN});
        await answered();
        const parts = () => ["#lens-crop", "#lens-fit", "#lens-beam", "#lens-edges"].filter((one) => !$(one).hasAttribute("hidden"));
        const fine = parts().length;
        broken.now = true;
        draw({CORNER});
        await until(() => state.problem && !state.inFlight, "el cartel");
        return {{ fine, broken: parts() }};
        """
    )
    assert seen == {"fine": 4, "broken": ["#lens-crop"]}


def test_undo_takes_the_whole_example_away(ask):
    # Sacarle el palo dejaría un 0 con el título "Un ejemplo".
    seen = ask(
        """
        const { $, state } = await open({});
        $("#undo").click();
        return { strokes: state.strokes.length, caption: $("#draw-caption").textContent, hint: $("#pad-hint").hidden };
        """
    )
    assert seen == {"strokes": 0, "caption": "Tu dibujo", "hint": False}


def test_the_lens_follows_the_page_when_it_changes_size(ask):
    seen = ask(
        """
        const { page, $ } = await open({ width: 1440 });"""
        + LENS
        + """
        const before = [against("#lens-crop", "#pad"), against("#lens-fit", "#seen")];
        parent.document.querySelector("iframe").width = 390;
        await new Promise((done) => setTimeout(done, 400));
        return { before, after: [against("#lens-crop", "#pad"), against("#lens-fit", "#seen")] };
        """
    )
    for before, after in zip(seen["before"], seen["after"], strict=True):
        assert before == pytest.approx(after, abs=0.02)


def test_the_test_shows_nothing_of_the_network(ask):
    # Mientras dura el examen no se ve ni se le pregunta nada: tampoco por la lupa.
    seen = ask(
        f"""
        const {{ page, $, draw, answered, until, asked, state }} = await open({{ api: "/saving" }});
        draw({SEVEN}); // con la lupa y una respuesta en pantalla, se pasa al examen
        await answered();
        if (!$("#lens").checkVisibility()) throw new Error("la lupa no estaba");
        page.location.hash = "#examen";
        await until(() => state.view === "exam", "la pestaña del examen");
        $("#exam-start").click();
        await until(() => $("#exam-panel").checkVisibility(), "el primer turno");
        const before = asked.length;
        draw({SEVEN});
        await new Promise((done) => setTimeout(done, 500));
        return {{ asked: asked.slice(before), strokes: state.strokes.length, caption: $("#draw-caption").textContent,
          seen: ["#lens", "#seen", "#answer-panel", "#inside"].filter((one) => $(one).checkVisibility()) }};
        """
    )
    assert seen == {"asked": [], "strokes": 1, "caption": "Tu dibujo", "seen": []}


# --- Mientras el servidor de la demo despierta ----------------------------------------------------
ASLEEP = """
    // La demo publicada: la API está en otro lado, y al principio no contesta.
    const nap = { over: false, waits: [], done: 0 };
    const before = (page) => {
      page.document.querySelector('meta[name="digit-lens-api"]').content = page.location.origin;
      const real = page.fetch;
      page.fetch = (...all) => nap.over ? real(...all) : Promise.reject(new page.TypeError("dormido"));
      const later = page.setTimeout.bind(page); // los 5 segundos entre intentos, en un ratito
      page.setTimeout = (what, ms, ...rest) => later(what, ms > 1000 ? 60 : ms, ...rest);
      page.demoFrame = { wait: (box, kind) => { nap.waits.push([box.id, kind]); return { done: () => nap.done++, fail: () => {} }; } };
    };
"""


def test_while_the_server_wakes_up_the_page_is_alive(ask):
    # La grabación va en el lugar de la respuesta, y el ejemplo se dibuja igual. Al despertar, lo
    # dibuja de nuevo: ahora con la red contestando.
    seen = ask(
        ASLEEP
        + """
        const { $, state, until, answered } = await open({ before, calm: false, ready: false });
        await until(() => state.strokes.length === 2 && state.strokes[1].length === 22, "el ejemplo");
        const asleep = { waits: nap.waits, inside: $("#inside").checkVisibility(), box: $("#waiting").checkVisibility(),
          empty: ["#seen", "#lens"].filter((one) => $(one).checkVisibility()) };
        nap.over = true;
        await until(() => state.strokes.length === 1, "el ejemplo, de nuevo");
        await until(() => state.result?.digit === 9, "que lea el 9");
        return { ...asleep, after: [$("#inside").checkVisibility(), $("#lens").checkVisibility()], done: nap.done };
        """
    )
    assert seen == {
        "waits": [["waiting", "server"]],
        "inside": False,
        "box": True,
        "empty": [],
        "after": [True, True],
        "done": 1,
    }


def test_what_was_drawn_while_it_slept_is_read_when_it_wakes(ask):
    seen = ask(
        ASLEEP
        + f"""
        const {{ state, draw, until, answered }} = await open({{ before, ready: false }});
        await until(() => nap.waits.length, "la espera");
        draw({SEVEN});
        nap.over = true;
        await until(() => state.result, "la respuesta");
        await new Promise((done) => setTimeout(done, 400));
        return {{ digit: state.result.digit, strokes: state.strokes.length, sample: state.sample }};
        """
    )
    assert seen == {"digit": 7, "strokes": 1, "sample": False}


# --- La sala y la hoja, en cada pantalla ----------------------------------------------------------
SIZES = [(320, 640), (390, 664), (390, 844), (768, 1024), (1024, 700), (1366, 650), (1920, 1000)]

FITS = """
    const root = page.document.documentElement;
    const shown = (one) => one.checkVisibility() && !one.closest(".hidden, svg");
    const wide = $$("body *").filter(shown).filter((one) => { const box = one.getBoundingClientRect(); return box.width && box.right > width + 0.5; })
      .map((one) => one.className || one.id || one.tagName);
    const cut = $$("button, a, h1, h2, h3, p, td, th").filter(shown).filter((one) => one.scrollWidth > one.clientWidth + 1 && one.clientWidth > 1 && page.getComputedStyle(one).display !== "inline")
      .map((one) => one.textContent.trim());
    const small = $$("button, a.button, .tabs a").filter(shown).filter((one) => one.offsetHeight < 32).map((one) => one.textContent);
    const problems = { extra: Math.max(0, root.scrollWidth - width), wide, cut, small };
"""
FINE = {"extra": 0, "wide": [], "cut": [], "small": []}


@pytest.mark.parametrize("lang", ["en", "es"])
def test_every_screen_fits(ask, lang):
    seen = ask(
        f"""
        const seen = [];
        for (const [width, height] of {json.dumps(SIZES)}) for (const framed of [true, false]) {{
          const {{ page, $, $$ }} = await open({{ width, height, lang: "{lang}", framed }});
          {FITS}
          seen.push({{ at: [width, height, framed], problems }});
        }}
        return seen;
        """
    )
    assert len(seen) == 14
    for one in seen:
        assert one["problems"] == FINE, one


@pytest.mark.parametrize("width", [320, 390, 768, 1440])
def test_the_test_and_the_report_fit_too(ask, width):
    # Solo están en la compu, pero se abren igual desde un celular en la misma red.
    seen = ask(
        f"""
        const width = {width};
        const {{ page, $, $$, walk }} = await open({{ width, height: 800, api: "/saving" }});
        const seen = {{}};
        await walk((name) => {{ {FITS} seen[name] = problems; }});
        return seen;
        """
    )
    assert seen == dict.fromkeys(["¿acertó?", "antes", "turno", "corrección", "boletín"], FINE)


@pytest.mark.parametrize(
    ("width", "height"),
    [(360, 640), (375, 667), (390, 664), (390, 740), (390, 844), (1366, 650), (1440, 900)],
)
def test_the_drawing_and_the_answer_are_seen_together(ask, width, height):
    # Con la barra del portfolio: dibujar y ver qué lee, sin bajar la página.
    seen = ask(
        f"""
        const {{ $ }} = await open({{ width: {width}, height: {height}, framed: true }});
        return ["#pad", "#seen", "#verdict-text"].map((one) => $(one).getBoundingClientRect().bottom);
        """
    )
    assert max(seen) <= height, seen


@pytest.mark.parametrize("width", [1440, 768, 390])
def test_everything_rests_on_the_squares_of_the_sheet(ask, width):
    # El lienzo empieza y termina en una línea de la hoja; una barra llena mide 10 cuadraditos.
    seen = ask(
        f"""
        const {{ page, $, $$ }} = await open({{ width: {width} }});
        const sheet = $("#bench").getBoundingClientRect();
        const across = {{ 1440: 49, 768: 33, 390: 18 }}[{width}];
        const square = sheet.width / across;
        const squares = (px) => px / square;
        const pad = $("#pad-box").getBoundingClientRect();
        return {{ square, pad: [pad.left - sheet.left, pad.width].map(squares), bar: squares($(".bar-track").getBoundingClientRect().width),
          maps: [".tiles-28 .tile", ".tiles-14 .tile"].map((one) => squares($(one).lastElementChild.getBoundingClientRect().width)) }};
        """
    )
    assert seen["square"] == int(seen["square"])  # en píxeles enteros: líneas nítidas
    for squares in seen["pad"]:
        assert squares == pytest.approx(round(squares), abs=0.01)
    assert seen["bar"] == pytest.approx(10, abs=0.01)
    if width == 1440:  # a escala: 28 × 28 al doble que 14 × 14
        assert seen["maps"] == pytest.approx([4, 2], abs=0.01)


CONTRAST = """
    const paint = Object.assign(page.document.createElement("canvas"), { width: 1, height: 1 }).getContext("2d", { willReadFrequently: true });
    // El color que llega a la pantalla: `color` pintado arriba de `back`.
    const over = (color, back, opacity = 1) => {
      for (const [one, alpha] of [[back, 1], [color, opacity]]) {
        paint.globalAlpha = alpha;
        paint.fillStyle = one;
        paint.fillRect(0, 0, 1, 1);
      }
      const [r, g, b] = paint.getImageData(0, 0, 1, 1).data;
      return `rgb(${r} ${g} ${b})`;
    };
    const light = (color) => color.match(/[\\d.]+/g).map((v) => (v /= 255) <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4)
      .reduce((sum, v, i) => sum + v * [0.2126, 0.7152, 0.0722][i], 0);
    const behind = (node) => node ? over(page.getComputedStyle(node).backgroundColor, behind(node.parentElement)) : "rgb(255 255 255)";
    const contrasts = () => {
      const seen = [];
      const walker = page.document.createTreeWalker(page.document.body, 4);
      for (let text; (text = walker.nextNode()); ) {
        const node = text.parentElement;
        if (!text.data.trim() || !node.checkVisibility() || node.closest("script, .hidden, :disabled")) continue;
        const look = page.getComputedStyle(node);
        const back = behind(node);
        const [a, b] = [light(over(look.color, back, Number(look.opacity))), light(back)];
        seen.push([(Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05), text.data.trim().slice(0, 40), node.className]);
      }
      return seen;
    };
"""


def test_every_text_can_be_read(ask):
    # Contraste de cada texto con el fondo que tiene atrás: 4,5 como mínimo (nivel AA), en la sala,
    # en la hoja y en las pestañas del examen y del boletín.
    seen = ask(
        f"""
        const {{ page, walk }} = await open({{ api: "/saving" }});
        {CONTRAST}
        const seen = [];
        await walk(() => seen.push(...contrasts()));
        return seen;
        """
    )
    assert len(seen) > 150
    classes = {name for *_, kind in seen for name in (kind or "").split()}
    assert {"note", "bar-label", "asked", "said", "lead-more", "verdict-digit"} <= classes
    assert [one for one in seen if one[0] < 4.5] == []


def test_the_keyboard_focus_can_be_seen(ask):
    # El contorno va por afuera del botón: tiene que verse contra lo que hay atrás.
    seen = ask(
        f"""
        const {{ page, $, $$, walk }} = await open({{ api: "/saving" }});
        {CONTRAST}
        const seen = [];
        const look = () => {{
          for (const one of $$("button, a, summary").filter((one) => one.checkVisibility() && !one.disabled)) {{
            one.focus({{ focusVisible: true, preventScroll: true }});
            const outline = page.getComputedStyle(one);
            const back = behind(one.parentElement);
            const [a, b] = [light(over(outline.outlineColor, back)), light(back)];
            const seenAs = outline.outlineStyle === "none" ? 0 : (Math.max(a, b) + 0.05) / (Math.min(a, b) + 0.05);
            seen.push([seenAs, one.textContent.trim()]);
          }}
          page.document.activeElement.blur();
        }};
        await walk(look);
        return seen;
        """
    )
    assert len(seen) > 40
    assert [one for one in seen if one[0] < 3] == []


def test_with_the_frame_nothing_is_said_twice(ask):
    seen = ask(
        """
        const looks = {};
        for (const framed of [true, false]) {
          const { page, $ } = await open({ framed });
          looks[framed] = { bar: $(".masthead").checkVisibility(), letter: page.getComputedStyle(page.document.body).fontFamily.split(",")[0] };
        }
        return looks;
        """
    )
    # Sola, la página dice de quién es, cambia el idioma y trae su letra. Con la barra, usa la de ella.
    assert seen["false"] == {"bar": True, "letter": "Archivo"}
    assert seen["true"] == {"bar": False, "letter": '"Archivo Frame"'}


def test_the_page_changes_language_whole(ask):
    seen = ask(
        """
        const { page, $ } = await open({ lang: "en" });
        const say = () => [page.document.documentElement.lang, $("h1").textContent, $("#draw-caption").textContent, $("#inside-title").textContent, $("#more").href];
        const english = say();
        page.dispatchEvent(new page.CustomEvent("demo:lang", { detail: "es" }));
        return { english, spanish: say() };
        """
    )
    home = "https://lucas-arce6.github.io/"
    assert seen["english"] == [
        "en",
        "Draw a digit",
        "An example",
        "What lights up inside",
        home,
    ]
    assert seen["spanish"] == [
        "es",
        "Dibujá un número",
        "Un ejemplo",
        "Lo que se enciende adentro",
        f"{home}es/",
    ]


# --- Lo que se ve leyendo los estilos --------------------------------------------------------------
CSS = (STATIC / "styles.css").read_text(encoding="utf-8")


def test_nothing_moves_alone_for_who_asked_for_less_motion():
    calm, moving = CSS.split("@media (prefers-reduced-motion: no-preference)")
    assert "animation" not in calm and "transition: width" not in calm
    assert "transition: width" in moving


def test_the_browser_paints_its_edges_like_the_room():
    room = re.search(r"--room: (#\w{6});", CSS).group(1)
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert f'<meta name="theme-color" content="{room}">' in page


def test_the_letters_travel_with_the_page():
    # Nada se le pide a otro sitio, y cada letra va con su licencia al lado.
    fonts = re.findall(r'url\("([^"]+)"\)', CSS)
    assert len(fonts) == 2
    for font, name in zip(fonts, ["Recursive", "Archivo"], strict=True):
        path = STATIC / font
        assert path.is_file() and path.stat().st_size < 120_000
        assert (path.parent / f"{name}-OFL.txt").is_file()
