"""La app con FastAPI: la página para dibujar y la API que la red contesta.

FastAPI es el mostrador de un negocio: recibe pedidos por HTTP, revisa que vengan bien escritos
(si no, contesta 422 "pedido mal hecho" antes de molestar a nadie) y se los pasa a quien sabe
hacer el trabajo. Acá el trabajo lo hacen dos piezas en Python, que no saben nada de HTTP:
`prepare_strokes` (preparar el dibujo como los de MNIST) y `Lens` (la red con su lupa).

- `GET /`: la página (`static/`).
- `GET /api/model`: la ficha de la red (acierto, lupitas por capa, qué busca cada lupita).
- `POST /api/predict`: recibe los trazos y devuelve el número, las 10 confianzas, la grilla de
  28×28 que vio la red y dónde se encendió cada lupita.
- `GET /docs`: la documentación que arma FastAPI sola (se puede probar la API desde ahí).

Etapa 6, la demo online: la página puede vivir en otro sitio (GitHub Pages) y hablarle a esta
API desde allá. El navegador solo lo permite si la API lo dice (CORS): `allow_origins` es la
lista de páginas que pueden. Es el portero con la lista de invitados: el que no está, no pasa.

Etapa 5, solo si la app tiene una base (`Store`) donde guardar:
- `POST /api/drawings`: guarda un dibujo del modo libre con la respuesta correcta.
- `POST /api/exams`, `GET /api/exams/{id}` y `POST /api/exams/{id}/answers`: el modo examen.
  Mientras dura, la API no dice qué leyó la red; la corrección llega con el último dibujo.
- `GET /api/report`: el boletín "tu letra contra MNIST", con las consultas SQL que lo arman.

Las imágenes viajan como bytes de 0 a 255 en base64 (texto que lleva bytes): las 48 lupitas son
18.816 números, unos 25 KB así contra unos 65 KB como lista de números.
"""

import base64
from collections.abc import Sequence
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi import Path as InPath
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from digits.config import Config
from digits.db import REPORT_SQL, Exam, ExamConflict, Setup, Store, UnknownExam, exam_plan
from digits.lens import Lens, Look
from digits.preprocess import EmptyDrawing, prepare_strokes

STATIC = Path(__file__).resolve().parent / "static"
MAX_CANVAS = 4096  # lado máximo del lienzo, en píxeles
MAX_STROKES = 200
# Un número dibujado con el mouse son unos cientos de puntos: 5.000 es de sobra, y frena a quien
# mande millones para colgar el servidor.
MAX_POINTS = 5000
# Un trazo puede salirse del lienzo (el navegador lo sigue igual), pero no a cualquier distancia:
# con números como 1e308, las cuentas del preparado se desbordan.
MAX_COORDINATE = 100_000
# El pedido más pesado que se lee, en bytes: el dibujo más largo con todos los decimales entra
# holgado. Los topes de arriba se revisan con el pedido ya leído; este lo frena en la puerta.
POINT_BYTES = 64  # lo que más ocupa un punto en JSON, con sus corchetes y comas
MAX_BODY = POINT_BYTES * MAX_POINTS + 1024

# NaN, infinito o una coordenada a kilómetros del lienzo: pedido mal hecho.
Coordinate = Annotated[float, Field(allow_inf_nan=False, ge=-MAX_COORDINATE, le=MAX_COORDINATE)]
# El tope de puntos va también trazo por trazo: así un trazo de millones de puntos se rechaza
# apenas pasa los 5.000, sin revisarlos todos.
Stroke = Annotated[list[tuple[Coordinate, Coordinate]], Field(max_length=MAX_POINTS)]


class Drawing(BaseModel):
    """Lo que manda la página: el tamaño del lienzo y los trazos (cada uno, una lista de puntos)."""

    width: int = Field(ge=1, le=MAX_CANVAS, examples=[280])
    height: int = Field(ge=1, le=MAX_CANVAS, examples=[280])
    strokes: list[Stroke] = Field(
        max_length=MAX_STROKES, examples=[[[[60, 50], [220, 50], [120, 250]]]]
    )

    @field_validator("strokes")
    @classmethod
    def not_too_many_points(cls, strokes):
        total = sum(len(stroke) for stroke in strokes)
        if total > MAX_POINTS:
            raise ValueError(f"too many points: {total} (max {MAX_POINTS})")
        return strokes


class LayerInfo(BaseModel):
    name: str  # conv1 o conv2
    channels: int  # cuántas lupitas
    side: int  # lado de cada mapa: 28 en la primera capa, 14 en la segunda


class Layer(LayerInfo):
    data: str  # base64 de channels × side × side bytes, lupita por lupita, fila por fila


class Prediction(BaseModel):
    digit: int
    confidences: list[float]  # 10, suman 1
    image: str  # base64 de 28 × 28 bytes: lo que vio la red (255 = tinta)
    layers: list[Layer]


class ModelInfo(BaseModel):
    model: str
    version: str  # la huella del archivo de la red: con ella se guarda cada dibujo
    parameters: int
    test_acc: float | None
    shifted_acc: float | None
    test_acc_by_digit: list[float] | None  # el acierto de cada número en MNIST
    layers: list[LayerInfo]
    kernels: list[list[list[float]]]  # qué busca cada lupita de la capa 1: 3×3, de -1 a 1
    center_drawing: bool
    pen_ratio: float
    saving: bool  # ¿hay una base donde guardar? (la demo online no guarda)
    exam_per_digit: int


# --- Etapa 5: guardar ---------------------------------------------------------------------------
Digit = Annotated[int, Field(ge=0, le=9)]
# El número de un examen, en la dirección (/api/exams/7). SQLite no guarda enteros más grandes que
# 2^63 - 1: uno más grande es un pedido mal hecho (422), y no un error del servidor (500).
ExamId = Annotated[int, InPath(ge=1, le=2**63 - 1)]


class SaveDrawing(BaseModel):
    """Un dibujo del modo libre con la respuesta correcta: "acertó" o "no, era el 3"."""

    truth: Digit
    drawing: Drawing


class Saved(BaseModel):
    id: int
    digit: int  # lo que dijo la red
    count: int  # dibujos guardados en total


class ExamAnswer(BaseModel):
    """El dibujo de un turno del examen. `position` es el turno que estaba mirando la página."""

    position: int = Field(ge=0)
    drawing: Drawing


class ExamTurn(BaseModel):
    asked: int  # el número que pidió la página
    said: int  # el que leyó la red


class ExamState(BaseModel):
    id: int
    size: int  # cuántos dibujos tiene
    answered: int  # cuántos ya están dibujados
    asked: int | None  # el número que toca dibujar ahora
    done: bool
    results: list[ExamTurn] | None  # la corrección: solo cuando terminó


class SetupInfo(BaseModel):
    model: str
    center_drawing: bool
    pen_ratio: float


class Mnist(BaseModel):
    acc: float | None
    by_digit: list[float] | None


class DigitScore(BaseModel):
    digit: int
    total: int
    correct: int


class Confusion(BaseModel):
    truth: int
    predicted: int
    times: int


class Mistake(BaseModel):
    id: int
    truth: int
    predicted: int
    confidence: float
    image: str  # base64 de 28 × 28 bytes


class ExamScore(BaseModel):
    id: int
    started_at: str
    total: int
    correct: int
    planned: int


class FreeScore(BaseModel):
    total: int
    correct: int


class Report(BaseModel):
    setup: SetupInfo
    mnist: Mnist
    total: int
    correct: int
    by_digit: list[DigitScore]
    confusions: list[Confusion]
    mistakes: list[Mistake]
    exams: list[ExamScore]
    free: FreeScore
    sql: dict[str, str]  # las consultas que arman cada parte, tal cual


def to_base64(array: np.ndarray) -> str:
    """Bytes de 0 a 255 → texto base64 (así viajan en JSON sin hacerse una lista enorme)."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).decode("ascii")


def create_app(
    lens: Lens,
    cfg: Config,
    store: Store | None = None,
    allow_origins: Sequence[str] = (),
) -> FastAPI:
    """Arma la app con una red ya cargada y las perillas de `cfg`.

    Con `store` (la base), suma las rutas para guardar dibujos, el examen y el boletín. Sin
    base, es la app de la etapa 4 tal cual: no guarda nada. `allow_origins`: las páginas de
    otros sitios que pueden usar la API (la de GitHub Pages, en la demo online).
    """
    app = FastAPI(
        title="digit-lens",
        summary="Draw a digit and see what a convolutional neural network sees.",
        # Lo que pesa más se rechaza sin leerlo (413): si no, un solo pedido llenaría la memoria.
        max_body_size=MAX_BODY,
    )
    if allow_origins:
        # Solo lo que usa la página: leer (GET), mandar dibujos (POST) en JSON. Sin cookies.
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(allow_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["Content-Type"],
        )
    info = ModelInfo(
        **lens.describe(),
        kernels=lens.kernels().tolist(),
        center_drawing=cfg.center_drawing,
        pen_ratio=cfg.pen_ratio,
        saving=store is not None,
        exam_per_digit=cfg.exam_per_digit,
    )
    layer_infos = [layer.model_dump() for layer in info.layers]

    def look_at(drawing: Drawing) -> Look:
        """Prepara el dibujo y se lo muestra a la red. Vacío: 422, "empty drawing"."""
        try:
            image = prepare_strokes(drawing.strokes, drawing.width, drawing.height, cfg)
        except EmptyDrawing:
            raise HTTPException(status_code=422, detail="empty drawing") from None
        return lens.look(image)

    @app.get("/api/model")
    def model_info() -> ModelInfo:
        return info

    # Con "def" (no "async def"), FastAPI corre cada predicción en un hilo aparte: mientras la
    # red piensa, el mostrador sigue atendiendo.
    @app.post("/api/predict")
    def predict(drawing: Drawing) -> Prediction:
        look = look_at(drawing)
        layers = [
            Layer(**layer, data=to_base64(maps))
            for layer, maps in zip(layer_infos, look.maps, strict=True)
        ]
        return Prediction(
            digit=look.digit,
            confidences=look.confidences.tolist(),
            image=to_base64(look.image),
            layers=layers,
        )

    if store is not None:
        _add_saving_routes(app, lens, cfg, store, look_at)

    # La página va al final: lo que no es /api ni /docs, lo busca en static/ (index.html en /).
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="page")
    return app


def _add_saving_routes(app: FastAPI, lens: Lens, cfg: Config, store: Store, look_at) -> None:
    """Las rutas de la etapa 5: guardar, el examen y el boletín. Solo hablan con `store`."""
    # Cada dibujo se guarda con la red y las perillas que lo corrigieron.
    setup = Setup(model=lens.version, center_drawing=cfg.center_drawing, pen_ratio=cfg.pen_ratio)

    def exam_state(exam: Exam) -> ExamState:
        results = None
        if exam.done:  # la corrección, recién al final
            results = [ExamTurn(asked=a, said=s) for a, s in store.exam_results(exam.id)]
        return ExamState(
            id=exam.id,
            size=len(exam.plan),
            answered=exam.answered,
            asked=exam.asked,
            done=exam.done,
            results=results,
        )

    def find_exam(exam_id: int) -> Exam:
        try:
            return store.exam(exam_id)
        except UnknownExam as error:
            raise HTTPException(status_code=404, detail=str(error)) from None

    @app.post("/api/drawings")
    def save_drawing(body: SaveDrawing) -> Saved:
        look = look_at(body.drawing)
        drawing_id = store.save_drawing(
            truth=body.truth,
            predicted=look.digit,
            confidence=float(look.confidences[look.digit]),
            image=look.image,
            strokes=body.drawing.model_dump_json(),
            setup=setup,
        )
        return Saved(id=drawing_id, digit=look.digit, count=store.count())

    @app.post("/api/exams")
    def start_exam() -> ExamState:
        # Un orden nuevo en cada examen, repetible: la semilla y cuántos exámenes hubo antes.
        rng = np.random.default_rng([cfg.seed, store.exams_started()])
        return exam_state(store.start_exam(exam_plan(cfg.exam_per_digit, rng)))

    @app.get("/api/exams/{exam_id}")
    def get_exam(exam_id: ExamId) -> ExamState:
        return exam_state(find_exam(exam_id))

    @app.post("/api/exams/{exam_id}/answers")
    def answer_exam(exam_id: ExamId, body: ExamAnswer) -> ExamState:
        find_exam(exam_id)  # 404 antes de hacer pensar a la red
        look = look_at(body.drawing)
        try:
            exam = store.answer_exam(
                exam_id,
                body.position,
                predicted=look.digit,
                confidence=float(look.confidences[look.digit]),
                image=look.image,
                strokes=body.drawing.model_dump_json(),
                setup=setup,
            )
        except ExamConflict as error:
            raise HTTPException(status_code=409, detail=str(error)) from None
        return exam_state(exam)

    @app.get("/api/report")
    def get_report() -> Report:
        result = store.report(setup)
        return Report(
            setup=SetupInfo(**asdict(setup)),
            mnist=Mnist(acc=lens.test_acc, by_digit=lens.test_acc_by_digit),
            total=result.total,
            correct=result.correct,
            by_digit=[DigitScore(**asdict(score)) for score in result.by_digit],
            confusions=[Confusion(**asdict(confusion)) for confusion in result.confusions],
            mistakes=[
                # La grilla viaja como las de /api/predict: 784 bytes en base64.
                Mistake(**{**asdict(mistake), "image": base64.b64encode(mistake.image).decode()})
                for mistake in result.mistakes
            ],
            exams=[ExamScore(**asdict(exam)) for exam in result.exams],
            free=FreeScore(total=result.free_total, correct=result.free_correct),
            sql=REPORT_SQL,
        )
