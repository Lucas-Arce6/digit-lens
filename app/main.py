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

Las imágenes viajan como bytes de 0 a 255 en base64 (texto que lleva bytes): las 48 lupitas son
18.816 números, unos 25 KB así contra unos 65 KB como lista de números.
"""

import base64
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from digits.config import Config
from digits.lens import Lens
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
    parameters: int
    test_acc: float | None
    shifted_acc: float | None
    layers: list[LayerInfo]
    kernels: list[list[list[float]]]  # qué busca cada lupita de la capa 1: 3×3, de -1 a 1
    center_drawing: bool
    pen_ratio: float


def to_base64(array: np.ndarray) -> str:
    """Bytes de 0 a 255 → texto base64 (así viajan en JSON sin hacerse una lista enorme)."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=np.uint8).tobytes()).decode("ascii")


def create_app(lens: Lens, cfg: Config) -> FastAPI:
    """Arma la app con una red ya cargada y las perillas de `cfg`."""
    app = FastAPI(
        title="digit-lens",
        summary="Draw a digit and see what a convolutional neural network sees.",
    )
    info = ModelInfo(
        **lens.describe(),
        kernels=lens.kernels().tolist(),
        center_drawing=cfg.center_drawing,
        pen_ratio=cfg.pen_ratio,
    )
    layer_infos = [layer.model_dump() for layer in info.layers]

    @app.get("/api/model")
    def model_info() -> ModelInfo:
        return info

    # Con "def" (no "async def"), FastAPI corre cada predicción en un hilo aparte: mientras la
    # red piensa, el mostrador sigue atendiendo.
    @app.post("/api/predict")
    def predict(drawing: Drawing) -> Prediction:
        try:
            image = prepare_strokes(drawing.strokes, drawing.width, drawing.height, cfg)
        except EmptyDrawing:
            raise HTTPException(status_code=422, detail="empty drawing") from None
        look = lens.look(image)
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

    # La página va al final: lo que no es /api ni /docs, lo busca en static/ (index.html en /).
    app.mount("/", StaticFiles(directory=STATIC, html=True), name="page")
    return app
