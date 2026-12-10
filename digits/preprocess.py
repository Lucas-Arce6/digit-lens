"""Preparar el dibujo: de los trazos del navegador a una imagen como las de MNIST.

La red aprendió con números escritos de una forma muy precisa: tinta clara sobre fondo oscuro,
el número achicado hasta que entre en un cuadrado de 20×20 sin deformarse, y pegado en una
imagen de 28×28 con su "centro de peso" en el medio (así se armó MNIST). Si le mostramos otra
cosa (un número chiquito en una esquina, o uno enorme que se sale), es como darle el examen en
otro idioma: lo sabe, pero no lo reconoce.

La analogía: una fotocopiadora con zoom automático. Recorta el número, lo agranda o achica
hasta que entre justo en el cuadrado de 20×20, y lo pone en el medio de la hoja. Así dibujar
chico, grande o en una esquina da lo mismo.

Dos detalles que la hacen andar bien:
- **El grosor del trazo va con el tamaño del número** (`pen_ratio`). Si se usara el grosor de la
  birome de la pantalla, un número dibujado chico quedaría, al agrandarlo, hecho un borrón.
  Por eso el navegador manda los trazos (las coordenadas) y acá se redibujan con una birome
  proporcional al número: en MNIST, el trazo mide más o menos 0,15 del alto del número.
- **Cada cuadradito es "cuánta tinta cayó adentro".** El número se redibuja 4 veces más grande
  que el destino y se achica promediando cada bloque de 4×4: donde el trazo pasa justo por el
  borde de un cuadradito, queda gris. Por eso los números de MNIST tienen los bordes suaves.
"""

from collections.abc import Sequence

import numpy as np
from PIL import Image, ImageDraw

from digits.config import Config

SIDE = 28  # el lado de las imágenes de MNIST
BOX = 20  # el número entra en un cuadrado de 20×20 adentro de las 28×28
SUPERSAMPLE = 4  # se redibuja 4 veces más grande y se achica promediando: bordes suaves
MIDDLE = (SIDE - 1) / 2  # el centro de la imagen, en números de fila y columna (13,5)

Strokes = Sequence[Sequence[Sequence[float]]]  # trazos → puntos → (x, y)


class EmptyDrawing(ValueError):
    """El dibujo no tiene tinta: no hay nada que adivinar."""


def prepare_strokes(strokes: Strokes, width: int, height: int, cfg: Config) -> np.ndarray:
    """Los trazos del lienzo (`width` × `height` píxeles) → imagen de 28×28 como las de MNIST.

    Devuelve bytes (uint8) de 0 a 255: 255 = tinta plena, 0 = fondo. Con
    `cfg.center_drawing=False` se saltea el preparado: el lienzo entero se achica a 28×28 tal
    cual (para ver qué pasa sin él). Sin ningún punto, o (sin el preparado) sin tinta adentro
    del lienzo: `EmptyDrawing`.
    """
    points = np.array([point for stroke in strokes for point in stroke], dtype=float)
    if len(points) == 0:
        raise EmptyDrawing("el dibujo está vacío")
    pen = cfg.pen_ratio * BOX * SUPERSAMPLE  # grosor del trazo en la imagen grande

    if not cfg.center_drawing:
        # El lienzo entero se achica: su lado largo pasa a medir 28 cuadraditos. La birome es la
        # de un número que ocupa lo mismo que en MNIST (20 de 28): uno chico queda chico y fino.
        size = SIDE * SUPERSAMPLE
        scale = size / max(width, height)
        offset = ((size - width * scale) / 2, (size - height * scale) / 2)
        big = _draw(strokes, scale, offset, (size, size), pen)
        image = np.asarray(Image.fromarray(big).resize((SIDE, SIDE), Image.Resampling.BOX))
        if not image.any():  # todo cayó afuera del lienzo: la red no vería nada
            raise EmptyDrawing("no hay tinta adentro del lienzo")
        return image

    # El número (sin el lienzo vacío alrededor) se redibuja con su lado largo en 80 píxeles
    # (20 × 4) y un margen del grosor del trazo, para que las puntas redondeadas no se corten.
    low, high = points.min(axis=0), points.max(axis=0)
    extent = max(float((high - low).max()), 1.0)  # un toque mide 0: se lo trata como 1 píxel
    scale = BOX * SUPERSAMPLE / extent
    span = (high - low) * scale
    size = (int(np.ceil(span[0] + 2 * pen)) + 1, int(np.ceil(span[1] + 2 * pen)) + 1)
    offset = (pen - low[0] * scale, pen - low[1] * scale)
    return prepare_image(_draw(strokes, scale, offset, size, pen))


def prepare_image(ink: np.ndarray) -> np.ndarray:
    """Cualquier imagen de tinta clara sobre fondo oscuro (uint8) → 28×28 como las de MNIST.

    Recorta la tinta, la achica (o agranda) hasta que su lado largo mida 20 sin deformarla y la
    pega en 28×28 con su centro de peso en el medio. Sin tinta: `EmptyDrawing`.
    """
    rows = np.flatnonzero(ink.any(axis=1))
    cols = np.flatnonzero(ink.any(axis=0))
    if rows.size == 0:
        raise EmptyDrawing("la imagen no tiene tinta")
    crop = ink[rows[0] : rows[-1] + 1, cols[0] : cols[-1] + 1]
    height, width = crop.shape
    scale = BOX / max(height, width)
    new_size = (max(1, round(width * scale)), max(1, round(height * scale)))
    # Para achicar, el promedio de cada bloque (BOX); para agrandar, mezclar los vecinos.
    method = Image.Resampling.BOX if scale < 1 else Image.Resampling.BILINEAR
    small = np.asarray(Image.fromarray(crop).resize(new_size, method))
    return center_by_mass(small)


def center_by_mass(small: np.ndarray) -> np.ndarray:
    """Pega `small` (como mucho 28×28) en una imagen de 28×28 con su centro de peso en el medio.

    El centro de peso es donde se equilibraría el número si fuera de cartón: un 7 tiene más
    tinta arriba, así que queda un poco más abajo que si se centrara la caja. Si el centro de
    peso está muy corrido, se lo acerca al medio lo más posible sin que la tinta se salga.
    """
    height, width = small.shape
    mass = small.astype(float)
    total = mass.sum()
    if total > 0:
        row = (mass.sum(axis=1) * np.arange(height)).sum() / total
        col = (mass.sum(axis=0) * np.arange(width)).sum() / total
    else:  # tinta tan tenue que al achicarse se fue: se centra la caja
        row, col = (height - 1) / 2, (width - 1) / 2
    top = int(np.clip(np.floor(MIDDLE - row + 0.5), 0, SIDE - height))
    left = int(np.clip(np.floor(MIDDLE - col + 0.5), 0, SIDE - width))
    image = np.zeros((SIDE, SIDE), dtype=np.uint8)
    image[top : top + height, left : left + width] = small
    return image


def _draw(
    strokes: Strokes,
    scale: float,
    offset: tuple[float, float],
    size: tuple[int, int],
    pen: float,
) -> np.ndarray:
    """Redibuja los trazos en una imagen negra de `size` (ancho, alto), con tinta blanca.

    Cada punto pasa a `punto × scale + offset`. Las líneas van con puntas y codos redondos (un
    círculo en cada punto), como una birome: así un toque también deja su puntito.
    """
    image = Image.new("L", size, 0)
    draw = ImageDraw.Draw(image)
    radius = pen / 2
    for stroke in strokes:
        points = [(x * scale + offset[0], y * scale + offset[1]) for x, y in stroke]
        if len(points) > 1:
            draw.line(points, fill=255, width=max(1, round(pen)), joint="curve")
        for x, y in points:
            draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
    return np.asarray(image)
