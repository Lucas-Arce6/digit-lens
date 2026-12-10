"""Tests de preparar el dibujo: de los trazos del navegador a una imagen como las de MNIST."""

import numpy as np
import pytest
from PIL import Image

from digits.config import Config
from digits.preprocess import (
    BOX,
    SIDE,
    EmptyDrawing,
    center_by_mass,
    prepare_image,
    prepare_strokes,
)

CANVAS = 280  # el lienzo de la página, en píxeles


def ell(x: float, y: float, size: float) -> list[list[tuple[float, float]]]:
    """Una "L" de `size` píxeles de alto con la esquina de arriba en (x, y): un solo trazo."""
    return [[(x, y), (x, y + size), (x + 0.6 * size, y + size)]]


def ink_box(image: np.ndarray) -> tuple[int, int, int, int]:
    """Primera y última fila y columna con tinta."""
    rows = np.flatnonzero(image.any(axis=1))
    cols = np.flatnonzero(image.any(axis=0))
    return rows[0], rows[-1], cols[0], cols[-1]


def center_of_mass(image: np.ndarray) -> tuple[float, float]:
    mass = image.astype(float)
    total = mass.sum()
    rows, cols = np.indices(image.shape)
    return (rows * mass).sum() / total, (cols * mass).sum() / total


def test_output_is_mnist_shaped():
    image = prepare_strokes(ell(50, 50, 150), CANVAS, CANVAS, Config())
    assert image.shape == (SIDE, SIDE)
    assert image.dtype == np.uint8
    assert image.max() == 255  # el centro del trazo, tinta plena como en MNIST
    assert image[0].max() == 0 and image[:, 0].max() == 0  # los bordes quedan vacíos


def test_fits_in_20_box():
    top, bottom, left, right = ink_box(prepare_strokes(ell(50, 50, 150), CANVAS, CANVAS, Config()))
    assert max(bottom - top, right - left) + 1 in (BOX - 1, BOX)


def test_center_of_mass_in_the_middle():
    row, col = center_of_mass(prepare_strokes(ell(50, 50, 150), CANVAS, CANVAS, Config()))
    middle = (SIDE - 1) / 2
    assert abs(row - middle) < 1 and abs(col - middle) < 1


@pytest.mark.parametrize(
    "strokes",
    [
        [[(20.0, 140.0), (260.0, 150.0)]],  # una raya acostada: ancha y baja
        [[(140.0, 10.0), (145.0, 270.0)]],  # un 1: alto y angosto
    ],
)
def test_thin_drawings_fit_and_stay_centered(strokes):
    image = prepare_strokes(strokes, CANVAS, CANVAS, Config())
    top, bottom, left, right = ink_box(image)
    assert max(bottom - top, right - left) + 1 <= BOX + 1
    row, col = center_of_mass(image)
    middle = (SIDE - 1) / 2
    assert abs(row - middle) < 1 and abs(col - middle) < 1


def test_center_by_mass_never_loses_ink():
    # Toda la tinta en una punta: centrar el peso la sacaría de la hoja. Se acerca al medio
    # lo que se puede y no se pierde nada.
    small = np.zeros((20, 20), dtype=np.uint8)
    small[17:, 17:] = 255
    image = center_by_mass(small)
    assert int(image.sum()) == int(small.sum())
    _, bottom, _, right = ink_box(image)
    assert bottom <= SIDE - 1 and right <= SIDE - 1


def test_small_big_and_corner_look_the_same():
    # Lo que hace que dibujar chico, grande o en una esquina dé lo mismo.
    cfg = Config()
    small_corner = prepare_strokes(ell(5, 5, 40), CANVAS, CANVAS, cfg).astype(float)
    big_middle = prepare_strokes(ell(15, 15, 250), CANVAS, CANVAS, cfg).astype(float)
    shifted = prepare_strokes(ell(100, 60, 120), CANVAS, CANVAS, cfg).astype(float)
    assert np.abs(small_corner - big_middle).mean() < 10
    assert np.abs(shifted - big_middle).mean() < 10


def test_pen_scales_with_the_drawing():
    # Con una birome de grosor fijo, el número chico quedaría hecho un borrón al agrandarlo.
    cfg = Config()
    small = prepare_strokes(ell(5, 5, 30), CANVAS, CANVAS, cfg).astype(float).sum()
    big = prepare_strokes(ell(5, 5, 260), CANVAS, CANVAS, cfg).astype(float).sum()
    assert abs(small - big) / big < 0.05


def test_thicker_pen_means_more_ink():
    thin = prepare_strokes(ell(50, 50, 150), CANVAS, CANVAS, Config(pen_ratio=0.05)).sum()
    thick = prepare_strokes(ell(50, 50, 150), CANVAS, CANVAS, Config(pen_ratio=0.3)).sum()
    assert thick > 2 * thin


@pytest.mark.parametrize("strokes", [[], [[]], [[], []]])
def test_empty_drawing_raises(strokes):
    with pytest.raises(EmptyDrawing):
        prepare_strokes(strokes, CANVAS, CANVAS, Config())


@pytest.mark.parametrize(
    "strokes",
    [
        [[(140.0, 140.0)]],  # un toque
        [[(30.0, 30.0), (30.0, 30.0), (30.0, 30.0)]],  # un trazo que no se movió
        [[(10.0, 10.0)], [(10.0, 10.0)]],  # dos toques en el mismo lugar
    ],
)
def test_single_tap_is_valid(strokes):
    image = prepare_strokes(strokes, CANVAS, CANVAS, Config())
    assert image.shape == (SIDE, SIDE)
    assert image.max() > 0


def test_center_off_keeps_the_corner():
    # Sin el preparado, la red ve el lienzo entero achicado: un número chico en una esquina
    # queda chico y en la esquina.
    image = prepare_strokes(ell(5, 5, 40), CANVAS, CANVAS, Config(center_drawing=False))
    _, bottom, _, right = ink_box(image)
    assert bottom < 8 and right < 8
    assert image[10:, :].max() == 0 and image[:, 10:].max() == 0


def test_center_off_handles_a_wide_canvas():
    # Un lienzo apaisado: el lado largo entra justo y el otro queda centrado.
    image = prepare_strokes(ell(250, 20, 60), 400, 100, Config(center_drawing=False))
    assert image.shape == (SIDE, SIDE)
    top, bottom, _, _ = ink_box(image)
    assert top >= 8 and bottom <= 20  # las 100 filas ocupan el medio de las 28


def test_center_off_with_everything_outside_raises():
    # Sin el preparado, la red ve solo el lienzo: lo que cae afuera no cuenta.
    with pytest.raises(EmptyDrawing):
        prepare_strokes(
            [[(900.0, 900.0), (950.0, 990.0)]], CANVAS, CANVAS, Config(center_drawing=False)
        )


def test_prepare_image_roundtrip():
    # Un número ya preparado, agrandado 10 veces y pegado en otro lugar de un lienzo grande,
    # vuelve a quedar como estaba.
    original = prepare_strokes(ell(50, 50, 150), CANVAS, CANVAS, Config())
    big = np.asarray(Image.fromarray(original).resize((SIDE * 10, SIDE * 10), Image.NEAREST))
    canvas = np.zeros((500, 400), dtype=np.uint8)
    canvas[150:430, 90:370] = big
    again = prepare_image(canvas)
    assert np.abs(again.astype(float) - original.astype(float)).mean() < 8


def test_prepare_image_without_ink_raises():
    with pytest.raises(EmptyDrawing):
        prepare_image(np.zeros((50, 50), dtype=np.uint8))
