"""Configuración de pytest para el Proyecto 2.

Que este archivo exista hace que pytest agregue esta carpeta al path: así los tests pueden hacer
`import digits`.
"""

import pytest


@pytest.fixture(autouse=True)
def run_in_a_scratch_folder(tmp_path, monkeypatch):
    """Cada test corre parado en su propia carpeta temporal.

    Los programas guardan en rutas relativas a donde se los corre (`runs/p02/`,
    `checkpoints/p02/`): así un test nunca pisa resultados de verdad.
    """
    monkeypatch.chdir(tmp_path)


FAKE_TRAIN, FAKE_VAL, FAKE_TEST = 600, 200, 200


def make_fake_digits(count: int, seed: int):
    """Dígitos de mentira: la clase k es un rectángulo claro en un lugar propio, más ruido.

    Imitan el formato de MNIST (bytes de 0 a 255, 28×28) y se aprenden en un par de épocas:
    sirven para probar el entrenamiento en segundos, en CPU y sin bajar nada.
    """
    import torch

    generator = torch.Generator().manual_seed(seed)
    labels = torch.arange(count) % 10
    images = torch.randint(0, 40, (count, 28, 28), generator=generator, dtype=torch.uint8)
    for k in range(10):
        row, col = 4 + 12 * (k // 5), 1 + 5 * (k % 5)  # 2 filas x 5 columnas de lugares
        images[labels == k, row : row + 8, col : col + 5] = 230
    return images, labels


@pytest.fixture
def fake_mnist():
    """Un `Mnist` chiquito de dígitos de mentira (600 / 200 / 200)."""
    from digits.data import Mnist, Split

    parts = [
        make_fake_digits(n, seed) for n, seed in ((FAKE_TRAIN, 1), (FAKE_VAL, 2), (FAKE_TEST, 3))
    ]
    return Mnist(*(Split(images, labels) for images, labels in parts))
