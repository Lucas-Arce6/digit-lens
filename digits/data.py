"""Los datos: MNIST (70.000 números escritos a mano), partido en tres pilas, y las tandas.

Las tres pilas, como en el Proyecto 1:
- **entrenar** (55.000): los dibujos con los que la red practica y se corrige;
- **validación** (5.000): una "pista que no vio" para elegir la mejor época (la lección del
  campeón del Parque);
- **test** (10.000): el examen final, que se mira una sola vez al terminar.

MNIST entero entra holgado en la memoria de la GPU (55.000 imágenes de 28×28 bytes = 43 MB): se
sube una vez y las tandas se arman ahí mismo, sin ir y volver de la memoria de la compu.
"""

import math
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F

from digits.config import Config

DATA_DIR = Path("data/mnist")
SIDE = 28  # las imágenes de MNIST son de 28 x 28 píxeles


@dataclass(frozen=True)
class Split:
    """Una pila de dibujos: las imágenes (bytes de 0 a 255) y qué número es cada una."""

    images: torch.Tensor  # uint8, [N, 28, 28]: 0 = fondo negro, 255 = tinta blanca
    labels: torch.Tensor  # int64, [N]: el número de verdad (0 a 9)

    def __len__(self) -> int:
        return len(self.labels)

    def to(self, device: torch.device) -> "Split":
        return Split(self.images.to(device), self.labels.to(device))


@dataclass(frozen=True)
class Mnist:
    """Las tres pilas: entrenar, validación y test."""

    train: Split
    val: Split
    test: Split


def split_mnist(
    train_images: torch.Tensor,
    train_labels: torch.Tensor,
    test_images: torch.Tensor,
    test_labels: torch.Tensor,
    cfg: Config,
) -> Mnist:
    """Aparta `cfg.val_size` dibujos de entrenamiento para validación (siempre los mismos).

    Se barajan con la semilla antes de apartar: así la validación tiene de todos los números y
    de todas las letras, y la partición es la misma en cada corrida. Con `cfg.train_limit`, se
    entrena con menos dibujos (para ver el sobreajuste); la validación no cambia.
    """
    if cfg.val_size >= len(train_labels):
        raise ValueError(
            f'"val_size" tiene que ser menor que los {len(train_labels)} dibujos de '
            f"entrenamiento, y llegó {cfg.val_size}"
        )
    generator = torch.Generator().manual_seed(cfg.seed)
    order = torch.randperm(len(train_labels), generator=generator)
    val_idx, train_idx = order[: cfg.val_size], order[cfg.val_size :]
    if cfg.train_limit > 0:
        train_idx = train_idx[: cfg.train_limit]
    return Mnist(
        train=Split(train_images[train_idx], train_labels[train_idx]),
        val=Split(train_images[val_idx], train_labels[val_idx]),
        test=Split(test_images, test_labels),
    )


def load_mnist(cfg: Config, root: Path = DATA_DIR, download: bool = True) -> Mnist:
    """MNIST desde `root` (la primera vez lo baja de internet: unos 11 MB) y partido en tres."""
    from torchvision.datasets import MNIST  # solo para bajarlo y leerlo

    try:
        train = MNIST(root, train=True, download=download)
        test = MNIST(root, train=False, download=download)
    except (RuntimeError, OSError) as error:  # sin internet, espejo caído o archivos rotos
        raise RuntimeError(
            f"No pude conseguir MNIST (unos 11 MB) en {root}. Si es la primera vez, hace falta "
            f"internet para bajarlo; si ya estaba, probá borrando esa carpeta. Detalle: {error}"
        ) from None
    return split_mnist(train.data, train.targets, test.data, test.targets, cfg)


def to_inputs(images: torch.Tensor) -> torch.Tensor:
    """Bytes de 0 a 255 → números de 0 a 1, con el "canal" que esperan las redes.

    Como los sensores de los autos: la red aprende mejor si lo que entra va de 0 a 1.
    uint8 [N, 28, 28] → float32 [N, 1, 28, 28].
    """
    return images.unsqueeze(1).float() / 255.0


def batches(n: int, batch_size: int, generator: torch.Generator | None) -> Iterator[torch.Tensor]:
    """Los números de orden 0..n-1 en tandas de `batch_size` (la última puede ser más chica).

    Con `generator`, en orden al azar (se baraja en cada época, para que la red no aprenda el
    orden); sin él, en orden (para evaluar).
    """
    order = torch.randperm(n, generator=generator) if generator is not None else torch.arange(n)
    yield from order.split(batch_size)


def move(x: torch.Tensor, angles: torch.Tensor, shifts: torch.Tensor) -> torch.Tensor:
    """Gira y corre cada imagen, como mover el papel antes de mostrárselo a la red.

    `x`: [N, 1, 28, 28]. `angles`: [N] en grados. `shifts`: [N, 2] en píxeles, como (x, y): x
    a la derecha, y hacia abajo. Lo que entra por los bordes es fondo negro.
    """
    angles, shifts = angles.to(x.device), shifts.to(x.device)
    radians = angles * math.pi / 180
    cos, sin = torch.cos(radians), torch.sin(radians)
    # La GPU pregunta, para cada píxel de la imagen nueva, "¿de dónde de la vieja lo saco?": por
    # eso va el movimiento al revés (girar para atrás y correr para el otro lado).
    # Las coordenadas van de -1 a 1, así que un píxel mide 2/28.
    tx, ty = shifts[:, 0] * 2 / SIDE, shifts[:, 1] * 2 / SIDE
    theta = torch.stack(
        [
            torch.stack([cos, sin, -(cos * tx + sin * ty)], dim=1),
            torch.stack([-sin, cos, -(-sin * tx + cos * ty)], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def random_moves(
    x: torch.Tensor, max_shift: int, max_rotation: float, generator: torch.Generator
) -> torch.Tensor:
    """Practicar con dibujos movidos: cada imagen corrida y girada un poco, al azar.

    Hasta `max_shift` píxeles para cada lado y `max_rotation` grados. Los números al azar salen
    de un generador en la CPU: la misma semilla da los mismos movimientos en CPU y en GPU.
    """
    n = len(x)
    angles = (torch.rand(n, generator=generator) * 2 - 1) * max_rotation
    shifts = (torch.rand(n, 2, generator=generator) * 2 - 1) * max_shift
    return move(x, angles, shifts)


def shifted(x: torch.Tensor, pixels: int, generator: torch.Generator) -> torch.Tensor:
    """El examen corrido: cada imagen, `pixels` hacia uno de los cuatro costados al azar."""
    sides = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]]) * pixels
    which = torch.randint(0, 4, (len(x),), generator=generator)
    return move(x, torch.zeros(len(x)), sides[which])
