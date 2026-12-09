"""Tests de los datos: partir MNIST, armar tandas y mover dibujos (sin bajar nada)."""

import pytest
import torch

from digits.config import Config
from digits.data import (
    batches,
    load_mnist,
    move,
    random_moves,
    shifted,
    split_mnist,
    to_inputs,
)


def _numbered(count: int):
    """Imágenes vacías cuya "etiqueta" es su número de orden: así se sabe a dónde fue cada una."""
    return torch.zeros(count, 28, 28, dtype=torch.uint8), torch.arange(count)


def _mnist_like(cfg: Config):
    train_images, train_ids = _numbered(60_000)
    test_images, test_ids = _numbered(10_000)
    return split_mnist(train_images, train_ids, test_images, test_ids, cfg)


def test_split_sizes_and_no_overlap():
    data = _mnist_like(Config())
    assert (len(data.train), len(data.val), len(data.test)) == (55_000, 5_000, 10_000)
    train_ids, val_ids = set(data.train.labels.tolist()), set(data.val.labels.tolist())
    assert not train_ids & val_ids  # ningún dibujo de validación se usa para entrenar
    assert len(train_ids | val_ids) == 60_000


def test_split_is_repeatable():
    first = _mnist_like(Config(seed=0)).val.labels
    again = _mnist_like(Config(seed=0)).val.labels
    other = _mnist_like(Config(seed=1)).val.labels
    assert torch.equal(first, again)
    assert not torch.equal(first, other)


def test_train_limit_keeps_validation():
    data = _mnist_like(Config(train_limit=1000))
    assert len(data.train) == 1000
    assert len(data.val) == 5000


def test_val_bigger_than_data_explains():
    images, ids = _numbered(100)
    with pytest.raises(ValueError, match="val_size"):
        split_mnist(images, ids, images, ids, Config(val_size=100))


def test_to_inputs_range_and_shape():
    images = torch.zeros(3, 28, 28, dtype=torch.uint8)
    images[0, 5, 5] = 255
    x = to_inputs(images)
    assert x.shape == (3, 1, 28, 28)
    assert x.dtype == torch.float32
    assert x.max().item() == 1.0 and x.min().item() == 0.0


@pytest.mark.parametrize("batch_size, last", [(128, 104), (5000, 1000)])
def test_batches_cover_everything_once(batch_size, last):
    generator = torch.Generator().manual_seed(0)
    parts = list(batches(1000, batch_size, generator))
    seen = torch.cat(parts)
    assert torch.equal(seen.sort().values, torch.arange(1000))  # cada uno, una sola vez
    assert len(parts[-1]) == last  # la última tanda, más chica, no se pierde


def test_batches_shuffle_only_with_generator():
    assert torch.equal(torch.cat(list(batches(300, 64, None))), torch.arange(300))
    shuffled = torch.cat(list(batches(300, 64, torch.Generator().manual_seed(0))))
    assert not torch.equal(shuffled, torch.arange(300))


def test_move_shifts_one_pixel_exactly():
    x = torch.zeros(1, 1, 28, 28)
    x[0, 0, 10, 12] = 1.0  # fila 10, columna 12
    out = move(
        x, angles=torch.zeros(1), shifts=torch.tensor([[2.0, -3.0]])
    )  # 2 a la derecha, 3 arriba
    assert out[0, 0, 7, 14].item() == pytest.approx(1.0, abs=1e-5)
    assert out.sum().item() == pytest.approx(1.0, abs=1e-4)


def test_moves_with_zero_change_nothing(fake_mnist):
    x = to_inputs(fake_mnist.train.images[:20])
    out = random_moves(x, max_shift=0, max_rotation=0.0, generator=torch.Generator().manual_seed(0))
    assert torch.allclose(out, x, atol=1e-5)


def test_random_moves_change_the_drawings(fake_mnist):
    x = to_inputs(fake_mnist.train.images[:20])
    out = random_moves(
        x, max_shift=2, max_rotation=10.0, generator=torch.Generator().manual_seed(0)
    )
    assert out.shape == x.shape
    assert not torch.allclose(out, x, atol=1e-3)


def test_shifted_moves_each_drawing_to_one_side():
    # Dibujos con margen, como los de MNIST (4 píxeles libres): corridos 3, no se salen.
    generator = torch.Generator().manual_seed(0)
    x = torch.zeros(40, 1, 28, 28)
    x[:, :, 4:24, 4:24] = (torch.rand(40, 1, 20, 20, generator=generator) > 0.7).float()
    out = shifted(x, 3, torch.Generator().manual_seed(0))
    sides = [(0, 3), (0, -3), (3, 0), (-3, 0)]  # (filas, columnas) que se corrió
    for original, moved in zip(x, out):
        # Exactamente uno de los cuatro costados, y sin perder tinta.
        assert any(
            torch.allclose(
                _shift_exact(original, dy, dx)[moved > 0.5], moved[moved > 0.5], atol=1e-4
            )
            and (moved > 0.5).sum() == (original > 0.5).sum()
            for dy, dx in sides
        )
    assert not torch.allclose(out, x)


def _shift_exact(image: torch.Tensor, dy: int, dx: int) -> torch.Tensor:
    return torch.roll(image, shifts=(dy, dx), dims=(1, 2))


def test_load_without_files_explains(tmp_path):
    with pytest.raises(RuntimeError, match="MNIST"):
        load_mnist(Config(), root=tmp_path / "vacio", download=False)


def test_fake_mnist_looks_like_mnist(fake_mnist):
    assert fake_mnist.train.images.dtype == torch.uint8
    assert fake_mnist.train.images.shape[1:] == (28, 28)
    assert set(fake_mnist.test.labels.tolist()) == set(range(10))
