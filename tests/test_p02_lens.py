"""Tests de la lupa: la red de la app, lo que adivina y dónde se encendió cada lupita."""

import math
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest
import torch

from digits.config import Config
from digits.data import to_inputs
from digits.lens import Lens
from digits.models import CNN, MLP
from digits.preprocess import prepare_strokes
from digits.training import snapshot

SHIPPED = Path(__file__).resolve().parents[1] / "models" / "cnn.pt"


def save_network(model: torch.nn.Module, cfg: Config, path: Path) -> Path:
    torch.save(
        {"state_dict": snapshot(model), "config": asdict(cfg), "test_acc": 0.5, "shifted_acc": 0.4},
        path,
    )
    return path


@pytest.fixture
def tiny(tmp_path):
    """Una convolucional chiquita al azar (4 y 6 lupitas), guardada como la de la app."""
    torch.manual_seed(0)
    cfg = Config(model="cnn", conv1_channels=4, conv2_channels=6)
    return save_network(CNN(4, 6), cfg, tmp_path / "tiny.pt")


def some_digit() -> np.ndarray:
    """Un número de 28×28 cualquiera, como los que prepara la app."""
    return prepare_strokes([[(60, 40), (60, 200), (160, 200)]], 280, 280, Config())


def test_look_matches_the_model(tiny):
    # La app le tiene que dar a la red lo mismo que en el entrenamiento: to_inputs (0 a 1).
    lens = Lens.load(tiny)
    image = some_digit()
    look = lens.look(image)
    model = CNN(4, 6)
    model.load_state_dict(torch.load(tiny, weights_only=True)["state_dict"])
    model.eval()
    with torch.no_grad():
        expected = torch.softmax(model(to_inputs(torch.from_numpy(image)[None])), dim=1)[0]
    assert look.digit == int(expected.argmax())
    assert np.allclose(look.confidences, expected.numpy(), atol=1e-6)
    assert np.array_equal(look.image, image)


def test_confidences_sum_to_one(tiny):
    look = Lens.load(tiny).look(some_digit())
    assert look.confidences.shape == (10,)
    assert math.isclose(float(look.confidences.sum()), 1.0, rel_tol=1e-5)
    assert look.digit == int(look.confidences.argmax())


def test_maps_shapes_and_range(tiny):
    first, second = Lens.load(tiny).look(some_digit()).maps
    assert first.shape == (4, 28, 28) and second.shape == (6, 14, 14)
    for layer in (first, second):
        assert layer.dtype == np.uint8
        assert layer.max() == 255  # cada capa, escalada por su lupita más encendida


def test_blank_layer_is_zeros(tmp_path):
    # Si ninguna lupita se enciende (todos los pesos y sesgos en 0), se ve apagado, sin dividir
    # por cero.
    model = CNN(2, 3)
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    cfg = Config(model="cnn", conv1_channels=2, conv2_channels=3)
    look = Lens.load(save_network(model, cfg, tmp_path / "zero.pt")).look(some_digit())
    assert all(layer.max() == 0 for layer in look.maps)


def test_missing_file_message(tmp_path):
    with pytest.raises(ValueError, match="No encuentro la red"):
        Lens.load(tmp_path / "no-existe.pt")


def test_mlp_checkpoint_is_rejected(tmp_path):
    path = save_network(MLP(8), Config(model="mlp", hidden_size=8), tmp_path / "mlp.pt")
    with pytest.raises(ValueError, match="convolucional"):
        Lens.load(path)


def test_broken_file_message(tmp_path):
    path = tmp_path / "roto.pt"
    path.write_bytes(b"esto no es una red")
    with pytest.raises(ValueError, match="No pude leer"):
        Lens.load(path)


def test_weights_that_do_not_fit_their_config(tmp_path):
    # La ficha dice 4 lupitas pero los pesos son de 8: frena con un mensaje, no con un traceback.
    cfg = Config(model="cnn", conv1_channels=4, conv2_channels=6)
    path = save_network(CNN(8, 6), cfg, tmp_path / "mezcla.pt")
    with pytest.raises(ValueError, match="No pude leer"):
        Lens.load(path)


@pytest.mark.parametrize("channels", [0, -3, 10**9, "16", 2.5, True])
def test_impossible_channel_counts_are_refused(tmp_path, channels):
    # Una ficha rota no puede pedir mil millones de lupitas (se comería la memoria) ni "16".
    path = tmp_path / "ficha-rota.pt"
    config = {**asdict(Config(model="cnn", conv1_channels=4, conv2_channels=6))}
    config["conv1_channels"] = channels
    torch.save({"state_dict": snapshot(CNN(4, 6)), "config": config}, path)
    with pytest.raises(ValueError, match="No pude leer"):
        Lens.load(path)


def test_scores_that_are_not_numbers_count_as_unknown(tmp_path):
    path = tmp_path / "sin-nota.pt"
    torch.save(
        {
            "state_dict": snapshot(CNN(4, 6)),
            "config": asdict(Config(model="cnn", conv1_channels=4, conv2_channels=6)),
            "test_acc": "mucho",
            "shifted_acc": float("nan"),
        },
        path,
    )
    info = Lens.load(path).describe()
    assert info["test_acc"] is None and info["shifted_acc"] is None


@pytest.mark.parametrize("content", [{"a": 1}, [1, 2]])
def test_other_files_are_refused(tmp_path, content):
    path = tmp_path / "otro.pt"
    torch.save(content, path)
    with pytest.raises(ValueError, match="No pude leer"):
        Lens.load(path)


def test_kernels_in_range(tiny):
    kernels = Lens.load(tiny).kernels()
    assert kernels.shape == (4, 3, 3)
    assert np.abs(kernels).max() == pytest.approx(1.0)


def test_describe(tiny):
    info = Lens.load(tiny).describe()
    assert info["model"] == "cnn"
    assert info["parameters"] == sum(p.numel() for p in CNN(4, 6).parameters())
    assert info["test_acc"] == 0.5 and info["shifted_acc"] == 0.4
    assert info["layers"] == [
        {"name": "conv1", "channels": 4, "side": 28},
        {"name": "conv2", "channels": 6, "side": 14},
    ]


def test_wrong_image_shape_is_refused(tiny):
    with pytest.raises(ValueError, match="28"):
        Lens.load(tiny).look(np.zeros((20, 20), dtype=np.uint8))


@pytest.mark.parametrize(
    ("digit", "strokes"),
    [
        (1, [[(140, 40 + 10 * i) for i in range(21)]]),  # un palito
        (
            0,
            [
                [
                    (140 + 70 * math.sin(a), 140 - 100 * math.cos(a))
                    for a in np.linspace(0, 2 * math.pi, 40)
                ]
            ],
        ),  # un óvalo cerrado
        (7, [[(60, 50), (220, 50), (120, 250)]]),  # raya arriba y bajada en diagonal
    ],
)
def test_shipped_model_reads_simple_drawings(digit, strokes):
    # La red que viaja con el proyecto reconoce dibujos hechos con trazos, no solo MNIST.
    look = Lens.load(SHIPPED).look(prepare_strokes(strokes, 280, 280, Config()))
    assert look.digit == digit
    assert look.confidences[digit] > 0.5


# --- Etapa 5: la ficha de la red para el boletín ----------------------------------------------


def test_version_is_the_file_fingerprint(tiny, tmp_path):
    # La versión es la huella del archivo: la misma red da la misma versión (en la compu y en
    # Docker), y otra red da otra. Así el boletín no mezcla dibujos corregidos por redes distintas.
    version = Lens.load(tiny).version
    assert len(version) == 12 and set(version) <= set("0123456789abcdef")
    assert Lens.load(tiny).version == version
    torch.manual_seed(1)
    cfg = Config(model="cnn", conv1_channels=4, conv2_channels=6)
    other = save_network(CNN(4, 6), cfg, tmp_path / "other.pt")
    assert Lens.load(other).version != version
    assert Lens.load(tiny).describe()["version"] == version


def test_describe_has_digit_scores(tiny, tmp_path):
    assert Lens.load(tiny).describe()["test_acc_by_digit"] is None  # su ficha no los trae
    saved = torch.load(tiny, weights_only=True)
    scores = [0.9 + digit / 100 for digit in range(10)]
    torch.save({**saved, "test_acc_by_digit": scores}, tmp_path / "scored.pt")
    info = Lens.load(tmp_path / "scored.pt").describe()
    assert info["test_acc_by_digit"] == pytest.approx(scores)


@pytest.mark.parametrize("scores", [[2.0] * 10, [0.9] * 9, "noventa", [None] * 10])
def test_broken_digit_scores_are_unknown(tiny, tmp_path, scores):
    saved = torch.load(tiny, weights_only=True)
    torch.save({**saved, "test_acc_by_digit": scores}, tmp_path / "broken.pt")
    assert Lens.load(tmp_path / "broken.pt").describe()["test_acc_by_digit"] is None


def test_shipped_model_knows_each_digit():
    # La red de la app trae su acierto por número en MNIST: contra eso se compara tu letra.
    scores = Lens.load(SHIPPED).describe()["test_acc_by_digit"]
    assert len(scores) == 10 and min(scores) > 0.97
