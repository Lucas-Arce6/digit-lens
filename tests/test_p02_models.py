"""Tests de las dos redes: qué reciben, qué devuelven y cuántos números tienen."""

import torch

from digits.config import Config
from digits.models import CNN, MLP, build_model, count_parameters


def test_mlp_shape_and_size():
    model = MLP(hidden_size=128)
    out = model(torch.zeros(5, 1, 28, 28))
    assert out.shape == (5, 10)  # un puntaje por número, del 0 al 9
    # 784 sensores x 128 neuronas + 128 sesgos, y 128 x 10 + 10 a la salida.
    assert count_parameters(model) == 101_770
    assert model.hidden.weight.shape == (128, 784)  # lo que busca cada neurona


def test_cnn_shape():
    model = CNN(conv1_channels=8, conv2_channels=16)
    out = model(torch.zeros(5, 1, 28, 28))
    assert out.shape == (5, 10)
    assert model.conv1.weight.shape == (8, 1, 3, 3)  # 8 lupitas de 3x3
    assert model.conv2.weight.shape == (16, 8, 3, 3)


def test_build_model_picks_by_name():
    assert isinstance(build_model(Config(model="mlp", hidden_size=32)), MLP)
    assert build_model(Config(model="mlp", hidden_size=32)).hidden.out_features == 32
    cnn = build_model(Config(model="cnn", conv1_channels=4, conv2_channels=6))
    assert isinstance(cnn, CNN)
    assert cnn.conv2.out_channels == 6


def test_forward_maps_matches_forward():
    # La app muestra lo que encendió cada capa de lupitas: tiene que ser la misma cuenta que
    # usa la red para decidir, no otra parecida.
    torch.manual_seed(0)
    model = CNN(conv1_channels=4, conv2_channels=6).eval()
    x = torch.rand(3, 1, 28, 28)
    logits, first, second = model.forward_maps(x)
    assert torch.equal(logits, model(x))
    assert first.shape == (3, 4, 28, 28)  # un mapa por lupita, del tamaño de la imagen
    assert second.shape == (3, 6, 14, 14)  # la segunda capa mira la imagen ya achicada
    assert (first >= 0).all() and (second >= 0).all()  # después del ReLU: nada negativo
