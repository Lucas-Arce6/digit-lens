"""Las dos redes del Proyecto 2.

**La red simple (`MLP`)** es el cerebro de los autos, pero grande: cada uno de los 784 píxeles es
un sensor (el auto tenía 5 rayos y su velocidad). Una capa de neuronas mira la imagen entera y una
capa de salida da un puntaje por número, del 0 al 9. Gana el puntaje más alto.

**La convolucional (`CNN`)** mira con lupitas: cada lupita es una ventanita de 3×3 píxeles que
recorre la imagen buscando un rasgo (un borde, una curva, una punta) y marca dónde lo encontró. Lo
que encuentre en una esquina lo encuentra igual en el centro: por eso le molesta menos un dibujo
corrido. Dos capas de lupitas (la segunda busca combinaciones de lo que encontró la primera) y una
capa final que decide.
"""

import torch
from torch import nn

from digits.config import Config

PIXELS = 28 * 28
DIGITS = 10


class MLP(nn.Module):
    """La red simple: 784 sensores → `hidden_size` neuronas → 10 puntajes."""

    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.hidden = nn.Linear(PIXELS, hidden_size)  # cada neurona: 784 pesos y un sesgo
        self.out = nn.Linear(hidden_size, DIGITS)  # cada número: un puntaje que suma lo de arriba

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[N, 1, 28, 28] → [N, 10] (puntajes, todavía no probabilidades)."""
        x = x.flatten(1)  # la imagen en fila: 784 números, como los sensores de los autos
        # ReLU: si la neurona no encuentra lo suyo, se queda en 0; si lo encuentra, dice cuánto.
        x = torch.relu(self.hidden(x))
        return self.out(x)


class CNN(nn.Module):
    """La convolucional: dos capas de lupitas de 3×3 y una capa final que decide."""

    def __init__(self, conv1_channels: int, conv2_channels: int) -> None:
        super().__init__()
        # padding=1: la lupita también mira los bordes, y la imagen no se achica al pasarla.
        self.conv1 = nn.Conv2d(1, conv1_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(conv1_channels, conv2_channels, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(2)  # de cada 2×2 se queda con el más fuerte: la mitad de lado
        self.out = nn.Linear(conv2_channels * 7 * 7, DIGITS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """[N, 1, 28, 28] → [N, 10]."""
        return self.forward_maps(x)[0]

    def forward_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lo mismo que `forward`, pero también devuelve dónde se encendió cada lupita.

        Devuelve los puntajes [N, 10] y los mapas de las dos capas: [N, c1, 28, 28] y
        [N, c2, 14, 14]. Cada mapa es la imagen vista por una lupita: claro donde encontró su
        rasgo, 0 donde no. Es lo que muestra la app en "lo que ve la red".
        """
        first = torch.relu(self.conv1(x))  # un mapa de 28×28 por lupita
        second = torch.relu(self.conv2(self.pool(first)))  # achicada a 14×14 y otra pasada
        logits = self.out(self.pool(second).flatten(1))  # 7×7 por lupita → la capa que decide
        return logits, first, second


def build_model(cfg: Config) -> nn.Module:
    """La red que pide `cfg.model`, con los tamaños de las perillas."""
    if cfg.model == "cnn":
        return CNN(cfg.conv1_channels, cfg.conv2_channels)
    return MLP(cfg.hidden_size)


def count_parameters(model: nn.Module) -> int:
    """Cuántos números ajustables tiene la red (pesos y sesgos). El auto tenía 74."""
    return sum(p.numel() for p in model.parameters())
