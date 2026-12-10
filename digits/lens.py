"""La lupa: la red de la app, lo que adivina y dónde se encendió cada lupita.

La app no le pregunta a la red solamente "¿qué número es?". Le pide que muestre cómo llegó:
- **la imagen que vio** (el dibujo ya preparado como los de MNIST);
- **cuán segura está de cada número**, del 0 al 9 (las 10 confianzas suman 1, o sea 100%);
- **qué se encendió en cada capa de lupitas**: por cada lupita, un mapa claro donde encontró
  su rasgo (un borde, una curva, una punta) y oscuro donde no.

Como un mecánico con el capot abierto: el auto anda igual, pero se ve cada pieza moverse.

La red corre en la CPU: con una sola imagen tarda milisegundos, la app arranca sin esperar a la
GPU y es lo mismo que va a usar Docker en la etapa 5.
"""

import hashlib
import pickle
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from digits.data import to_inputs
from digits.models import CNN, count_parameters
from digits.preprocess import SIDE

# Lo que puede tirar `torch.load` con un archivo que no es una red de train.py: bytes al azar
# dan IndexError, un diccionario sin "config" KeyError, una lista TypeError, unos pesos que no
# encajan con su ficha RuntimeError.
UNREADABLE = (pickle.UnpicklingError, EOFError, LookupError, TypeError, RuntimeError, OSError)
# La red que viene con el proyecto (la de la app): la usan serve.py y rescore.py.
SHIPPED_MODEL = Path(__file__).resolve().parents[1] / "models" / "cnn.pt"
# La versión de una red: los primeros 12 caracteres de la huella (SHA-256) de su archivo.
VERSION_LENGTH = 12
# La red de la app tiene 16 y 32 lupitas. Una ficha que pide más de 512 está rota: armarla se
# comería la memoria antes de fallar.
MAX_CHANNELS = 512


@dataclass(frozen=True)
class Look:
    """Lo que vio y dijo la red con un dibujo."""

    digit: int  # el número que eligió: el de más confianza
    confidences: np.ndarray  # float32 [10]: cuán segura está de cada número (suman 1)
    image: np.ndarray  # uint8 [28, 28]: lo que vio (tinta 255 sobre fondo 0)
    # Una planilla por capa de lupitas, uint8: [c1, 28, 28] y [c2, 14, 14]. Cada capa va de 0 a
    # 255 según su lupita más encendida: una lupita que casi no se encendió se ve casi apagada.
    maps: tuple[np.ndarray, ...]


class Lens:
    """La red convolucional de la app, lista para mirar dibujos."""

    def __init__(
        self,
        model: CNN,
        test_acc: float | None,
        shifted_acc: float | None,
        version: str = "",
        test_acc_by_digit: list[float] | None = None,
    ) -> None:
        self.model = model.eval()  # modo examen: no se corrige nada
        self.test_acc = test_acc
        self.shifted_acc = shifted_acc
        # La huella del archivo: cada dibujo guardado anota con qué red se corrigió (etapa 5).
        self.version = version
        self.test_acc_by_digit = test_acc_by_digit  # el acierto de cada número en MNIST

    @classmethod
    def load(cls, path: Path) -> "Lens":
        """Carga una red guardada por `train.py` (solo la convolucional: es la que tiene lupitas).

        Frena con un `ValueError` en castellano si falta el archivo, está roto o es de la red
        simple. `weights_only=True`: del archivo solo se leen números, nunca código.
        """
        path = Path(path)
        if not path.is_file():
            raise ValueError(
                f'No encuentro la red en {path.as_posix()}. Entrenala con el botón "Números: '
                f'entrenar la red de la app" (unos 45 s en la GPU)'
            )
        try:
            saved = torch.load(path, map_location="cpu", weights_only=True)
            config = saved["config"]
            if config["model"] != "cnn":
                raise ValueError(
                    f"{path.as_posix()} es de la red simple ({config['model']}): la app "
                    f"necesita la convolucional, la que tiene lupitas para mostrar"
                )
            channels = [config[name] for name in ("conv1_channels", "conv2_channels")]
            if not all(_is_count(value) for value in channels):
                raise ValueError(
                    f"No pude leer la red de {path.as_posix()}: su ficha pide {channels} "
                    f"lupitas, y tienen que ser números enteros de 1 a {MAX_CHANNELS}"
                )
            model = CNN(*channels)
            model.load_state_dict(saved["state_dict"])  # pesos que no encajan: RuntimeError
        except ValueError:
            raise
        except UNREADABLE as error:  # archivo roto, de otro programa o a medio guardar
            raise ValueError(f"No pude leer la red de {path.as_posix()}: {error!r}") from None
        return cls(
            model,
            _score(saved.get("test_acc")),
            _score(saved.get("shifted_acc")),
            version=fingerprint(path),
            test_acc_by_digit=_digit_scores(saved.get("test_acc_by_digit")),
        )

    def look(self, image: np.ndarray) -> Look:
        """Le muestra a la red un dibujo ya preparado (uint8 28×28) y devuelve lo que vio."""
        if image.shape != (SIDE, SIDE):
            raise ValueError(f"la imagen tiene que ser de {SIDE}×{SIDE}, y llegó {image.shape}")
        # Lo mismo que en el entrenamiento: bytes de 0 a 255 → números de 0 a 1 (to_inputs).
        # torch.tensor copia: la imagen de afuera nunca comparte memoria con la red.
        x = to_inputs(torch.tensor(image, dtype=torch.uint8)[None])
        with torch.inference_mode():
            logits, first, second = self.model.forward_maps(x)
        # De puntajes a confianzas que suman 1 (softmax): el puntaje más alto se lleva casi todo.
        confidences = torch.softmax(logits[0].float(), dim=0).numpy()
        return Look(
            digit=int(confidences.argmax()),
            confidences=confidences,
            image=image,
            maps=(_to_bytes(first[0]), _to_bytes(second[0])),
        )

    def kernels(self) -> np.ndarray:
        """Qué busca cada lupita de la primera capa: sus 3×3 pesos, de -1 a 1.

        Positivo (azul) = "acá quiero tinta"; negativo (naranja) = "acá quiero fondo". Se
        dividen por el peso más grande en valor absoluto, para que se vean en la misma escala.
        """
        weights = self.model.conv1.weight.detach()[:, 0]  # [c1, 3, 3]
        peak = weights.abs().max()
        return (weights / peak if peak > 0 else weights).numpy()

    def describe(self) -> dict:
        """La ficha de la red: qué es, cuántos números ajustables y cómo le fue en los exámenes."""
        return {
            "model": "cnn",
            "version": self.version,
            "parameters": count_parameters(self.model),
            "test_acc": self.test_acc,
            "shifted_acc": self.shifted_acc,
            "test_acc_by_digit": self.test_acc_by_digit,
            "layers": [
                {"name": "conv1", "channels": self.model.conv1.out_channels, "side": SIDE},
                {"name": "conv2", "channels": self.model.conv2.out_channels, "side": SIDE // 2},
            ],
        }


def fingerprint(path: Path) -> str:
    """La huella digital de un archivo: cambia si cambia un solo byte.

    Es la "versión" de la red. Como la patente de un auto: dos archivos con la misma huella son la
    misma red, esté en la compu o adentro de Docker.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:VERSION_LENGTH]


def _is_count(value: object) -> bool:
    """¿Es una cantidad de lupitas posible? (bool no cuenta: True sería 1 de casualidad)."""
    return isinstance(value, int) and not isinstance(value, bool) and 1 <= value <= MAX_CHANNELS


def _score(value: object) -> float | None:
    """Un acierto guardado (de 0 a 1), o None si no es un número así: "no se sabe"."""
    if isinstance(value, int | float) and not isinstance(value, bool) and 0 <= value <= 1:
        return float(value)
    return None


def _digit_scores(value: object) -> list[float] | None:
    """Los 10 aciertos por número de la ficha, o None si no están completos y bien escritos."""
    if not isinstance(value, list | tuple) or len(value) != 10:
        return None
    scores = [_score(score) for score in value]
    return None if any(score is None for score in scores) else scores


def _to_bytes(layer: torch.Tensor) -> np.ndarray:
    """Una capa de mapas → bytes de 0 a 255, con su lupita más encendida en 255.

    Si nada se encendió, queda todo en 0 (sin dividir por cero).
    """
    peak = layer.max()
    if peak <= 0:
        return np.zeros(layer.shape, dtype=np.uint8)
    return (layer / peak * 255).round().to(torch.uint8).numpy()
