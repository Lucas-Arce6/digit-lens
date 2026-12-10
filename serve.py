"""Etapa 4: levanta la app y abre el navegador para dibujar un número y ver lo que ve la red.

Correr desde la carpeta neural_networks, con el .venv activado (o con el botón "Números: la app"
de VS Code):

    python proyectos/p02_numeros/serve.py
    python proyectos/p02_numeros/serve.py --set center_drawing=no     # sin preparar el dibujo
    python proyectos/p02_numeros/serve.py --set pen_ratio=0.05        # redibujar con trazo fino
    python proyectos/p02_numeros/serve.py --model checkpoints/p02/cnn.pt   # otra convolucional

La app queda en http://127.0.0.1:8000 (solo en esta compu). Para cortarla: Ctrl+C.
"""

import argparse
import socket
import threading
import webbrowser
from pathlib import Path

import uvicorn

from app.main import create_app
from digits.config import Config
from digits.lens import Lens
from digits.report import percent, thousands

HOST = "127.0.0.1"  # solo esta compu: nadie de la red de tu casa la ve
DEFAULT_PORT = 8000
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "cnn.pt"


def open_browser_soon(url: str) -> None:
    """Abre el navegador un segundo después, cuando el servidor ya está escuchando."""
    threading.Timer(1.0, webbrowser.open, (url,)).start()


def check_port_is_free(port: int) -> None:
    """Frena con un mensaje claro si el puerto ya está tomado (por ejemplo, la app ya abierta)."""
    with socket.socket() as probe:
        try:
            probe.bind((HOST, port))
        except OSError:
            raise ValueError(
                f"el puerto {port} está ocupado: ¿la app ya está abierta en otra terminal? "
                f"Cerrala (Ctrl+C) o usá otro puerto, por ejemplo --port {port + 1}"
            ) from None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="La app para dibujar números (etapa 4).")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="la red a usar")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="puerto (8000)")
    parser.add_argument("--no-browser", action="store_true", help="no abrir el navegador")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="perilla=valor",
        help="cambiar una perilla de Config, por ejemplo --set center_drawing=no",
    )
    args = parser.parse_args(argv)
    try:
        cfg = Config.with_overrides(args.set)
        lens = Lens.load(args.model)
        check_port_is_free(args.port)
    except ValueError as error:
        raise SystemExit(f"\nNo pude arrancar la app: {error}") from None

    info = lens.describe()
    url = f"http://{HOST}:{args.port}"
    layers = " y ".join(str(layer["channels"]) for layer in info["layers"])
    print(f"\nLa red: convolucional con {layers} lupitas, {thousands(info['parameters'])} números")
    if info["test_acc"] is not None:
        print(f"Acierto en el examen de MNIST: {percent(info['test_acc'], 2)}")
    print(
        f"Preparar el dibujo: {'sí' if cfg.center_drawing else 'no'} · "
        f"grosor del trazo: {cfg.pen_ratio} del número"
    )
    print(f"\nAbrí {url} para dibujar. Para cortar: Ctrl+C\n", flush=True)
    if not args.no_browser:
        open_browser_soon(url)
    uvicorn.run(create_app(lens, cfg), host=HOST, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
