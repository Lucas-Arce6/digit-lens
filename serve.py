"""Etapas 4 y 5: levanta la app y abre el navegador para dibujar y ver lo que ve la red.

Correr desde la carpeta neural_networks, con el .venv activado (o con el botón "Números: la app"
de VS Code):

    python proyectos/p02_numeros/serve.py
    python proyectos/p02_numeros/serve.py --set center_drawing=no     # sin preparar el dibujo
    python proyectos/p02_numeros/serve.py --set pen_ratio=0.05        # redibujar con trazo fino
    python proyectos/p02_numeros/serve.py --model checkpoints/p02/cnn.pt   # otra convolucional
    python proyectos/p02_numeros/serve.py --db data/p02/prueba.db         # otra base de dibujos
    python proyectos/p02_numeros/serve.py --no-db                         # como la demo online

La app queda en http://127.0.0.1:8000 (solo en esta compu). Para cortarla: Ctrl+C.
Los dibujos que confirmás o corregís, y los del examen, se guardan en data/p02/drawings.db.

Etapa 6, la demo online: la página vive en GitHub Pages y le habla a esta API, que corre en
Render (ver render.yaml). Ahí arranca con `--no-db` (no guarda dibujos de desconocidos) y
`--allow-origin`, la dirección de la página: el navegador solo deja que una página le hable a
una API de otro sitio si la API dice que esa página puede.
"""

import argparse
import socket
import sqlite3
import threading
import webbrowser
from pathlib import Path

import uvicorn

from app.main import create_app
from digits.config import Config
from digits.db import DEFAULT_DB, Store
from digits.lens import SHIPPED_MODEL, Lens
from digits.origin import check_origin
from digits.text import percent, thousands

HOST = "127.0.0.1"  # solo esta compu: nadie de la red de tu casa la ve
DEFAULT_PORT = 8000


def open_browser_soon(url: str) -> None:
    """Abre el navegador un segundo después, cuando el servidor ya está escuchando."""
    threading.Timer(1.0, webbrowser.open, (url,)).start()


def check_port_is_free(port: int, host: str = HOST) -> None:
    """Frena con un mensaje claro si el puerto ya está tomado (por ejemplo, la app ya abierta)."""
    with socket.socket() as probe:
        try:
            probe.bind((host, port))
        except OSError:
            raise ValueError(
                f"el puerto {port} está ocupado: ¿la app ya está abierta en otra terminal? "
                f"Cerrala (Ctrl+C) o usá otro puerto, por ejemplo --port {port + 1}"
            ) from None


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="La app para dibujar números (etapas 4 y 5).")
    parser.add_argument("--model", type=Path, default=SHIPPED_MODEL, help="la red a usar")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="puerto (8000)")
    parser.add_argument("--no-browser", action="store_true", help="no abrir el navegador")
    parser.add_argument(
        "--db",
        type=Path,
        default=DEFAULT_DB,
        help="dónde guardar los dibujos (data/p02/drawings.db)",
    )
    parser.add_argument(
        "--no-db",
        action="store_true",
        help="no guardar dibujos: sin examen ni boletín (así corre la demo online)",
    )
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="URL",
        help="una página de otro sitio que puede usar la API, por ejemplo https://usuario.github.io",
    )
    parser.add_argument(
        "--host",
        default=HOST,
        help="dónde escuchar: 127.0.0.1 = solo esta compu (adentro de Docker hace falta 0.0.0.0)",
    )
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
        origins = [check_origin(origin) for origin in args.allow_origin]
        check_port_is_free(args.port, args.host)
        store = None if args.no_db else open_store(args.db)
    except ValueError as error:
        raise SystemExit(f"\nNo pude arrancar la app: {error}") from None

    info = lens.describe()
    url = f"http://127.0.0.1:{args.port}"
    layers = " y ".join(str(layer["channels"]) for layer in info["layers"])
    print(f"\nLa red: convolucional con {layers} lupitas, {thousands(info['parameters'])} números")
    if info["test_acc"] is not None:
        print(f"Acierto en el examen de MNIST: {percent(info['test_acc'], 2)}")
    print(
        f"Preparar el dibujo: {'sí' if cfg.center_drawing else 'no'} · "
        f"grosor del trazo: {cfg.pen_ratio} del número"
    )
    if store is None:
        print("Sin base: no guarda dibujos (no hay examen ni boletín)")
    else:
        print(f"Dibujos guardados: {thousands(store.count())}, en {args.db.as_posix()}")
    for origin in origins:
        print(f"La página de {origin} puede usar la API")
    print(f"\nAbrí {url} para dibujar. Para cortar: Ctrl+C\n", flush=True)
    if not args.no_browser:
        open_browser_soon(url)
    app = create_app(lens, cfg, store, allow_origins=origins)
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


def open_store(path: Path) -> Store:
    """Abre (o crea) la base de dibujos; si no se puede, un `ValueError` que se entiende."""
    try:
        return Store(path)
    except (sqlite3.Error, OSError) as error:
        raise ValueError(
            f"no pude abrir la base de dibujos en {path.as_posix()} ({error}). Probá con otra "
            f"ruta, por ejemplo --db data/p02/otra.db"
        ) from None


if __name__ == "__main__":
    main()
