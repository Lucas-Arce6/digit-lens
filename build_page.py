"""Etapa 6: arma la página de la demo online, para GitHub Pages.

La página es la misma de la app (`app/static/`), copiada a una carpeta aparte con una sola
diferencia: sabe dónde está la API. Con `serve.py`, la página y la API viven juntas y se
encuentran solas. En la demo online viven separadas: la página en GitHub Pages (gratis, abre al
instante) y la API en Render (gratis, pero se duerme). Es un local con la cocina en otra
cuadra: la vidriera abre siempre, y si la cocina estaba cerrada, un cartel avisa que se están
prendiendo los hornos.

    python build_page.py --api https://digit-lens.onrender.com           # deja build/page

Con --site, además, suma las etiquetas y la imagen que se ven al compartir el link:

    python build_page.py --api ... --site https://lucas-arce6.github.io/digit-lens

Para probar la demo entera en la compu, dos terminales (o el botón "Números: la demo online en
la compu" de VS Code, que abre las dos):

    python serve.py --no-db --port 8010 --allow-origin http://127.0.0.1:8011 --no-browser
    python build_page.py --api http://127.0.0.1:8010 --serve 8011

La segunda arma la página en una carpeta temporal, la sirve en http://127.0.0.1:8011 y abre el
navegador. Si cortás la primera (la API), la página muestra el cartel de "despertando".
"""

import argparse
import functools
import html
import shutil
import tempfile
import threading
import webbrowser
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from digits.origin import check_origin

STATIC = Path(__file__).resolve().parent / "app" / "static"
PREVIEW = Path(__file__).resolve().parent / "docs" / "media" / "preview.png"
EMPTY_API = '<meta name="digit-lens-api" content="">'
# La barra de arriba y la pantalla de espera: las publica el portfolio (Lucas-Arce6.github.io) en el
# mismo dominio que esta página. Si el archivo no está, la página anda igual, con su encabezado.
FRAME = '<script src="/frame.js" data-project="digit-lens"></script>'
TITLE = "digit-lens: draw a digit and see how a neural network reads it"
SUMMARY = (
    "A convolutional network guesses while you draw, and shows what it sees, how sure it is and "
    "every filter that lights up. By Lucas Arce."
)


def build_page(api: str, out: Path, site: str | None = None, static: Path = STATIC) -> Path:
    """Copia la página a `out` y le escribe la dirección de la API. Devuelve el index.html.

    `site` es la dirección donde va a quedar publicada: con ella se suman las etiquetas que usan
    LinkedIn y compañía para mostrar la imagen y el título cuando alguien comparte el link, y la
    barra del portfolio. `out` tiene que estar vacía o no existir: así nunca pisa una carpeta con
    otras cosas.
    """
    api = check_origin(api)
    page = (static / "index.html").read_text(encoding="utf-8")
    if page.count(EMPTY_API) != 1:
        raise ValueError(f"no encuentro {EMPTY_API} (una sola vez) en {static / 'index.html'}")
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ValueError(f"{out.as_posix()} ya tiene cosas: borrala o elegí otra con --out")
    tags = [f'<meta name="digit-lens-api" content="{html.escape(api, quote=True)}">']
    shutil.copytree(static, out, dirs_exist_ok=True)
    if site is not None:
        tags += share_tags(site.rstrip("/"))
        shutil.copyfile(PREVIEW, out / "preview.png")
        page = page.replace("<body>", f"<body>\n  {FRAME}", 1)
    index = out / "index.html"
    index.write_text(page.replace(EMPTY_API, "\n  ".join(tags)), encoding="utf-8")
    return index


def share_tags(site: str) -> list[str]:
    """Las etiquetas Open Graph: lo que se ve al compartir el link."""
    content = {
        "og:type": "website",
        "og:url": f"{site}/",
        "og:title": TITLE,
        "og:description": SUMMARY,
        "og:image": f"{site}/preview.png",
    }
    return [
        f'<meta property="{name}" content="{html.escape(value, quote=True)}">'
        for name, value in content.items()
    ] + ['<meta name="twitter:card" content="summary_large_image">']


def serve_folder(folder: Path, port: int) -> None:
    """Sirve `folder` en http://127.0.0.1:<port> (solo esta compu) hasta Ctrl+C."""
    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(folder))
    with ThreadingHTTPServer(("127.0.0.1", port), handler) as server:
        url = f"http://127.0.0.1:{port}"
        print(f"\nAbrí {url} para dibujar. Para cortar: Ctrl+C\n", flush=True)
        threading.Timer(1.0, webbrowser.open, (url,)).start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Arma la página de la demo online (etapa 6).")
    parser.add_argument(
        "--api",
        required=True,
        help="dónde está la API, por ejemplo https://digit-lens.onrender.com",
    )
    parser.add_argument("--site", help="dónde va a quedar publicada (para compartir el link)")
    parser.add_argument(
        "--out", type=Path, default=Path("build/page"), help="dónde dejarla (build/page)"
    )
    parser.add_argument(
        "--serve",
        type=int,
        metavar="PUERTO",
        help="armarla en una carpeta temporal y servirla en este puerto, para probarla",
    )
    args = parser.parse_args(argv)
    if args.serve is not None:
        with tempfile.TemporaryDirectory(prefix="digit-lens-page-") as folder:
            try:
                build_page(args.api, Path(folder) / "page", args.site)
            except ValueError as error:
                raise SystemExit(f"\nNo pude armar la página: {error}") from None
            print(f"La página le habla a la API de {args.api}")
            try:
                serve_folder(Path(folder) / "page", args.serve)
            except OSError as error:
                raise SystemExit(
                    f"\nNo pude servir la página en el puerto {args.serve}: {error}"
                ) from None
        return
    try:
        index = build_page(args.api, args.out, args.site)
    except ValueError as error:
        raise SystemExit(f"\nNo pude armar la página: {error}") from None
    print(f"La página quedó en {index.parent.as_posix()}, hablándole a la API de {args.api}")


if __name__ == "__main__":
    main()
