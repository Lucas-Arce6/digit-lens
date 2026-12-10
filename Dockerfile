# digit-lens en una caja: la app (etapas 4 y 5) con PyTorch solo CPU.
#
# Docker es un contenedor de barco: adentro va la app con su Python, sus librerías y su red, y
# anda igual en cualquier compu que tenga Docker, sin instalar nada más.
#
#   docker build -t digit-lens .
#   docker run --rm -p 127.0.0.1:8000:8000 -v digit-lens-data:/data digit-lens
#
# y abrí http://127.0.0.1:8000. Los dibujos quedan en el volumen digit-lens-data (un disco
# aparte que maneja Docker): sobreviven a borrar el contenedor y a armar la imagen de nuevo.
# La consola SQL, con la misma base:
#
#   docker run --rm -it -v digit-lens-data:/data digit-lens python query.py --db /data/drawings.db

FROM python:3.13-slim

# Sin archivos .pyc, la salida de print al toque (si no, aparece tarde en `docker logs`) y pip
# sin caché (la imagen queda más chica).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PIP_ROOT_USER_ACTION=ignore

WORKDIR /app

# Primero solo las librerías: Docker arma la imagen por capas y reusa las que no cambiaron. Si
# cambia el código pero no las librerías, no vuelve a bajar PyTorch.
COPY requirements-docker.txt .
RUN pip install -r requirements-docker.txt

# Un usuario sin permisos de administrador, dueño de la carpeta de la base: si alguien
# encontrara un agujero en la app, no manda en la caja.
RUN useradd --create-home --uid 1000 lens && mkdir /data && chown lens /data

COPY app app
COPY digits digits
COPY models models
COPY serve.py rescore.py query.py ./

USER lens
VOLUME /data
EXPOSE 8000

# Adentro de la caja hay que escuchar en 0.0.0.0 (en 127.0.0.1, Docker no le puede pasar los
# pedidos). Quién la ve desde afuera lo decide `docker run -p 127.0.0.1:8000:8000`: solo esta compu.
CMD ["python", "serve.py", "--host", "0.0.0.0", "--no-browser", "--db", "/data/drawings.db"]
