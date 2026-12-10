# Etapa 5: guardar tu letra en SQL, el modo examen y Docker (plan de implementación)

> **Para agentes:** ejecución nativa tarea por tarea, como en las etapas 1 a 4. Los pasos usan
> casillas (`- [x]`) para seguir el avance.

**Objetivo:** que cada dibujo quede guardado en una base SQL con lo que dijo la red y lo que era
de verdad, que un **modo examen** de 100 dibujos mida la letra de Lucas sin ayudar a la red, que
una vista **"Tu letra"** compare ese acierto con el de MNIST usando consultas SQL a la vista, y
que la app entera viaje en una imagen de **Docker**.

**Arquitectura:** `digits/db.py` es la única pieza que habla SQL (SQLite con `sqlite3`, SQL a
mano en `digits/schema.sql` y en constantes con nombre, sin ORM). La API (`app/main.py`) suma
cuatro rutas que solo traducen entre HTTP y la base. La página suma dos vistas (examen y "tu
letra") con el mismo lienzo. `rescore.py` vuelve a corregir los exámenes guardados con otra red
u otras perillas (sin volver a dibujar) y `query.py` es una consola SQL de solo lectura para
practicar consultas. El `Dockerfile` arma la app con PyTorch solo CPU.

**Stack:** lo de la etapa 4 más `sqlite3` (viene con Python) y Docker Desktop 4.102 (ya
instalado). Sin dependencias nuevas de Python. En la imagen de Docker: `torch==2.15.0+cpu` del
índice de PyTorch (la rueda para Linux y Python 3.13 existe: verificado el 9/12/2026).

**Spec:** `docs/diseno.md` (secciones "SQL", "Modo examen", "Si tu letra sale muy por debajo de
MNIST" y "Docker").

## Restricciones de todo el proyecto
- Carpeta autocontenida `proyectos/p02_numeros/`; perillas en `Config`; semillas fijas; `pathlib`.
- Nombres de código en inglés; comentarios, docstrings y SQL comentado en castellano.
- Tests en CPU, sin internet, todo el Proyecto 2 en menos de un minuto; nombres `test_p02_*.py`.
  Los tests nunca tocan la base de verdad: cada uno usa una en su carpeta temporal.
- Frontend sin framework: la hoja de cuaderno de la etapa 4, un solo acento (birome azul) y el
  naranja solo para "lo que salió mal".
- Nada público. El PR va al repo privado `digit-lens` y se mergea con el OK de Lucas.

## Decisiones (lo que el diseño dejó para quien construye)
- **Dónde vive la base:** `data/p02/drawings.db` (fuera de git, como MNIST), con `serve.py --db`
  para cambiarla. En Docker, en un volumen (`/data`): la base sobrevive a borrar el contenedor.
- **Qué se guarda de cada dibujo:** la grilla de 28×28 que vio la red, lo que dijo y con cuánta
  confianza, lo que era, el modo (libre o examen) y **la red y sus perillas** (la versión de la
  red, `center_drawing` y `pen_ratio`). Además, **los trazos** (JSON): con ellos se puede volver
  a corregir el mismo examen con otra red o con otro preparado, sin volver a dibujar.
- **La versión de la red:** los primeros 12 caracteres del SHA-256 del archivo `.pt` (su huella
  digital). Dos archivos iguales dan la misma versión, en la compu y en Docker.
- **El examen guarda su orden** (`plan`: un texto de 100 dígitos, 10 de cada número mezclados con
  la semilla). La página pide el dibujo número `answered` y manda su posición: si no coincide (un
  doble clic, dos pestañas), la API contesta 409 y no se guarda dos veces.
- **El examen no muestra nada hasta el final**, ni siquiera dibujo por dibujo: si la red fallara
  con tus 7 y lo vieras, empezarías a dibujarlos distinto y el acierto saldría inflado. La
  corrección aparece al terminar, como en la escuela. Durante el examen la página ni siquiera le
  pide predicciones a la red.
- **"Tu letra" usa solo los dibujos del examen con la red y las perillas actuales.** Los del modo
  libre se muestran aparte, como contraste: con las barras a la vista, uno corrige el trazo hasta
  que acierta y ese acierto sale inflado.
- **Acierto por número en MNIST:** `train.py` lo guarda en la ficha de la red
  (`test_acc_by_digit`). A `models/cnn.pt` se le suma una sola vez, sin reentrenar (mismos pesos).
- **Sin base, sin guardar:** `create_app(lens, cfg, store=None)` deja la app de la etapa 4 tal
  cual (para la demo online de la etapa 6, que no guarda dibujos de desconocidos).
- **Docker:** `python:3.13-slim`, PyTorch solo CPU, usuario sin permisos de administrador,
  `requirements-docker.txt` con las mismas versiones que `requirements.txt` (un test lo vigila).
  Se publica en `127.0.0.1:8000` de la compu, no en toda la red de la casa.
- **`serve.py` no importa matplotlib** (los formatos de números pasan a `digits/text.py`): así la
  imagen de Docker no lo necesita.

## Review Focus
1. **SQL seguro:** todos los valores viajan como parámetros (`?`), nunca pegados al texto de la
   consulta. Test con un texto malicioso en los trazos.
2. **El examen no se infla ni se duplica:** posición vieja o examen terminado = 409; durante el
   examen la API no devuelve lo que dijo la red. Tests en la tarea 3.
3. **El boletín no mezcla redes:** dibujos con otra versión de la red u otras perillas no cuentan.
   Test en la tarea 2.
4. **`query.py` no puede romper la base:** se abre de solo lectura. Test en la tarea 5.
5. **Docker publica solo en esta compu** y la base queda en un volumen. Verificado a mano.

---

### Tarea 1: la ficha de la red (versión y acierto por número)
**Archivos:** crear `digits/text.py`; modificar `digits/report.py`, `digits/lens.py`, `train.py`,
`serve.py`, `models/cnn.pt`; tests `test_p02_lens.py`, `test_p02_train.py`.
- [x] Tests: `test_version_is_the_file_fingerprint` (12 caracteres, cambia si cambia el archivo),
  `test_describe_has_digit_scores` (10 números de 0 a 1 o `None` si la ficha no los trae),
  `test_train_saves_digit_scores`.
- [x] Implementar; `serve.py` importa los formatos de `digits/text.py`.
- [x] Sumarle `test_acc_by_digit` a `models/cnn.pt` evaluando con el test de MNIST (mismos pesos;
  el total tiene que dar el 99,15% guardado). Commit.

### Tarea 2: la base (`digits/schema.sql`, `digits/db.py`)
**Produce:** `Setup` (model, center_drawing, pen_ratio), `Store(path)` con `save_drawing`,
`start_exam`, `exam`, `answer_exam`, `count`; `report(conn, setup, mnist)`; `exam_plan(per_digit,
rng)`; `ExamConflict`; las consultas como constantes (`SQL_OVERALL`, `SQL_BY_DIGIT`,
`SQL_CONFUSIONS`, `SQL_MISTAKES`, `SQL_EXAMS`, `SQL_FREE`). `Config.exam_per_digit = 10`.
- [x] Tests: la base se crea sola (con su carpeta); guardar y leer un dibujo; el plan tiene 10
  de cada número; responder en orden, 409 con posición vieja y con examen terminado; boletín con
  totales, por número (los 10 aunque falten), confusiones ordenadas y errores con su grilla;
  dibujos de otra red o con otras perillas no cuentan; los del modo libre van aparte; un texto
  con `'); DROP TABLE drawings; --` se guarda tal cual.
- [x] Implementar. Commit.

### Tarea 3: la API
**Rutas nuevas:** `POST /api/drawings`, `POST /api/exams`, `GET /api/exams/{id}`,
`POST /api/exams/{id}/answers`, `GET /api/report`; `/api/model` suma `version`,
`test_acc_by_digit`, `saving` y `exam_per_digit`.
- [x] Tests con `TestClient` y una base temporal: guardar en modo libre; examen completo (chico,
  con `exam_per_digit=1`) con la corrección recién al final; 409; 404 de examen inexistente;
  boletín; sin base (`store=None`) las rutas no existen y `saving` es falso.
- [x] `serve.py --db RUTA` y `--host`. Commit.

### Tarea 4: la página
- [x] Dirección con frontend-design (y dataviz para el boletín): pestañas de cuaderno "Dibujar",
  "Examen" y "Tu letra"; en "Dibujar", la fila "¿Acertó? Sí / No, era el …" (teclas Enter y
  0-9); en "Examen", el número pedido escrito grande, la grilla de 100 cuadraditos que se llena en
  lápiz y la corrección al final (azul acertó, naranja erró); en "Tu letra", tu acierto contra el
  de MNIST, una fila por número con la marca de MNIST, las confusiones con los dibujos errados y
  la consulta SQL de cada bloque a la vista.
- [x] Verificar en el navegador: un examen chico entero, guardar y corregir en libre, el boletín;
  capturas de escritorio y celular; consola sin errores. Commit.

### Tarea 5: `rescore.py` y `query.py`
- [x] `rescore.py [--db] [--model] [--set]`: corrige los dibujos del examen dos veces (la app de
  fábrica y la variante) y muestra las dos columnas lado a lado. Sobre una copia en memoria: la
  base no se toca. Tests con una base temporal.
- [x] `query.py [--db] [consulta]`: sin consulta, una consola (Enter vacío para salir); muestra la
  tabla, las grillas como `<784 bytes>`; solo lectura. Tests.
- [x] Botones en `launch.json`. Commit.

### Tarea 6: Docker
- [x] `Dockerfile`, `.dockerignore`, `requirements-docker.txt`; test de versiones iguales.
- [x] `docker build` y `docker run -p 127.0.0.1:8000:8000 -v digit-lens-data:/data`: la página
  anda, se guarda un dibujo, se borra el contenedor y el dibujo sigue. Anotar tamaño y arranque.
  Commit.

### Tarea 7: tour y PR
- [x] `docs/tour-etapa-5.md` (una ficha por pieza, capturas, 2 o 3 perillas).
- [x] `python -m pytest -q` y `ruff check .` en verde; revisión con el agente `revisor`.
- [ ] Exportar a `publico/digit-lens` en la rama `etapa-5`, PR con la revisión como comentarios;
  merge solo con el OK de Lucas.
