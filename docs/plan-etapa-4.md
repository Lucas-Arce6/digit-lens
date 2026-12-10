# Etapa 4: la app donde dibujás y ves lo que ve la red (plan de implementación)

> **Para agentes:** ejecución nativa tarea por tarea, como en las etapas 1 a 3. Los pasos usan
> casillas (`- [ ]`) para seguir el avance.

**Objetivo:** una página servida con FastAPI donde Lucas dibuja un número con el mouse, el lápiz
o el dedo, y mientras dibuja ve lo que ve la red: la imagen de 28×28 que recibe, una barra de
confianza por número y qué lupitas se encienden en las dos capas de la red convolucional.

**Arquitectura:** el navegador manda los **trazos** (las coordenadas de cada trazo) y el servidor
hace todo lo demás en Python, una sola vez: `digits/preprocess.py` redibuja los trazos como un
número de MNIST (recortado, achicado a 20×20, centrado por su centro de peso en 28×28),
`digits/lens.py` carga la red y devuelve la respuesta con las lupitas, y `app/main.py` (FastAPI)
solo traduce entre HTTP y esas dos piezas. La página (`app/static/`) es HTML, CSS y JavaScript a
mano, sin compilar.

**Stack:** PyTorch 2.15.0+cu132 (la app corre la red en CPU), FastAPI 0.166.0, uvicorn 0.56.0,
httpx 0.29.0 (solo para los tests), Pillow 13.0.0 (ya estaba; pasa a la lista). Las tres nuevas
las aprobó Lucas con el diseño.

**Spec:** `docs/diseno.md` (secciones "Cómo funciona", "La app" y "Dirección visual").

## Restricciones de todo el proyecto
- Carpeta autocontenida `proyectos/p02_numeros/`: no importa nada del Proyecto 1.
- Perillas en `Config` (`digits/config.py`); semillas fijas; rutas con `pathlib`.
- Nombres de código en inglés; comentarios y docstrings en castellano.
- Tests en CPU, sin internet, todo el Proyecto 2 en menos de un minuto; nombres `test_p02_*.py`.
- La red se carga con `torch.load(..., weights_only=True)`; los pesos de la app pesan menos de 1 MB.
- Frontend sin framework ni compilación. Nada de "IA genérica" (fondo oscuro con neón, degradés
  violetas, tablero de plantilla): cuaderno cuadriculado, tinta azul birome, un solo acento.
- Página en castellano e inglés según el idioma del navegador, con botón para cambiar.
- Se dibuja con pointer events (mouse, lápiz y dedo).
- Nada público. El PR va al repo privado `digit-lens` y se mergea con el OK de Lucas.

## Decisiones (lo que el diseño dejó para quien construye)
- **Qué viaja:** los trazos, no una imagen. `{"width": 280, "height": 280, "strokes": [[[x, y],
  ...], ...]}` en píxeles del lienzo. Pesan poco y dejan redibujar el número con un **grosor de
  trazo proporcional a su tamaño**: un número dibujado chico con una birome gruesa no queda
  hecho un borrón (el problema que el centrado solo no arregla). La perilla es `pen_ratio`.
- **El preparado:** los trazos se dibujan 4 veces más grandes que el destino (el número entra
  en 80×80) y se achican a 20×20 promediando cada bloque (`BOX`): cada cuadradito de la grilla
  es "cuánta tinta cayó adentro", de ahí los bordes grises como en MNIST. Después se pega en
  28×28 con el centro de peso en el medio, sin dejar que se salga.
- **El centrado se puede apagar** (`center_drawing=no`): entonces el lienzo entero se achica a
  28×28 tal cual, y un número chico en una esquina queda chico y en la esquina.
- **Respuesta chica:** la imagen de 28×28 y las lupitas viajan como bytes de 0 a 255 en base64
  (las 16 lupitas de 28×28 y las 32 de 14×14 son 18.816 números: unos 25 KB contra unos 65 KB
  como lista). Cada capa se escala por su lupita más encendida: una lupita apagada se ve apagada.
- **Ritmo:** la página pide una predicción como mucho cada 150 ms mientras dibujás, nunca dos a
  la vez (si hay una en viaje, espera y manda la última), y siempre al soltar el trazo.
- **La red de la app:** la receta medida en la etapa 2 (lupitas 16/32, dibujos movidos,
  `lr=0.003`, 20 épocas: 99,15% en test y 97,35% corrido). Viaja en `models/cnn.pt`. La app la
  corre en CPU: tarda milisegundos, arranca sin la GPU y es lo que va a usar Docker.
- **Solo la convolucional:** la app muestra lupitas; un archivo de la red simple frena al
  arrancar con un mensaje claro.

## Review Focus
1. **Chico, grande o en una esquina:** el mismo número dibujado de esos tres modos da casi la
   misma grilla de 28×28 y el mismo número. Test en la tarea 2.
2. **Dibujos raros:** vacío, un solo toque, un trazo de un punto o todos los puntos iguales no
   rompen nada: vacío responde 422 con un mensaje; un toque da una respuesta válida. Tests en
   las tareas 2 y 4.
3. **Pedidos abusivos:** 100.000 puntos, `NaN`, lienzo de tamaño 0 o gigante responden 422 al
   toque, sin colgar el servidor. Test en la tarea 4.
4. **Lo mismo que en el entrenamiento:** la app le da a la red exactamente lo que le daba
   `to_inputs` (0 a 1, tinta clara sobre fondo oscuro). Test en la tarea 3.
5. **Archivo de red equivocado:** si falta `models/cnn.pt` o es de la red simple, `serve.py`
   sale con un mensaje en castellano, no con un traceback. Test en la tarea 4.

---

### Tarea 1: la red de la app
**Archivos:** modificar `digits/models.py`, `train.py`, `.gitignore` (raíz del taller),
`.vscode/launch.json`; crear `models/cnn.pt`; tests `tests/test_p02_models.py`,
`tests/test_p02_train.py`.

**Produce:** `CNN.forward_maps(x) -> tuple[Tensor, Tensor, Tensor]` (puntajes `[N, 10]`, lupitas
de la capa 1 `[N, c1, 28, 28]` y de la capa 2 `[N, c2, 14, 14]`, después del ReLU y antes de
achicar); el checkpoint con `state_dict`, `config`, `test_acc` y `shifted_acc`.

- [ ] Tests: `test_forward_maps_matches_forward` (mismos puntajes que `forward`, formas de las
  dos capas, nada negativo) y `test_train_saves_where_out_says` (`--out modelos/x.pt` guarda ahí,
  con `shifted_acc` entre 0 y 1, y no en `checkpoints/`).
- [ ] Verlos fallar; implementar `forward_maps` (y `forward` que la use) y `train.py --out`.
- [ ] Entrenar la receta en la GPU con `--out proyectos/p02_numeros/models/cnn.pt`; anotar el
  acierto. Excepción `!proyectos/p02_numeros/models/*.pt` en el `.gitignore` del taller.
- [ ] Botón "Números: entrenar la red de la app" en `launch.json`. Tests en verde y commit.

### Tarea 2: preparar el dibujo (`digits/preprocess.py`)
**Archivos:** crear `digits/preprocess.py`; modificar `digits/config.py`; tests
`tests/test_p02_preprocess.py`, `tests/test_p02_config.py`.

**Produce:**
- `Config.center_drawing: bool = True` y `Config.pen_ratio: float` (grosor del trazo / lado
  más largo del número; valor medido en los "1" de MNIST, entre 0,02 y 0,5 o error).
- `class EmptyDrawing(ValueError)`.
- `prepare_strokes(strokes: list[list[tuple[float, float]]], width: int, height: int, cfg:
  Config) -> np.ndarray` (uint8 `[28, 28]`, tinta 255 sobre fondo 0). Sin puntos:
  `EmptyDrawing`.
- `prepare_image(ink: np.ndarray) -> np.ndarray`: cualquier imagen de tinta (uint8, tinta
  clara) recortada, achicada a 20×20 y centrada en 28×28. La usa `prepare_strokes`.
- Constantes `SIDE = 28`, `BOX = 20`, `SUPERSAMPLE = 4`.

- [ ] Tests: `test_output_is_mnist_shaped` (28×28, uint8, máximo 255); `test_fits_in_20_box`
  (lado más largo de la tinta entre 19 y 20); `test_center_of_mass_in_the_middle` (a menos de
  1 píxel del centro); `test_small_big_and_corner_look_the_same` (una "L" dibujada de 40 px en
  una esquina, de 250 px en el medio y de 120 px corrida: las grillas difieren en menos de 10
  de 255 en promedio); `test_pen_scales_with_the_drawing` (la misma "L" chica y grande da casi
  la misma cantidad de tinta); `test_empty_drawing_raises` (sin trazos y con trazos vacíos);
  `test_single_tap_is_valid` (un punto y todos los puntos iguales: 28×28 con tinta, sin
  error); `test_center_off_keeps_the_corner` (con `center_drawing=False`, un número en la
  esquina de arriba a la izquierda deja la tinta ahí y el resto vacío);
  `test_prepare_image_roundtrip` (un dígito de mentira de MNIST agrandado 10 veces y pegado en
  un lienzo de 280 vuelve a parecerse al original: diferencia promedio chica).
- [ ] Tests de `Config`: `pen_ratio` fuera de rango y la lectura de `center_drawing=no`.
- [ ] Verlos fallar, implementar, verlos pasar. Commit.

### Tarea 3: la lupa (`digits/lens.py`)
**Archivos:** crear `digits/lens.py`; test `tests/test_p02_lens.py`.

**Consume:** `CNN.forward_maps`, `to_inputs` de `digits/data.py`, el checkpoint de la tarea 1.

**Produce:**
- `@dataclass(frozen=True) class Look`: `digit: int`, `confidences: np.ndarray` (10, suman 1),
  `image: np.ndarray` (uint8 28×28), `maps: tuple[np.ndarray, ...]` (uint8 `[c1, 28, 28]` y
  `[c2, 14, 14]`, cada capa escalada por su máximo; toda en 0 si la capa no se encendió).
- `class Lens` con `Lens.load(path: Path) -> Lens` (frena con `ValueError` en castellano si
  falta el archivo o no es de la convolucional), `look(image) -> Look`, `kernels() ->
  np.ndarray` (`[c1, 3, 3]`, de -1 a 1 dividiendo por el mayor en valor absoluto) y
  `describe() -> dict` (modelo, números ajustables, `test_acc`, `shifted_acc`, lupitas por capa
  y lado de cada capa).

- [ ] Tests (con una CNN chica guardada en la carpeta temporal): `test_look_matches_the_model`
  (mismo número y confianzas que la red con `to_inputs`: Review Focus 4);
  `test_confidences_sum_to_one`; `test_maps_shapes_and_range`; `test_blank_layer_is_zeros`;
  `test_missing_file_message`; `test_mlp_checkpoint_is_rejected`; `test_kernels_in_range`;
  `test_shipped_model_reads_a_line_as_one` (con `models/cnn.pt`: un trazo vertical preparado
  con `prepare_strokes` da 1, y un círculo da 0).
- [ ] Verlos fallar, implementar, verlos pasar. Commit.

### Tarea 4: la API y `serve.py`
**Archivos:** crear `app/__init__.py`, `app/main.py`, `serve.py`; modificar `requirements.txt`,
`.vscode/launch.json`; tests `tests/test_p02_app.py`, `tests/test_p02_serve.py`.

**Consume:** `prepare_strokes`, `EmptyDrawing`, `Lens`.

**Produce:** `create_app(lens: Lens, cfg: Config) -> FastAPI` con:
- `GET /`: la página (`app/static/`, montada al final con `StaticFiles(html=True)`).
- `GET /api/model`: `lens.describe()`, `kernels` como listas y `center_drawing`.
- `POST /api/predict`: recibe `Drawing` (`width` y `height` de 1 a 4096, `strokes` como mucho
  200 trazos y 5.000 puntos en total, coordenadas finitas) y devuelve `{"digit", "confidences",
  "image", "layers": [{"name", "channels", "side", "data"}]}` (`image` y `data` en base64).
  Dibujo vacío: 422 con `detail` "empty drawing".
- `serve.py [--model RUTA] [--port 8000] [--no-browser] [--set perilla=valor]`: carga la red,
  imprime la dirección (`http://127.0.0.1:8000`), abre el navegador y levanta uvicorn en
  127.0.0.1. Errores de perilla o de modelo: `SystemExit` con "No pude arrancar la app: ...".

- [ ] Tests de la API con `TestClient`: `test_page_is_served`, `test_model_info`,
  `test_predict_returns_everything` (base64 que se decodifica a 784 bytes y a
  canales × lado × lado por capa; confianzas que suman 1), `test_empty_drawing_is_422`,
  `test_too_many_points_is_422`, `test_nan_and_bad_size_are_422`, `test_single_tap_is_200`.
- [ ] Tests de `serve.py` (sin levantar el servidor: `uvicorn.run` reemplazado):
  `test_serve_starts_with_the_shipped_model`, `test_missing_model_exits_cleanly`,
  `test_bad_knob_exits_cleanly`, `test_knob_reaches_the_app` (`center_drawing=no` aparece en
  `/api/model`).
- [ ] Verlos fallar, implementar, verlos pasar. `requirements.txt` con versiones fijas. Botones
  "Números: la app" y "Números: la app con perillas (--set)". Commit.

### Tarea 5: la página (`app/static/`)
**Archivos:** crear `app/static/index.html`, `styles.css`, `app.js` y `fonts/` (fuente libre
OFL con su licencia).

**Consume:** `GET /api/model` y `POST /api/predict` de la tarea 4.

- [ ] Dirección visual con el skill frontend-design: hoja de cuaderno cuadriculado, el trazo en
  tinta azul, "lo que ve la red" como 28×28 cuadraditos de la misma cuadrícula, barras 0-9 hechas
  "con regla" y un solo acento para el número elegido, lupitas como fichas chicas (y los
  pesos 3×3 de cada lupita de la capa 1 en azul y naranja, como las neuronas de la etapa 2).
- [ ] Dibujo con pointer events (`touch-action: none`, captura del puntero), botón Borrar,
  botón ES/EN, ritmo de 150 ms con un solo pedido en viaje y respuestas viejas descartadas,
  aviso si el servidor no contesta.
- [ ] Verificar en el navegador con la app levantada: dibujar con eventos de puntero un 1, un 7
  y un 0, capturas de escritorio y de celular (375 px), consola sin errores. Commit.

### Tarea 6: medir, tour y PR
- [ ] Medir en la GPU el preparado con dígitos de MNIST de test redibujados chicos, grandes y en
  una esquina, con y sin centrado; anotarlo en `docs/tour-etapa-4.md` (una ficha por pieza,
  captura de la app y 2 o 3 perillas para tocar).
- [ ] `python -m pytest -q` y `ruff check .` en verde; revisión con el agente `revisor`;
  arreglar lo importante.
- [ ] Exportar a `publico/digit-lens` en la rama `etapa-4`, PR con la revisión como
  comentarios; merge solo con el OK de Lucas.
