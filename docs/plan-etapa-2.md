# Etapa 2: entrenar la red simple y la convolucional con MNIST (plan de implementación)

> **Para agentes:** usar superpowers:executing-plans (ejecución nativa, como en la etapa 1)
> tarea por tarea. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** entrenar en la RTX 2060 las dos redes del diseño (la simple, `MLP`, y la
convolucional, `CNN`) con MNIST, y ver con tabla y gráficos cómo baja el error, sube el
acierto, qué números se equivoca, qué busca cada neurona de la red simple y qué cambia con fp16.

**Arquitectura:** `digits/data.py` (bajar MNIST, partirlo, tandas y "dibujos movidos"),
`digits/models.py` (las dos redes), `digits/training.py` (el ciclo de corregir errores por
épocas, quedándose con la mejor en validación) y los gráficos en `digits/report.py`. El programa
`train.py` los une. MNIST entero cabe en la memoria de la GPU (55.000 imágenes de 28×28 en
bytes = 43 MB): se sube una vez y las tandas se arman ahí mismo, sin `DataLoader` (más rápido y
sin el problema de los procesos en Windows).

**Stack:** Python 3.13, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132 (solo para bajar MNIST),
matplotlib 3.11, pytest. Sin dependencias nuevas.

**Spec:** `proyectos/p02_numeros/docs/diseno.md` (sección "Cómo funciona": Datos, Red simple,
Red convolucional, Entrenamiento).

## Restricciones globales
- Todo dentro de `proyectos/p02_numeros/` (autocontenido). Nada importa del Proyecto 1.
- Perillas solo en `Config`, con `--set campo=valor`. Semillas fijas (`torch.manual_seed` y
  `torch.Generator` sembrados). Rutas con `pathlib`.
- MNIST en `data/mnist/`, checkpoints en `checkpoints/p02/`, corridas en `runs/p02/<red>/`
  (relativas a donde se corre, fuera de git).
- 60.000 de entrenamiento → 55.000 para entrenar y 5.000 de validación (partición fija por
  semilla). La red que se guarda es la de la época con mejor acierto en validación. Los 10.000
  de test se usan solo para el número final.
- Tests en CPU y sin internet: nunca bajan MNIST, usan dígitos de mentira (fixture
  `fake_mnist` en `conftest.py`). Los que necesitan la GPU se saltean solos sin CUDA. Todo el
  Proyecto 2 en menos de un minuto.
- fp16 con mixed precision (`torch.autocast` + `torch.amp.GradScaler`), nunca bf16. En CPU,
  `use_amp` se ignora sin error.
- Código en inglés; comentarios, docstrings y mensajes en castellano. Ruff limpio. Commits en
  castellano.
- Gráficos con el skill de dataviz y la paleta de `theme.py` (papel, tinta, acento birome);
  azul suma y naranja resta, como en el Proyecto 1. Cada gráfico se revisa con una captura.

## Review Focus
1. Sin internet (o con el espejo de MNIST caído): mensaje en castellano que diga qué se quiso
   bajar, cuánto pesa y a dónde, no un traceback de torchvision. Test en la tarea 2.
2. Guardar "la mejor época" por referencia: si la foto de los pesos comparte memoria con la red,
   las épocas siguientes la pisan (la lección del `.copy()`). Test en la tarea 4.
3. `--set use_amp=false` leído como verdadero (`bool("false")` da `True` en Python). Test en la
   tarea 1.
4. Una tanda que no divide justo a los datos (o más grande que ellos): cada imagen se ve una
   vez por época, ni se pierde la última tanda ni se repite nada. Test en la tarea 2.
5. fp16 que da errores infinitos o NaN sin avisar: con `GradScaler` el error sigue bajando y es
   finito. Test con la GPU en la tarea 4.

---

### Tarea 1: las perillas de la etapa 2

**Archivos:** modificar `digits/config.py`; test `tests/test_p02_config.py`

**Interfaces:**
- Produce: en `Config`, `model: str = "mlp"` (`"mlp"` o `"cnn"`), `hidden_size: int = 128`
  (neuronas de la red simple: 784·128 + 128 + 128·10 + 10 = 101.770 números),
  `conv1_channels: int = 8`, `conv2_channels: int = 16`, `epochs: int = 10`,
  `batch_size: int = 128`, `lr: float = 0.001`, `use_amp: bool = True`, `augment: bool = False`,
  `max_shift: int = 2` (píxeles), `max_rotation: float = 10.0` (grados), `val_size: int = 5000`,
  `train_limit: int = 0` (0 = todas), `test_shift: int = 3` (píxeles del examen corrido).
- Produce: `MODELS = ("mlp", "cnn")`. `with_overrides` acepta para los `bool`: true/false,
  sí/si/no, 1/0 (sin importar mayúsculas).

- [ ] **Paso 1: tests que fallan:** `test_stage2_defaults` (los valores de arriba),
  `test_bool_knob_parses_false` (`use_amp=false`, `use_amp=no` y `use_amp=0` → `False`;
  `augment=sí` → `True`), `test_bool_knob_rejects_garbage` (`use_amp=talvez` → "sí o no"),
  `test_rejects_invalid_stage2_values` (`model=rnn` nombra "mlp" y "cnn"; `epochs=0`,
  `batch_size=0`, `hidden_size=0`, `lr=0`, `val_size=0`, `train_limit=-1`, `test_shift=7`,
  `max_shift=7`, `max_rotation=46` → `ValueError`).
- [ ] **Paso 2:** fallan. **Paso 3:** implementar (validación en `__post_init__`).
- [ ] **Paso 4:** pasan. **Commit:** "P2 etapa 2: las perillas de entrenamiento".

### Tarea 2: los datos (MNIST, partición, tandas y dibujos movidos)

**Archivos:** crear `digits/data.py`; modificar `conftest.py` (fixture `fake_mnist`); test
`tests/test_p02_data.py`

**Interfaces:**
- Produce: `Split` (dataclass): `images: torch.Tensor` (uint8, `[N, 28, 28]`),
  `labels: torch.Tensor` (int64, `[N]`); `len(split)`; `split.to(device) -> Split`.
- Produce: `Mnist` (dataclass): `train: Split`, `val: Split`, `test: Split`.
- Produce: `split_mnist(train_images, train_labels, test_images, test_labels, cfg) -> Mnist`:
  baraja con `torch.Generator().manual_seed(cfg.seed)`, aparta `cfg.val_size` para validación y,
  si `cfg.train_limit > 0`, se queda con esa cantidad para entrenar.
- Produce: `load_mnist(cfg, root: Path = DATA_DIR, download: bool = True) -> Mnist` con
  `DATA_DIR = Path("data/mnist")`: usa `torchvision.datasets.MNIST(...).data/.targets`; si no
  puede (sin internet, o `download=False` sin archivos), `RuntimeError` en castellano.
- Produce: `to_inputs(images: Tensor) -> Tensor`: uint8 `[N, 28, 28]` → float `[N, 1, 28, 28]`
  entre 0 y 1 (como los sensores de los autos).
- Produce: `batches(n: int, batch_size: int, generator: torch.Generator | None) -> Iterator[Tensor]`:
  índices en tandas; con `generator`, en orden al azar; la última tanda puede ser más chica.
- Produce: `move(x: Tensor, angles: Tensor, shifts: Tensor) -> Tensor`: gira (grados, `[N]`) y
  corre (píxeles, `[N, 2]` como x, y; x a la derecha, y hacia abajo) cada imagen de
  `[N, 1, 28, 28]`, rellenando con negro (`affine_grid` + `grid_sample`).
- Produce: `random_moves(x, max_shift: int, max_rotation: float, generator) -> Tensor` y
  `shifted(x, pixels: int, generator) -> Tensor` (cada imagen, `pixels` hacia uno de los cuatro
  costados al azar). Los números al azar salen de un generador en CPU: mismo resultado en CPU
  y GPU.
- Produce (fixture): `fake_mnist` → `Mnist` con dígitos de mentira: la clase k es un cuadrado
  claro de 6×6 en una posición propia, más ruido (600 para entrenar, 200 de validación, 200 de
  test). Aprendibles en 2 épocas.

- [ ] **Paso 1: tests que fallan:** `test_split_sizes_and_no_overlap` (55.000/5.000 con
  imágenes numeradas: ningún índice en los dos lados), `test_split_is_repeatable` (misma
  semilla, misma partición; otra semilla, otra), `test_train_limit_keeps_validation`,
  `test_to_inputs_range_and_shape`, `test_batches_cover_everything_once` (n=1000,
  batch_size=128 y batch_size=5000: cada índice una vez, la última tanda de 104),
  `test_move_shifts_one_pixel_exactly` (un píxel prendido en (10, 12) corrido (2, −3) queda en
  (7, 14), con el mismo brillo), `test_moves_with_zero_change_nothing`,
  `test_shifted_moves_ink` (la imagen cambia y conserva casi toda la tinta),
  `test_load_without_files_explains` (`download=False` en carpeta vacía → "MNIST" en el
  mensaje).
- [ ] **Paso 2:** fallan. **Paso 3:** implementar.
- [ ] **Paso 4:** pasan. **Commit:** "P2 etapa 2: MNIST, tandas y dibujos movidos".

### Tarea 3: las dos redes

**Archivos:** crear `digits/models.py`; test `tests/test_p02_models.py`

**Interfaces:**
- Produce: `MLP(hidden_size: int)`: `hidden = nn.Linear(784, hidden_size)`, ReLU,
  `out = nn.Linear(hidden_size, 10)`. `model.hidden.weight` (`[hidden_size, 784]`) es lo que
  busca cada neurona.
- Produce: `CNN(conv1_channels: int, conv2_channels: int)`: `conv1` 3×3 con relleno, ReLU,
  `MaxPool2d(2)` (28→14), `conv2` igual (14→7), `out = nn.Linear(conv2_channels·7·7, 10)`.
  Capas comunes (exportable a ONNX en la etapa 4).
- Produce: `build_model(cfg) -> nn.Module` y `count_parameters(model) -> int`.

- [ ] **Paso 1: tests que fallan:** `test_mlp_shape_and_size` (`[5, 1, 28, 28]` → `[5, 10]`;
  101.770 números con 128), `test_cnn_shape` (`[5, 1, 28, 28]` → `[5, 10]`),
  `test_build_model_picks_by_name`.
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan.
  **Commit:** "P2 etapa 2: la red simple y la convolucional".

### Tarea 4: entrenar corrigiendo errores

**Archivos:** crear `digits/training.py`; test `tests/test_p02_training.py`

**Interfaces:**
- Consume: `Config`, `pick_device`, `Mnist`, `to_inputs`, `batches`, `random_moves`,
  `shifted`, `build_model`.
- Produce: `EpochStats` (dataclass): `epoch: int`, `train_loss: float`, `train_acc: float`,
  `val_loss: float`, `val_acc: float`, `seconds: float` (aciertos entre 0 y 1).
- Produce: `TrainResult` (dataclass): `model: nn.Module` (con los pesos de la mejor época, en
  modo evaluación), `history: list[EpochStats]`, `best_epoch: int`, `test_acc: float`,
  `shifted_acc: float`, `test_predictions: Tensor` (CPU), `device: torch.device`,
  `use_amp: bool` (si de verdad se usó fp16).
- Produce: `snapshot(model) -> dict[str, Tensor]` (copia en CPU, no referencia) y
  `evaluate(model, split, device, use_amp) -> tuple[float, float, Tensor]` (error, acierto,
  predicciones; en tandas de 1.000 y sin calcular correcciones).
- Produce: `fit(cfg, data: Mnist, on_epoch: Callable[[EpochStats], None] | None = None) -> TrainResult`:
  Adam con `cfg.lr`, error = `cross_entropy`, fp16 solo si `cfg.use_amp` y hay CUDA; con
  `cfg.augment`, cada tanda pasa por `random_moves`. Al final carga la mejor foto (empate: la
  primera) y mide test y test corrido (`cfg.test_shift`).

- [ ] **Paso 1: tests que fallan:** `test_fit_learns_fake_digits` (mlp y cnn, 3 épocas en
  CPU: acierto de validación > 0,9 y el error de entrenamiento baja),
  `test_snapshot_is_a_copy` (cambiar los pesos después no cambia la foto),
  `test_keeps_the_best_epoch` (`on_epoch` ve todas las épocas; `best_epoch` es la de mayor
  `val_acc` y la red devuelta da ese acierto en validación), `test_amp_ignored_on_cpu`
  (`use_amp=True` con `device=cpu` → `result.use_amp is False`), `test_fit_is_repeatable`
  (misma semilla, misma historia), `test_augment_runs`; con la GPU:
  `test_amp_on_gpu_learns_and_stays_finite`.
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. **Paso 4:** pasan.
  **Commit:** "P2 etapa 2: entrenar corrigiendo errores".

### Tarea 5: el programa `train.py` y sus gráficos

**Archivos:** crear `train.py`; modificar `digits/report.py`, `digits/theme.py`,
`.vscode/launch.json` (raíz); test `tests/test_p02_train.py`

**Interfaces:**
- Consume: `Config.with_overrides`, `load_mnist`, `fit`, `count_parameters`.
- Produce: `save_training_chart(history: list[EpochStats], best_epoch: int, path: Path, title: str)`:
  dos paneles, "Error" y "Acierto", entrenamiento en gris y validación en el acento, con la
  mejor época marcada. Se regraba al final de cada época (se puede mirar mientras entrena).
- Produce: `save_mistakes_gallery(images: Tensor, predictions: Tensor, labels: Tensor, path: Path, limit: int = 40)`:
  los números de test errados, con "dijo 3 · era 5".
- Produce: `save_neurons_gallery(weights: Tensor, path: Path, count: int = 24)`: los pesos de
  las primeras neuronas de la red simple como imágenes de 28×28, azul suma y naranja resta.
- Produce: `theme.NEGATIVE` (naranja, validado con el script de dataviz).
- Produce: `train.main(argv: list[str] | None = None, data: Mnist | None = None) -> TrainResult`:
  imprime la ficha (red, cantidad de números, dispositivo, fp16), una fila por época y el
  resumen (mejor época, acierto en test y en test corrido, tiempo). Guarda en
  `runs/p02/<red>/`: `historia.csv`, `entrenamiento.png`, `errores.png` y `neuronas.png` (solo
  la red simple); y `checkpoints/p02/<red>.pt` con `state_dict`, la `Config` y el acierto.

- [ ] **Paso 1: tests que fallan:** `test_train_saves_everything` (con `fake_mnist`, mlp,
  `epochs=2`, `device=cpu`: existen el CSV con 2 filas, los tres PNG y el checkpoint, que se
  carga con `torch.load(..., weights_only=True)`), `test_cnn_has_no_neurons_gallery`,
  `test_prints_epochs_and_summary` (con `capsys`: "época", "test" y "%"),
  `test_bad_knob_exits_cleanly` (`--set model=rnn` → `SystemExit` con el mensaje).
- [ ] **Paso 2:** fallan. **Paso 3:** implementar; gráficos con el skill de dataviz.
- [ ] **Paso 4:** pasan. Botones en `launch.json`: "Números: entrenar la red simple",
  "Números: entrenar la convolucional" y "Números: entrenar con perillas (--set)".
  **Commit:** "P2 etapa 2: train.py con gráficos y galerías".

### Tarea 6: verificación y entrenamiento de verdad
- [ ] `ruff check .` y `ruff format --check .` limpios; `python -m pytest -q` (todo el taller)
  pasa; los tests del Proyecto 2 tardan menos de un minuto.
- [ ] `python proyectos/p02_numeros/train.py` y `... --set model=cnn` en la RTX 2060: anotar
  acierto, tiempo y examen corrido de cada red para el tour y el README. Meta: la CNN pasa el
  99% en test; si no, ajustar tamaños o épocas y decirlo.
- [ ] Revisar cada gráfico con una captura. Revisión con el agente `revisor` y arreglos.
