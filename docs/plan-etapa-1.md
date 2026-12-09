# Etapa 1: PyTorch con la GPU (plan de implementación)

> **Para agentes:** usar superpowers:executing-plans (ejecución nativa, como en el Proyecto 1)
> tarea por tarea. Los pasos usan casillas (`- [ ]`) para seguir el avance.

**Objetivo:** PyTorch con CUDA instalado en el `.venv`, un informe de la GPU y una carrera que
muestra cuánto más rápido hace la RTX 2060 la misma cuenta grande que la CPU, en fp32 y en fp16.

**Arquitectura:** paquete `digits/` con la lógica (perillas, elegir dispositivo, carrera) y un
programa `gpu_check.py` que la usa, imprime una tabla y guarda un gráfico. Sin red neuronal
todavía: la cuenta de la carrera (multiplicar dos planillas grandes de números) es la misma que
hace una red por dentro, millones de veces.

**Stack:** Python 3.13, PyTorch 2.15.0+cu132, torchvision 0.29.2+cu132 (se usa desde la etapa
2, se instala ahora para fijar la pareja de versiones), matplotlib 3.11, pytest.

**Spec:** `proyectos/p02_numeros/docs/diseno.md`

## Restricciones globales
- Todo dentro de `proyectos/p02_numeros/` (autocontenido). Nada importa del Proyecto 1.
- Perillas solo en el dataclass `Config`, con `--set campo=valor` como en el Proyecto 1.
- Semillas fijas. Rutas con `pathlib`. Resultados en `runs/p02/` (relativo a donde se corre).
- Tests `tests/test_p02_<tema>.py`, en CPU y sin internet; los que necesitan la GPU se saltean
  solos sin CUDA (`pytest.mark.skipif(not torch.cuda.is_available(), ...)`).
- Código en inglés; comentarios, docstrings y mensajes al usuario en castellano.
- Ruff limpio (`ruff check .`, `ruff format .`). Mensajes de commit en castellano.
- RTX 2060: fp16 sí, bf16 no (no la hace nativa).

## Lo que más puede fallar sin que lo pruebe ningún test de cada tarea (Review Focus)
1. Medir la GPU sin esperarla: la GPU trabaja "en segundo plano" y el reloj corta antes de que
   termine; da tiempos falsamente chicos. Se espera con `torch.cuda.synchronize()` antes de
   largar y de parar el reloj, y se descartan las primeras vueltas (calentamiento). Test en la
   tarea 3: con `bench_size` el doble, la GPU tarda más (no cero).
2. Una `bench_size` que no entra en la memoria de la GPU (por ejemplo 40000): tiene que dar un
   mensaje claro en castellano que diga cuánta memoria pide y cuánta hay, no un error de CUDA.
   Test en la tarea 3.
3. Correrlo en una compu sin GPU (o con `--set device=cpu`): corre solo la CPU y lo dice, sin
   romperse. Test en la tarea 4.
4. Pedir `--set device=cuda` sin GPU: mensaje claro, no un error de PyTorch. Test en la tarea 2.
5. Una perilla mal escrita o con un valor inválido (`bench_size=0`, `device=gpu`): mensaje que
   diga qué perillas y valores hay. Test en la tarea 1.

---

### Tarea 1: instalar PyTorch, armar la carpeta y las perillas

**Archivos:**
- Crear: `proyectos/p02_numeros/{pyproject.toml, requirements.txt, conftest.py, README.md, LICENSE}`
- Crear: `proyectos/p02_numeros/digits/__init__.py`, `digits/config.py`
- Modificar: `requirements.txt` (raíz): torch y torchvision con el índice `cu132`
- Test: `proyectos/p02_numeros/tests/test_p02_config.py`

**Interfaces:**
- Produce: `Config` (dataclass) con `seed: int = 0`, `device: str = "auto"`
  (`"auto"`, `"cuda"` o `"cpu"`), `bench_size: int = 4096`, `bench_repeats: int = 10`,
  `bench_warmup: int = 3`; `Config.with_overrides(pairs: list[str], base: Config | None = None)
  -> Config`, igual que en el Proyecto 1 (convierte al tipo del valor de fábrica).

- [ ] **Paso 1:** instalar con
  `python -m pip install torch==2.15.0 torchvision==0.29.2 --index-url https://download.pytorch.org/whl/cu132`
  y comprobar: `python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"`
  → `2.15.0+cu132 True NVIDIA GeForce RTX 2060`.
- [ ] **Paso 2:** `requirements.txt` del proyecto con las versiones fijas (primera línea
  `--extra-index-url https://download.pytorch.org/whl/cu132`; numpy, matplotlib, pytest y ruff
  con las versiones del Proyecto 1). `pyproject.toml` como el del Proyecto 1 (nombre
  `digit-lens`). `conftest.py`: cada test parado en su carpeta temporal (copia del Proyecto 1).
  `LICENSE`: la MIT del Proyecto 1. `README.md`: el del repo `digit-lens` (en construcción).
- [ ] **Paso 3: tests que fallan** en `test_p02_config.py`:
  `test_defaults` (los cinco valores de fábrica), `test_override_converts_type`
  (`["bench_size=512"]` → `512` entero), `test_unknown_knob_lists_the_real_ones` (el mensaje
  dice "no existe" y nombra `bench_size`), `test_bad_type_says_what_it_expects`
  (`bench_size=mucho` → "número entero"), `test_rejects_invalid_values` (`bench_size=0`,
  `bench_repeats=0`, `device=gpu` → `ValueError` que nombra los valores válidos).
- [ ] **Paso 4:** `pytest proyectos/p02_numeros -q` → fallan por falta de `digits.config`.
- [ ] **Paso 5:** implementar `digits/config.py` (validación en `__post_init__`).
- [ ] **Paso 6:** los tests pasan. **Commit:** "P2 etapa 1: PyTorch 2.15 con CUDA y las perillas".

### Tarea 2: elegir dispositivo y el informe de la GPU

**Archivos:** crear `digits/device.py`; test `tests/test_p02_device.py`

**Interfaces:**
- Produce: `pick_device(name: str) -> torch.device` (`"auto"` → `cuda` si hay, si no `cpu`;
  `"cuda"` sin GPU → `RuntimeError` en castellano que sugiere `--set device=cpu`).
- Produce: `GpuReport` (dataclass): `torch_version: str`, `cuda_available: bool`,
  `cuda_version: str | None`, `gpu_name: str | None`, `capability: tuple[int, int] | None`,
  `vram_total_gb: float | None`, `vram_free_gb: float | None`, `bf16_native: bool`
  (capacidad 8.0 o más; la 2060 es 7.5 → `False`). `gpu_report() -> GpuReport`.

- [ ] **Paso 1: tests que fallan:** `test_cpu_is_always_available`,
  `test_auto_falls_back_to_cpu` y `test_cuda_without_gpu_explains` (con
  `monkeypatch.setattr(torch.cuda, "is_available", lambda: False)`), `test_report_without_gpu`
  (sin GPU: `gpu_name is None`, `bf16_native is False`), y con la GPU (se saltean sin CUDA):
  `test_report_with_gpu` (nombre no vacío, memoria libre ≤ total, `bf16_native` coincide con
  `capability >= (8, 0)`).
- [ ] **Paso 2:** fallan. **Paso 3:** implementar (memoria con `torch.cuda.mem_get_info`).
- [ ] **Paso 4:** pasan. **Commit:** "P2 etapa 1: elegir la GPU y su informe".

### Tarea 3: la carrera CPU contra GPU

**Archivos:** crear `digits/benchmark.py`; test `tests/test_p02_benchmark.py`

**Interfaces:**
- Consume: `Config`, `pick_device`.
- Produce: `time_matmul(size: int, device: torch.device, dtype: torch.dtype, repeats: int,
  warmup: int, seed: int) -> float` (segundos por multiplicación: la mediana de `repeats`
  vueltas, después de `warmup` vueltas de calentamiento).
- Produce: `RaceResult` (dataclass): `label: str` ("CPU, fp32", "GPU, fp32", "GPU, fp16"),
  `seconds: float`, `tflops: float` (`2 * size**3 / seconds / 1e12`), `speedup: float` (veces
  más rápido que la CPU; la CPU da 1.0). `race(cfg: Config) -> list[RaceResult]`: la CPU
  siempre (es la referencia); las dos de GPU solo si el dispositivo elegido es `cuda`.
- Produce: `half_precision_error(size: int, device: torch.device, seed: int) -> float`: el
  error relativo de multiplicar en fp16 contra fp32 (cuánto se pierde por "medir con regla de
  centímetros en vez de milímetros").
- Produce: `check_fits(size: int, device: torch.device) -> None`: en `cuda`, si las tres
  planillas (`3 * size**2 * 4` bytes) no entran en la memoria libre, `ValueError` en castellano
  con lo que pide, lo que hay y una `bench_size` que sí entra. `race` lo llama antes de correr.

- [ ] **Paso 1: tests que fallan:** `test_time_matmul_cpu_is_positive` (size 64),
  `test_race_without_gpu_has_only_cpu` (monkeypatch sin CUDA → un resultado, "CPU, fp32",
  `speedup == 1.0`), `test_tflops_matches_the_count`; con la GPU (se saltean sin CUDA):
  `test_race_with_gpu_has_three_rows` (size 512, las tres etiquetas en orden),
  `test_bigger_matrix_takes_longer_on_gpu` (size 2048 tarda más que 256: prueba que se espera a
  la GPU), `test_half_precision_error_is_small` (menor que 0.01 y mayor que 0),
  `test_too_big_for_vram_explains` (`check_fits(40000, cuda)` → mensaje con "GB").
- [ ] **Paso 2:** fallan. **Paso 3:** implementar; las planillas al azar se crean en el
  dispositivo con un `torch.Generator` sembrado; en `cuda`, `torch.cuda.synchronize()` antes de
  largar el reloj y antes de pararlo (`time.perf_counter`).
- [ ] **Paso 4:** pasan. **Commit:** "P2 etapa 1: la carrera CPU contra GPU".

### Tarea 4: el programa `gpu_check.py` y su gráfico

**Archivos:** crear `gpu_check.py`, `digits/report.py`, `digits/theme.py`; modificar
`.vscode/launch.json` (raíz); test `tests/test_p02_gpu_check.py`

**Interfaces:**
- Consume: `Config.with_overrides`, `gpu_report`, `race`, `half_precision_error`.
- Produce: `gpu_check.main(argv: list[str] | None = None) -> list[RaceResult]`.
- Produce: `save_race_chart(results: list[RaceResult], path: Path) -> None`: barras
  horizontales de velocidad (TFLOPS), una por corredor, con "×N" al final de cada barra.
- Produce: `digits/theme.py` con los colores de la dirección visual (papel, tinta, tinta
  suave, cuadrícula celeste, acento azul birome). La fuente se elige en la etapa 4.

- [ ] **Paso 1: tests que fallan:** `test_runs_on_cpu_and_saves_chart`
  (`main(["--set", "device=cpu", "--set", "bench_size=64", "--set", "bench_repeats=2"])` → un
  resultado y existe `runs/p02/carrera.png`), `test_prints_report_and_table` (con `capsys`: la
  salida nombra "PyTorch" y "CPU, fp32"), `test_without_gpu_says_so` (monkeypatch sin CUDA y
  `device=auto`: la salida dice que no hay GPU y igual termina), `test_bad_knob_exits_cleanly`
  (`--set bench_size=0` → `SystemExit` con el mensaje, sin traceback).
- [ ] **Paso 2:** fallan. **Paso 3:** implementar. Salida en castellano: informe (versión de
  PyTorch, GPU, memoria, fp16 sí, bf16 no), tabla de la carrera con segundos, TFLOPS y "veces
  más rápido", y el error de fp16. Gráfico siguiendo el skill de dataviz (fondo papel, barras
  en tinta, la más rápida en el acento) y revisado con una captura.
- [ ] **Paso 4:** pasan. Botones en `launch.json`: "Números: probar la GPU" y "Números: probar
  la GPU con perillas (--set)". **Commit:** "P2 etapa 1: gpu_check con tabla y gráfico".

### Tarea 5: verificación
- [ ] `ruff check .` y `ruff format --check .` limpios; `python -m pytest -q` (todo el taller)
  pasa; los tests del Proyecto 2 tardan menos de un minuto.
- [ ] `python proyectos/p02_numeros/gpu_check.py` en la compu de Lucas: anotar la tabla real
  para el tour (y para el README de la etapa 6).
