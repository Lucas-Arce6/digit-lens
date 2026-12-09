# Tour de la etapa 1: PyTorch con la GPU

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![La carrera: la misma cuenta en la CPU y en la RTX 2060](etapa1-carrera.png)

**La idea de la etapa:** una red neuronal es, por dentro, casi todo multiplicar planillas de
números. La CPU (el i7) es un equipo de 6 contadores muy rápidos que saben hacer de todo; la GPU
(la RTX 2060) es un estadio con miles de ayudantes que solo saben sumar y multiplicar, pero
todos a la vez. Para multiplicar planillas grandes, el estadio gana por mucho. Lo medido en tu
compu, con planillas de 4096 × 4096 (137 mil millones de cuentas):

| Corredor | Una cuenta | Veces más rápido |
|---|---|---|
| CPU, fp32 | 343 ms | ×1 |
| GPU, fp32 | 31,5 ms | ×11 |
| GPU, fp16 | 7,7 ms | ×45 |

## 1. El tablero de perillas (`digits/config.py`, `Config`)
- **Qué hace:** como el tablero de un estudio de grabación: todas las perillas del proyecto en un
  solo lugar, con su valor de fábrica. Desde la línea de comandos (o el botón "con perillas" de
  VS Code) se cambian con `--set nombre=valor`, igual que en el Proyecto 1.
- **Recibe → devuelve:** textos como `bench_size=512` → una `Config` con esa perilla cambiada.
- **Perillas de esta etapa:** `device` (dónde se hacen las cuentas), `bench_size` (el lado de las
  planillas), `bench_repeats` (cuántas vueltas se cronometran), `bench_warmup` (vueltas de
  calentamiento), `seed` (la semilla de los números al azar).
- **Síntoma si anda mal:** una perilla mal escrita frena el programa con la lista de las que hay;
  un valor imposible (`bench_size=0`, `device=gpu`) dice qué valores valen. `bench_size` tiene
  techo: 16384 (más grande, la CPU tarda minutos por cuenta).

## 2. El portero (`digits/device.py`, `pick_device`)
- **Qué hace:** decide quién hace las cuentas. Con `auto` (de fábrica) manda al estadio (GPU) si
  PyTorch lo ve, y si no a los 6 contadores (CPU). Con `cuda` exige la GPU; con `cpu`, la CPU.
- **Recibe → devuelve:** la perilla `device` → un "dispositivo" de PyTorch (`cuda` o `cpu`). En
  las etapas que siguen, los datos y la red se mandan a ese dispositivo.
- **Síntoma si anda mal:** si PyTorch se instaló sin CUDA (la versión no termina en `+cu132`), o
  el driver de NVIDIA está roto, `auto` corre todo en la CPU sin quejarse: el entrenamiento de la
  etapa 2 va a tardar 10 veces más. Pedir `--set device=cuda` en ese caso frena con un mensaje
  claro. Es la primera prueba si "anda lento".

## 3. La ficha de la placa (`gpu_report`)
- **Qué hace:** la ficha técnica de la GPU, como el manual de un auto: modelo, generación,
  memoria total y libre, y qué tamaños de número maneja bien.
- **Recibe → devuelve:** nada → una ficha (`GpuReport`). En tu compu: RTX 2060, generación 7.5,
  6 GB de memoria (unos 5 libres: el resto lo usan Windows y otros programas), fp16 sí, bf16 no.
- **Perilla:** ninguna; es solo lectura.
- **Síntoma si anda mal:** memoria libre muy baja (un juego o el navegador usando la placa): en
  la etapa 2 el entrenamiento puede quedarse sin memoria. bf16 en "no" es normal en la 2060
  (llega con la generación 8.0): por eso el proyecto usa fp16.

## 4. El cronómetro honesto (`digits/benchmark.py`, `time_matmul`)
- **Qué hace:** cronometra una multiplicación de dos planillas. Tiene dos trucos:
  - **Espera a la GPU.** La GPU es una cocina: le dejás el pedido y PyTorch sigue de largo sin
    esperar el plato. Si parás el reloj ahí, medís cuánto tardaste en pedir, no en cocinar.
    `torch.cuda.synchronize` es quedarse en el mostrador hasta que sale el plato. Medido: sin
    esperar, una planilla de 2048 "tarda" lo mismo que una de 256 (con 512 veces más trabajo);
    esperando, tarda 79 veces más. Hay un test que lo vigila.
  - **Calienta y toma la del medio.** Las primeras vueltas no se cuentan (la GPU se "despierta" y
    PyTorch elige cómo hacer la cuenta); de las que se cronometran se toma la del medio (la
    mediana), que no se deja engañar por una vuelta rara.
- **Recibe → devuelve:** tamaño, dispositivo, tipo de número (fp32 o fp16), vueltas → segundos
  por multiplicación.
- **Perillas:** `bench_warmup`, `bench_repeats`.
- **Síntoma si anda mal:** tiempos de GPU sospechosamente chiquitos o iguales para cualquier
  tamaño (no espera a la GPU), o fp16 más lento que fp32 (no calentó: ver la perilla 3).

## 5. La carrera (`race`)
- **Qué hace:** pone a correr la misma cuenta en tres corredores: la CPU en fp32 (la referencia,
  ×1), la GPU en fp32 y la GPU en fp16. Si no hay GPU (o pediste `device=cpu`), corre solo la CPU.
- **Recibe → devuelve:** la `Config` → una fila por corredor: segundos, billones de cuentas por
  segundo (TFLOPS) y cuántas veces más rápido que la CPU.
- **Por qué importa para lo que viene:** entrenar la red de la etapa 2 es hacer esta misma cuenta
  millones de veces. Lo que sale acá es, más o menos, cuánto más rápido va a entrenar en la GPU.
- **Síntoma si anda mal:** la GPU apenas le gana a la CPU con planillas grandes: revisar que no
  haya otro programa usando la placa, o que no esté corriendo en la CPU (pieza 2).

## 6. Regla de centímetros contra regla de milímetros (`half_precision_error`)
- **Qué hace:** fp32 guarda unos 7 dígitos de cada número; fp16, unos 3. Es medir con regla de
  centímetros en vez de milímetros: se pierde un poco de precisión, pero la 2060 tiene circuitos
  especiales para fp16 (los "tensor cores") y hace la cuenta 4 veces más rápido que en fp32.
  Esta pieza mide cuánto se pierde: en tu compu, 0,036% (36 milésimos de 1%).
- **Recibe → devuelve:** tamaño y dispositivo → el error, como fracción (0,00036).
- **Síntoma si anda mal:** un error grande (más de 1%) diría que algo se rompe al achicar los
  números. Para entrenar redes, 0,04% alcanza y sobra: en la etapa 2, fp16 va a ser la perilla
  `use_amp` (mixed precision: fp16 donde no molesta, fp32 donde hace falta).

## 7. ¿Entra en la heladera? (`check_fits`)
- **Qué hace:** antes de largar, se fija si las tres planillas (las dos que se multiplican y el
  resultado) entran en la memoria libre de la GPU. Si no entran, frena con cuánto piden, cuánto
  hay y un tamaño que sí entra, en vez de un error de CUDA en inglés.
- **Recibe → devuelve:** tamaño y dispositivo → nada (o un mensaje claro).
- **Síntoma si anda mal:** "CUDA out of memory" en la etapa 2 es esto mismo con la red y las
  tandas de imágenes: se arregla achicando la tanda (`batch_size`) antes que la red.

## 8. El locutor (`gpu_check.py` y `digits/report.py`)
- **Qué hace:** junta todo: imprime la ficha y la tabla de la carrera, el error de fp16 y guarda
  el gráfico en `runs/p02/carrera.png`. El gráfico va con los colores del cuaderno (papel, tinta
  y azul de birome para el más rápido), validados con el script de dataviz.
- **Cómo se corre:** botón "Números: probar la GPU" en VS Code, o
  `python proyectos/p02_numeros/gpu_check.py` (con `--set` para tocar perillas).
- **Síntoma si anda mal:** si dice "No hay GPU con CUDA", es la pieza 2.

## Perillas para tocar
Con el botón "Números: probar la GPU con perillas (--set)" (VS Code pregunta qué escribir).
Los números de abajo son de tu compu; cambian un poco en cada corrida.

1. **`--set bench_size=256`** (planillas chicas, 34 millones de cuentas). La GPU pierde o empata:
   GPU fp32 ×0,7, fp16 ×1,1. Encargarle el pedido a la cocina cuesta más que la cuenta misma.
   **Lección:** la GPU conviene con mucho trabajo junto. Por eso, en la etapa 2 las imágenes se
   le pasan de a tandas grandes (`batch_size`), no de a una.
2. **`--set bench_size=8192`** (8 veces más trabajo). La ventaja crece: GPU fp32 ×13, fp16 ×58
   (la CPU tarda 2,4 s por cuenta; la GPU en fp16, 42 ms).
3. **`--set bench_warmup=0 --set bench_repeats=1`** (sin calentar, una sola vuelta). La GPU en fp16
   tarda 64 ms en vez de 8 y queda más lenta que en fp32: es la primera vez que usa los tensor
   cores y se está "despertando". **Lección:** nunca medir la primera vuelta.
