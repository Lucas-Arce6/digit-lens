# Tour de la etapa 4: la app donde dibujás y ves lo que ve la red

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![La app: tu dibujo, lo que ve la red y qué número cree que es](etapa4-app.png)

**Cómo abrirla:** en VS Code, el botón **"Números: la app"** (o
`python proyectos/p02_numeros/serve.py`). Se abre el navegador en `http://127.0.0.1:8000`.
Dibujás con el mouse (o el dedo, en una pantalla táctil) y la red contesta mientras dibujás.
Para cortarla: el cuadrado rojo de VS Code o Ctrl+C.

**El viaje de un dibujo**, de punta a punta:
1. La página anota tus trazos (las coordenadas por donde pasó el mouse).
2. Cada 150 ms se los manda al servidor (FastAPI).
3. El servidor **prepara el dibujo** como los números de MNIST: lo recorta, lo achica a 20×20 y
   lo centra en 28×28.
4. La red lo mira con sus lupitas y reparte la confianza entre los 10 números.
5. Vuelve todo a la página: el número, las barras, la grilla de 28×28 y los mapas de las
   lupitas.

## 1. La red de la app (`models/cnn.pt`)
- **Qué hace:** es la convolucional de la etapa 2 con la receta del 99%: 16 y 32 lupitas,
  practicando con dibujos movidos, ritmo `lr=0.003` y 20 épocas. Viaja con el proyecto (85 KB),
  como los campeones de los autos: la app anda sin entrenar nada.
- **Recibe → devuelve:** se entrena con el botón "Números: entrenar la red de la app" (unos
  45 s en la GPU) y queda guardada con su ficha: 99,15% en el examen de MNIST y 97,35% con los
  dibujos corridos 3 píxeles.
- **Perilla:** `serve.py --model <archivo>` usa otra red (por ejemplo la de fábrica,
  `checkpoints/p02/cnn.pt`).
- **Síntoma si anda mal:** "No encuentro la red" → falta el archivo: entrenala con el botón. "Es
  de la red simple" → le diste la MLP, que no tiene lupitas para mostrar.

## 2. Preparar el dibujo (`digits/preprocess.py`, `prepare_strokes`)
- **Qué hace:** una fotocopiadora con zoom automático. Recorta tu número, lo agranda o achica
  hasta que entre justo en un cuadrado de 20×20 sin deformarlo y lo pega en una hoja de 28×28
  con su **centro de peso** en el medio (donde se equilibraría si fuera de cartón: por eso un 7
  queda un poco más abajo, tiene el peso arriba). Así se armó MNIST, y es lo que la red sabe
  leer.
- **Dos detalles:**
  - **El grosor del trazo va con el tamaño del número.** Por eso viajan los trazos y no una
    foto: el servidor redibuja tu número con una birome proporcional (0,15 del alto, como la
    tinta de los "1" de MNIST: 58 contra 59,6 cuadraditos de tinta, medido). Si no, un número
    dibujado chico quedaría hecho un borrón al agrandarlo.
  - **Cada cuadradito es "cuánta tinta cayó adentro".** Se redibuja 4 veces más grande y se
    achica promediando cada bloque de 4×4: por eso los bordes quedan grises, como en MNIST.
- **Recibe → devuelve:** los trazos y el tamaño del lienzo → una imagen de 28×28 con bytes de 0
  (fondo) a 255 (tinta plena).
- **Perillas:** `center_drawing` (sí/no) y `pen_ratio` (0,15).
- **Síntoma si anda mal:** si dibujar chico o en una esquina falla y grande en el medio anda,
  el preparado está apagado. Si un 8 se vuelve 0, el trazo es demasiado grueso (se tapan los
  agujeros).

**Lo medido** con los 10.000 números de test de MNIST, redibujados en un lienzo de 280×280 como
el de la app (`experimentos/p02_preparado.md`):

| El número en el lienzo | Con el preparado | Sin el preparado |
|---|---|---|
| Grande y centrado | 99,06% | 98,76% |
| Chico en una esquina | 98,98% | **7,07%** |
| Mediano, corrido abajo a la derecha | 99,02% | **9,52%** |

Sin el preparado, un número chico en una esquina acierta el 7%: **peor que tirar una moneda de
10 caras** (10%). La red no "sabe" mover el papel: solo reconoce números del tamaño y en el
lugar donde los vio siempre. Con el preparado, da lo mismo cómo dibujes.

## 3. La lupa (`digits/lens.py`, `Lens`)
- **Qué hace:** un mecánico con el capot abierto. Le muestra el dibujo preparado a la red y,
  además del número, pide ver cómo llegó: cuán segura está de cada número (las 10 confianzas
  suman 100%) y dónde se encendió cada lupita de las dos capas.
- **Recibe → devuelve:** la imagen de 28×28 → el número elegido, las 10 confianzas y los mapas:
  16 de 28×28 (primera capa) y 32 de 14×14 (segunda). Cada capa se escala por su lupita más
  encendida: una lupita que casi no se encendió se ve casi apagada.
- **La misma cuenta que en el entrenamiento:** la imagen pasa por `to_inputs` (de 0-255 a 0-1),
  igual que los dibujos de MNIST. Hay un test que lo controla: si la app le diera los números de
  otra forma, la red vería otra cosa.
- **Corre en la CPU:** una sola imagen tarda milisegundos; la GPU no hace falta y Docker (etapa
  5) tampoco va a tener.
- **Síntoma para conocer (no es un error):** la red **siempre** elige uno de los 10 números, aunque
  dibujes una casita. Nunca aprendió a decir "esto no es un número": solo vio números. Por eso
  un garabato puede salir "8 al 90%". Confianza alta no es lo mismo que tener razón.

## 4. Las lupitas por dentro

![Las lupitas de las dos capas mirando un 2](etapa4-lupitas.png)

- **Primera capa:** arriba de cada mapa, los 9 pesos de su lupita (azul = "acá quiero tinta",
  naranja = "acá quiero fondo", como las neuronas de la etapa 2). Una con azul abajo y naranja
  arriba busca **bordes de abajo**: en el 2 se enciende sobre todo en la base. Una con el azul a
  un costado busca **bordes de costado**. Una casi toda naranja se enciende en el **fondo**: el
  mapa queda claro con el número en blanco.
- **Segunda capa:** mira los mapas de la primera (achicados a 14×14) y combina rasgos: una
  diagonal, una raya abajo, una curva arriba. Son más difíciles de leer a simple vista, y es
  normal: cuanto más adentro, más abstracto.
- **En pantalla:** los mapas se pintan con "raíz cuadrada" (lo tenue se realza para que se vea;
  el orden no cambia). La grilla de 28×28, en cambio, va tal cual: es exactamente lo que recibe
  la red.

## 5. La API (`app/main.py`, FastAPI)
- **Qué hace:** el mostrador de un negocio. Recibe pedidos por internet (HTTP), revisa que
  vengan bien escritos y se los pasa a quien sabe hacer el trabajo: el preparado y la lupa.
  Ninguna de esas dos piezas sabe nada de HTTP: se pueden probar y usar sin servidor.
- **Recibe → devuelve:**
  - `GET /`: la página.
  - `GET /api/model`: la ficha de la red (acierto, lupitas por capa, qué busca cada lupita).
  - `POST /api/predict`: los trazos → el número, las confianzas, la grilla y los mapas. Las
    imágenes viajan como bytes en base64 (texto que lleva bytes): los 18.816 números de las
    lupitas ocupan unos 25 KB en vez de unos 65 KB.
  - `GET /docs`: la documentación que arma FastAPI sola, con un botón para probar la API.
- **Pedidos mal hechos:** un dibujo vacío, más de 5.000 puntos, un `NaN`, una coordenada a más de
  100.000 píxeles o un lienzo de tamaño 0 se contestan "422: pedido mal hecho" al toque, sin
  molestar a la red. La página distingue el tope de puntos ("deshacé algún trazo") de lo demás.
- **Síntoma si anda mal:** la página dice "No pude hablar con la app" → el servidor se cerró
  (mirá la terminal de VS Code).

## 6. La página (`app/static/`)
- **Qué hace:** una hoja de cuaderno cuadriculado. Tu trazo va en tinta azul de birome; "lo que
  ve la red" está dibujado con los mismos cuadraditos (cada cuadradito del cuaderno son 2×2 de la
  red); las barras son un gráfico hecho con regla, donde **cada cuadradito vale 10%**.
- **Ritmo:** pide una predicción como mucho cada 150 ms mientras dibujás, nunca dos a la vez (si
  hay una viajando, espera y manda la última versión del dibujo), y siempre al soltar el trazo.
  Si borrás mientras viaja una respuesta, esa respuesta se tira: es de un dibujo que ya no está.
- **El borde del lienzo es una regla:** si el trazo se sale, se frena en el borde. Así la red
  recibe exactamente lo que ves, y no tinta invisible de afuera.
- **Detalles:** anda con mouse, lápiz y dedo; "Deshacer trazo" (o Ctrl+Z) y "Borrar" (o Esc);
  castellano o inglés según tu navegador, con el botón ES/EN. La fuente es Recursive (licencia
  libre OFL, incluida): "casual" para lo escrito a mano (el título y los números), lineal para el
  resto.
- **Síntoma si anda mal:** si las barras tardan en moverse, la red no es (tarda milisegundos):
  mirá si la compu está ocupada con otra cosa.

## 7. `serve.py`
- **Qué hace:** el encargado que abre el local: carga la red, revisa las perillas, abre el
  navegador y levanta el servidor en `127.0.0.1` (solo tu compu: nadie de la red de tu casa la
  ve).
- **Perillas:** `--set` (las de `Config`), `--model`, `--port` (8000) y `--no-browser`.
- **Síntoma si anda mal:** "el puerto 8000 está ocupado" → la app ya está abierta en otra
  terminal: cerrala o usá `--port 8001`.

## Perillas para tocar
Con el botón **"Números: la app con perillas (--set)"** (VS Code pregunta qué escribir):

1. **`--set center_drawing=no`** (apagar el preparado). Dibujá un número grande en el medio:
   anda. Ahora dibujalo **chiquito en una esquina**: la grilla de 28×28 lo muestra chiquito y en
   la esquina, y la red se equivoca. Probado: un 0 y un 7 chicos en la esquina dieron "6" (78% y
   72%). Es el 7% de la tabla de arriba, en vivo.
2. **`--set pen_ratio=0.45`** (birome muy gruesa) y después **`--set pen_ratio=0.03`** (muy
   fina). Dibujá un 8 y un 4. Con trazos de prueba medí:

   | `pen_ratio` | 1 | 7 | 0 | 8 | 4 |
   |---|---|---|---|---|---|
   | 0,03 (muy fino) | 1 (99%) | 7 (93%) | 0 (78%) | 8 (97%) | 4 (60%) |
   | 0,15 (de fábrica) | 1 (100%) | 7 (100%) | 0 (100%) | 8 (100%) | 4 (100%) |
   | 0,3 | 1 (100%) | 7 (100%) | 0 (100%) | **0** (93%) | 4 (99%) |
   | 0,45 (muy grueso) | 1 (100%) | 7 (100%) | 0 (100%) | **0** (99%) | **0** (67%) |

   Muy grueso, se tapan los agujeros del 8 y del 4 y parecen un 0. Muy fino, la tinta casi
   desaparece al achicarla y la red duda.
3. **`--model checkpoints/p02/cnn.pt`** (la convolucional de fábrica de la etapa 2: 8 y 16
   lupitas, sin practicar con dibujos movidos). Vas a ver menos lupitas. Dibujá números
   **inclinados**: esa red acertaba 79% con los dibujos corridos contra 97% la de la app.
