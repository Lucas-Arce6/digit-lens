# Tour de la etapa 2: entrenar las dos redes con MNIST

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![Cómo aprende la red simple: el error baja y el acierto sube, época por época](etapa2-entrenamiento-mlp.png)

**La idea de la etapa:** en el Proyecto 1 el cerebro de los autos (74 números) mejoraba por
evolución: probar cambios al azar y quedarse con los que andan. Acá la red tiene 100.000 números
y aprende **corrigiendo sus errores**: adivina una tanda de dibujos, le dicen cuánto se equivocó y
cada número se mueve un poquito en la dirección que achica el error. Eso es backprop. Lo medido
en tu compu, con las perillas de fábrica (las mismas para las dos redes):

| Red | Números ajustables | Examen (test) | Examen con dibujos corridos 3 píxeles | Tiempo |
|---|---|---|---|---|
| Simple (`mlp`) | 101.770 | 97,83% (217 errores) | 52,25% | 11,5 s (1,1 s por época) |
| Convolucional (`cnn`) | 9.098 | 98,69% (131 errores) | 79,16% | 16,3 s (1,6 s por época) |

La convolucional tiene 11 veces menos números y acierta más, sobre todo con los dibujos corridos:
la red simple, si el número se corre un poco, se pierde casi la mitad de las veces. Para la app
(etapa 4) hay una receta que pasa el 99%: `--set model=cnn --set conv1_channels=16 --set
conv2_channels=32 --set augment=sí --set lr=0.003 --set epochs=20` da **99,15%**, y **97,35%**
con los dibujos corridos (41 s).

## 1. Las tres pilas (`digits/data.py`, `load_mnist` y `split_mnist`)
- **Qué hace:** como estudiar para un examen. MNIST trae 60.000 dibujos para estudiar y 10.000
  de examen. De los 60.000 se apartan 5.000 como **simulacro** (validación): la red nunca estudia
  con ellos, y sirven para elegir en qué época estaba mejor. Los 10.000 del **examen final**
  (test) se miran una sola vez, al terminar. Es la lección del campeón del Parque: al mejor se lo
  elige con una pista que no vio.
- **Recibe → devuelve:** la `Config` → tres pilas: 55.000 para entrenar, 5.000 de validación y
  10.000 de test (cada pila: las imágenes de 28×28 y qué número es cada una). La primera vez baja
  MNIST (11 MB) a `data/mnist/`.
- **Perillas:** `val_size` (el tamaño del simulacro), `train_limit` (estudiar con menos dibujos,
  para ver el sobreajuste), `seed` (qué dibujos van al simulacro: siempre los mismos).
- **Síntoma si anda mal:** sin internet la primera vez, frena con un mensaje que dice qué quiso
  bajar y a dónde. Si un dibujo del simulacro se colara en el estudio, la validación daría mejor
  de lo que es (hay un test que lo vigila).

## 2. Las tandas (`batches`) y los números de 0 a 1 (`to_inputs`)
- **Qué hace:** la red no corrige después de cada dibujo ni después de los 55.000: corrige de a
  **tandas** de 128, como un profe que corrige de a pilitas. Antes de cada vuelta (época) se
  barajan, para que la red no aprenda el orden. Y cada dibujo (bytes de 0 a 255) pasa a números
  de 0 a 1, como los sensores de los autos.
- **Recibe → devuelve:** cuántos dibujos hay y el tamaño de tanda → los números de orden en
  tandas (la última, más chica: no se pierde ninguno).
- **Perilla:** `batch_size` (128).
- **Síntoma si anda mal (medido):** tandas de 8: cada época tarda 18,5 s en vez de 1,1 s,
  porque la GPU es un estadio que rinde con mucho trabajo junto (etapa 1). Tandas de 8192: la
  época tarda milisegundos, pero hay solo 7 correcciones por vuelta y aprende lento: 82% en
  validación a las 3 épocas, contra 96% con tandas de 128.
- **Detalle técnico:** MNIST entero entra en la memoria de la GPU (43 MB): se sube una vez y las
  tandas se arman ahí mismo, sin el `DataLoader` de PyTorch (que en Windows trae problemas con
  procesos y acá sería más lento). Buena pregunta de entrevista.

## 3. Mover el papel (`move`, `random_moves` y `shifted`)
- **Qué hace:** corre y gira cada dibujo, como mover la hoja antes de mostrársela a la red. Se usa
  para dos cosas:
  - **Practicar con dibujos movidos** (`augment`): en cada tanda, cada dibujo se corre hasta 2
    píxeles y se gira hasta 10 grados, al azar. La red ve "el mismo 7" en muchas posiciones.
  - **El examen corrido:** el examen final otra vez, con cada dibujo corrido 3 píxeles hacia un
    costado. Mide si la red reconoce el número o se memorizó dónde suele estar la tinta.
- **Recibe → devuelve:** dibujos → los mismos dibujos movidos (lo que entra por el borde, negro).
- **Perillas:** `augment` (sí/no), `max_shift` y `max_rotation` (cuánto se mueve al practicar),
  `test_shift` (cuánto se corre en el examen corrido).
- **Síntoma si anda mal:** acierto alto en el examen y muy bajo en el corrido: la red se aprendió
  las posiciones. Remedio: la convolucional y/o `augment=sí` (medido en la convolucional: el
  examen corrido sube de 79% a 94%).
- **Ojo al leer el gráfico con `augment=sí`:** el acierto de entrenamiento se mide sobre los
  dibujos movidos (más difíciles), así que la línea gris queda por debajo de la azul. No es un
  error; el gráfico lo aclara en el subtítulo.

## 4. La red simple (`digits/models.py`, `MLP`)
- **Qué hace:** es el cerebro de los autos, pero grande. Cada uno de los 784 píxeles es un
  sensor (el auto tenía 5 rayos y su velocidad). 128 neuronas miran la imagen entera, cada una con
  sus 784 pesos; después 10 neuronas de salida dan un puntaje por número, del 0 al 9. Gana el
  más alto. Entre medio, ReLU: si la neurona no encuentra lo suyo, se queda en cero.
- **Recibe → devuelve:** una tanda de imágenes → 10 puntajes por imagen.
- **Perilla:** `hidden_size` (128 neuronas: 101.770 números en total).
- **Qué busca cada neurona** (`runs/p02/mlp/neuronas.png`): los 784 pesos de una neurona,
  dibujados como una imagen. Azul: si hay tinta ahí, la neurona se enciende; naranja: si hay
  tinta ahí, se apaga. Se ven trazos sueltos (una raya inclinada, una panza), no números enteros:
  cada neurona es un "detector" de una parte, y la capa de salida los combina.

![Qué busca cada neurona de la red simple](etapa2-neuronas.png)

## 5. La convolucional (`CNN`)
- **Qué hace:** mira con **lupitas**. Cada lupita es una ventanita de 3×3 píxeles que recorre
  toda la imagen buscando un rasgo (un borde, una curva) y marca dónde lo encontró. Lo que
  encuentra en una esquina lo encuentra igual en el centro: por eso le molesta menos un dibujo
  corrido. La primera capa tiene 8 lupitas; la segunda, 16, que buscan combinaciones de lo que
  encontró la primera. Después de cada capa, la imagen se achica a la mitad quedándose con lo más
  fuerte de cada cuadradito de 2×2 (28 → 14 → 7). Al final, una capa decide.
- **Recibe → devuelve:** igual que la simple: imágenes → 10 puntajes.
- **Perillas:** `conv1_channels` (8) y `conv2_channels` (16).
- **Síntoma si anda mal (medido):** con muy pocas lupitas (2 y 4) no le alcanza: 93,7% a las 3
  épocas, contra 97,3% con 8 y 16. En la etapa 4 la app va a mostrar qué lupitas se encienden.

## 6. Corregir errores (`digits/training.py`, `train_one_epoch`)
- **Qué hace:** el corazón de la etapa. Por cada tanda, tres pasos:
  1. **Adivinar:** la red da sus puntajes.
  2. **Corregir:** el error (cross entropy) mide cuán lejos estuvo: chico si puso el puntaje más
     alto en el número correcto y bien seguro; grande si se equivocó con confianza.
  3. **Ajustar:** `backward()` calcula, para cada uno de los 100.000 números, si moverlo un pelito
     para arriba sube o baja el error (eso es backprop); `step()` los mueve un paso en la
     dirección buena. El tamaño del paso es el **ritmo de aprendizaje** (`lr`). El ajustador es
     Adam: además del paso, recuerda hacia dónde venía moviéndose cada número y lo acompaña, como
     un ciclista que no frena en cada pozo.
- **fp16 y el "agrandador":** con fp16 (la regla de centímetros de la etapa 1) las correcciones
  muy chiquitas se redondearían a cero. El `GradScaler` agranda el error antes de calcular las
  correcciones y lo vuelve a achicar antes de mover los pesos, como sacar una foto con zoom y
  después reducirla. Solo se usa en la GPU.
- **Recibe → devuelve:** la red y la pila de entrenamiento → la red un poco mejor, y el error y el
  acierto de la vuelta (medidos sobre la marcha, mientras iba cambiando).
- **Perillas:** `lr` (0,001), `batch_size`, `epochs` (10), `use_amp` (sí), `augment` (no).
- **Síntoma si anda mal:**
  - **Se estanca bajo y no mejora** (medido con `lr=0.1`: 80% desde la época 2, y el error de
    validación hasta sube): los pasos son tan grandes que se pasan de largo. Bajar `lr`.
  - **Mejora, pero muy lento** (medido con `lr=0.00001`: 78% a las 3 épocas, y sigue subiendo
    de a poco): pasos demasiado chicos. Subir `lr`.
  - **Aparece `nan` en el error:** los números se fueron al infinito (`lr` enorme). Con Adam es
    raro: con `lr=0.1` no pasó.

## 7. Quedarse con la mejor época (`fit` y `snapshot`)
- **Qué hace:** después de cada época la red rinde el simulacro (validación). Si es su mejor nota
  hasta ahora, se saca una **foto** de sus pesos. Al terminar, la red vuelve a la foto de la
  mejor época, no se queda con la última. Recién ahí rinde el examen final y el corrido.
- **El cuidado del `.copy()`:** la foto es una copia aparte. Si fuera un link a los pesos vivos,
  las épocas siguientes la irían pisando y "la mejor" sería siempre la última (hay un test que lo
  vigila).
- **Recibe → devuelve:** la `Config` y las tres pilas → la red campeona, la historia época por
  época y las notas del examen.
- **Perilla:** `epochs`.
- **Síntoma si anda mal:** **sobreajuste**. En el gráfico, el acierto de entrenamiento (gris)
  sigue subiendo y el de validación (azul) se planta o baja: la red se está memorizando los
  ejercicios. Remedios: más dibujos, `augment=sí`; la foto de la mejor época ya evita quedarse
  con la peor parte.

## 8. La tabla y los gráficos (`train.py` y `digits/report.py`)
- **Qué hace:** imprime una fila por época (marca "la mejor hasta ahora") y deja en
  `runs/p02/<red>/`: `historia.csv` (la tabla en planilla), `entrenamiento.png` (se regraba en
  cada época: se puede mirar mientras entrena), `errores.png` (la galería de los que erró, con lo
  que era y lo que dijo) y, en la simple, `neuronas.png`. La red queda en `checkpoints/p02/`.
- **Cómo leer el gráfico de entrenamiento:** dos paneles. Error: tiene que bajar. Acierto: tiene
  que subir. Azul es validación (lo que importa), gris es entrenamiento. La línea punteada es la
  mejor época.
- **Cómo leer la galería de errores:** si los errores son garabatos (un 4 que parece 6), la red
  está cerca de su techo; si son dibujos claros, tiene para mejorar.

![Los que erró la red simple](etapa2-errores-mlp.png)

## Qué tocar si...
| Síntoma | Primera perilla |
|---|---|
| Se estanca bajo (80%) o aparece `nan` | bajar `lr` |
| Mejora, pero muy lento | subir `lr` |
| Entrenamiento sube y validación no | más datos o `augment=sí` |
| Acierto alto en test y bajo en el examen corrido | `model=cnn` y `augment=sí` |
| Cada época tarda mucho | ¿corre en la GPU? (la ficha lo dice); `batch_size` más grande |
