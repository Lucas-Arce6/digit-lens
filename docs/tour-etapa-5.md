# Tour de la etapa 5: tu letra guardada en SQL, el examen y Docker

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

**Qué cambió para vos:** la app ahora tiene tres pestañas, como las solapas de un cuaderno.

- **Dibujar:** lo de la etapa 4, más una fila "¿Acertó?". Si acertó, Enter (o "Sí, es un 9"); si
  no, la tecla del número que era. El dibujo queda guardado con la respuesta correcta.
- **Examen:** 100 dibujos (10 de cada número, mezclados) sin ver qué dice la red. La corrección
  aparece al final, como en la escuela.
- **Tu letra:** el boletín. Tu acierto contra el de MNIST, número por número, lo que más confunde
  y los dibujos que leyó mal. Debajo de cada bloque, la consulta SQL que lo arma.

![La corrección del examen: azul lo que leyó bien, un círculo naranja donde erró](etapa5-examen.png)

![Tu letra contra MNIST, número por número, con la consulta SQL de cada bloque](etapa5-tu-letra.png)

*(Las capturas son de un examen de prueba con trazos armados por Claude, no de tu letra.)*

**El viaje de un dibujo del examen**, de punta a punta:
1. La página te pide un número ("Dibujá un 7") y vos lo dibujás.
2. Al apretar "Listo, el siguiente" (o Enter), manda los trazos y en qué turno va.
3. El servidor prepara el dibujo y la red lo lee, como en la etapa 4, pero **no contesta qué
   leyó**: solo "guardado, va el siguiente".
4. La base guarda todo en una fila nueva: lo que se pidió, lo que leyó la red, la grilla de 28×28,
   los trazos y con qué red y perillas se corrigió.
5. Con el dibujo 100, la API devuelve la corrección entera, y "Tu letra" la resume con SQL.

## 1. La base (`digits/schema.sql` y `digits/db.py`)
- **Qué hace:** un cuaderno de planillas que se consulta con preguntas escritas (SQL). Hay dos
  planillas: `exams` (una fila por examen, con el orden de los números pedidos) y `drawings` (una
  fila por dibujo). Es un solo archivo, `data/p02/drawings.db`, y SQLite viene con Python: no hay
  que instalar ni levantar nada.
- **Qué guarda de cada dibujo:** lo que era (`truth`), lo que leyó la red (`predicted`) y con
  cuánta confianza, la grilla de 28×28 (784 bytes), **los trazos** (para volver a corregirlo, ver
  la ficha 6), el modo (`free` o `exam`) y **quién lo corrigió**: la versión de la red,
  `center_drawing` y `pen_ratio`.
- **Las reglas de la planilla** (están en `schema.sql`): la base misma rechaza un número fuera de
  0-9, una grilla que no tenga 784 bytes o un dibujo de examen sin su turno (`CHECK`); y no deja
  guardar dos dibujos en el mismo turno del mismo examen (`UNIQUE`). Si el código tuviera un
  error, la base lo frena antes de que se guarde basura.
- **Regla de oro, la inyección de SQL:** los valores viajan **aparte** de la pregunta
  (`:truth`, `:model`), nunca pegados al texto. Si se pegaran, unos trazos con el texto
  `'); DROP TABLE drawings; --` se volverían parte de la orden y borrarían la planilla. Como
  valor aparte, es solo un texto más: hay un test que lo guarda tal cual.
- **Recibe → devuelve:** `Store(ruta)` abre (o crea) la base; `save_drawing`, `start_exam` y
  `answer_exam` guardan; `report` arma el boletín.
- **Perilla:** `serve.py --db otra.db` (otra base, por ejemplo para probar sin mezclar).
- **Síntoma si anda mal:** "no pude abrir la base de dibujos" → la carpeta no se puede escribir
  (o el archivo no es una base): probá otra ruta con `--db`.

## 2. Las preguntas del boletín (las consultas SQL de `db.py`)
- **Qué hace:** el boletín son seis preguntas escritas a mano, con nombre (`SQL_OVERALL`,
  `SQL_BY_DIGIT`...). La página las muestra tal cual, debajo de cada bloque.
- **Las cinco herramientas de SQL que aparecen:**
  - **`WHERE`**, el filtro: solo los dibujos de exámenes terminados, corregidos con esta red y
    estas perillas.
  - **`VIEW`**, una pregunta guardada con nombre: `finished_exams` (en `schema.sql`) son los
    exámenes con un dibujo por cada número pedido, y las demás preguntas la usan como si fuera
    una planilla más. Un examen a medias no cuenta: el boletín diría qué leyó la red antes de
    tiempo, y con 20 de 100 dibujos los números no están parejos.
  - **`GROUP BY`**, los montoncitos: "agrupá por número y contá cada montoncito". Así sale el
    acierto número por número con una sola pregunta.
  - **`JOIN`**, juntar planillas: a cada dibujo le pega la fila de su examen (para el historial).
  - **`COALESCE`**, el "si no hay nada, 0": sin dibujos, sumar da "vacío", y el boletín diría
    "vacío de 0" en vez de "0 de 0".
- **El truco de contar aciertos:** `predicted = truth` vale 1 si acertó y 0 si no. Sumarlo cuenta
  los aciertos: `SUM(predicted = truth)`.
- **Por qué filtra por red y perillas:** si mezclara dibujos corregidos por otra red, o sin
  preparar el dibujo, el número no diría nada de tu letra. Cada boletín es de **un** corrector.
- **Por qué el modo libre va aparte:** con las barras a la vista, uno retoca el trazo hasta que
  la red acierta. Ese acierto sale inflado; se muestra abajo, como contraste.
- **Síntoma si anda mal:** "Tu letra" vacío después de un examen → o no lo terminaste, o lo
  hiciste con otra red u otras perillas: el boletín solo muestra los del corrector actual (abajo
  de todo dice cuál es).

## 3. La versión de la red (`digits/lens.py`, `fingerprint`)
- **Qué hace:** la patente de la red. Es la "huella digital" de su archivo (los primeros 12
  caracteres del SHA-256): si cambia un solo byte, cambia la huella. La red de la app es
  `7f3fd0223554`, en tu compu y adentro de Docker.
- **Por qué hace falta:** si mañana reentrenás la red, los dibujos viejos quedan anotados con la
  patente vieja y no se mezclan con los nuevos.
- **Además, la ficha trae el acierto por número en MNIST** (`test_acc_by_digit`): es la marca
  negra de cada fila en "Tu letra". Se le sumó a `models/cnn.pt` sin reentrenar: los pesos son
  los mismos, pero el archivo cambió, así que su patente también.
- **Síntoma si anda mal:** en "Tu letra" no aparecen las marcas de MNIST → la red se entrenó
  antes de esta etapa: volvé a entrenarla con el botón "Números: entrenar la red de la app".

## 4. El modo examen (la API: `app/main.py`)
- **Qué hace:** el profesor que toma el examen. Cuatro rutas nuevas:
  - `POST /api/exams`: empieza un examen y sortea el orden (10 de cada número, mezclados, con la
    semilla: repetible).
  - `GET /api/exams/{id}`: por qué turno va. Si cerrás la pestaña a la mitad, al volver sigue
    donde quedó.
  - `POST /api/exams/{id}/answers`: el dibujo de un turno.
  - `GET /api/report`: el boletín, con las consultas.
- **A ciegas:** durante el examen la página ni siquiera le pide predicciones a la red, y la API
  no dice qué leyó hasta el último dibujo (tampoco el boletín, que cuenta solo exámenes
  terminados). Si vieras que la red falla con tus 7, empezarías a dibujarlos distinto, y el
  examen mediría cuánto aprendiste vos a engañarla, no tu letra.
- **Un límite a conciencia:** si a mitad del examen pasás a la pestaña Dibujar, ahí la red sí
  contesta. La página te pide no hacerlo, pero no te lo prohíbe: así podés dejar el examen a
  medias y seguirlo otro día.
- **Sin duplicados:** la página manda el turno que estaba mirando. Si no es el que toca (un doble
  clic, dos pestañas abiertas), la API contesta **409** ("conflicto") y no guarda nada. Lo que se
  pidió lo sabe el servidor (el orden está guardado): la página no puede mentir qué número era.
- **Perilla:** `--set exam_per_digit=3` (un examen de 30, para probar rápido). Va de 1 a 50.
- **Síntoma si anda mal:** "Ese turno ya estaba guardado (¿el examen está abierto en otra
  pestaña?)" → lo tenías abierto dos veces: la página se pone al día sola, sin guardar nada doble.

## 5. La página (`app/static/`)
- **Qué hace:** el mismo cuaderno, con solapas. "¿Acertó?" en Dibujar; en Examen, el número que
  toca escrito grande y una grilla de 100 cuadraditos que se rellena en lápiz; en Tu letra, una
  fila por número con una regla (tu acierto en azul, la marca negra de MNIST).
- **El examen se corrige como en la escuela:** azul lo que leyó bien; un círculo naranja donde
  erró, con lo que leyó en chiquito.
- **El teclado:** Enter confirma (o pasa al siguiente en el examen), 0-9 corrige, Ctrl+Z deshace,
  Esc borra.
- **Síntoma si anda mal:** las pestañas no aparecen → la app corre sin base (`store=None`, lo que
  va a usar la demo online, que no guarda dibujos de desconocidos).

## 6. Volver a corregir (`rescore.py`)
- **Qué hace:** como guardaste las hojas del examen (los trazos), se las podés dar a otro
  profesor (otra red) o leerlas con otros anteojos (otras perillas) **sin volver a dibujar**.
  Corrige los exámenes terminados dos veces, A (la app de fábrica) y B (con tus cambios), y
  muestra las notas lado a lado, número por número, con la diferencia.
- **No toca la base:** trabaja sobre una copia en la memoria (como fotocopiar el examen antes de
  corregirlo con otra birome). Usa el mismo `report` que la página: la cuenta es la misma.
- **Recibe → devuelve:** `--set`, `--model` y `--db` → la tabla A contra B.
- **Síntoma si anda mal:** "todavía no hay dibujos del examen" → hacé uno primero. "Las dos
  columnas dan igual" → no le cambiaste nada a B.

## 7. La consola SQL (`query.py`)
- **Qué hace:** para hacerle tus propias preguntas a los dibujos. Escribís una consulta y te
  muestra la tabla; las grillas aparecen como `<784 bytes>` y los textos largos se cortan.
- **De solo lectura:** un `DELETE` o un `DROP TABLE` contestan "la base está abierta de solo
  lectura" y no borran nada. Tampoco deja sumar otra base (`ATTACH`) ni copiarla a otro archivo
  (`VACUUM INTO`). Se puede practicar sin miedo.
- **Síntoma si anda mal:** "SQLite no la aceptó: near ..." → la consulta tiene un error de
  escritura cerca de esa palabra.

## 8. Docker (`Dockerfile`, `requirements-docker.txt`, `.dockerignore`)
- **Qué hace:** un contenedor de barco. Adentro va la app con su Python, sus librerías y su red, y
  anda igual en cualquier compu con Docker, sin instalar nada más. La **imagen** es el molde (se
  arma una vez); el **contenedor** es una app andando, hecha con ese molde.
- **Las decisiones:**
  - **PyTorch solo CPU:** adentro de la caja no hay GPU, y la red tarda milisegundos igual.
  - **Por capas:** primero las librerías, después el código. Si cambiás el código, Docker reusa
    la capa de PyTorch ya armada y la imagen nueva sale en segundos.
  - **Un usuario sin permisos de administrador** (`lens`): si alguien encontrara un agujero en la
    app, no manda en la caja.
  - **La base en un volumen** (`/data`): un disco aparte que maneja Docker. Borrás el contenedor
    (o armás la imagen de nuevo) y tus dibujos siguen ahí.
  - **Solo esta compu:** adentro escucha en `0.0.0.0` (si no, Docker no le puede pasar los
    pedidos), pero `-p 127.0.0.1:8000:8000` la publica solo en tu compu.
  - **Las mismas versiones** que `requirements.txt`, sin matplotlib ni torchvision (son para
    entrenar). Un test lo vigila.
- **Lo medido:** la imagen ocupa 1,55 GB en el disco (335 MB comprimida, que es lo que se baja).
  La primera vez tardó 2 min 46 s en armarse, casi todo en bajar PyTorch; después de cambiar el
  código, 4 s (las capas). Arranca en unos 8 s. Probado: guardé un dibujo, borré el contenedor,
  levanté otro con el mismo volumen y el dibujo seguía; la consola SQL, en un tercer contenedor
  con el mismo volumen, lo leyó.
- **Síntoma si anda mal:** "port is already allocated" → la app de VS Code está abierta en el
  8000: cerrala o usá `-p 127.0.0.1:8001:8000`.

## Perillas para tocar
Primero, **el examen de verdad** (unos 10 minutos): botón **"Números: la app"**, pestaña Examen.
Después, con tu examen guardado:

1. **¿Cuánto te ayuda el preparado?** Botón **"Números: volver a corregir el examen"** y escribí
   `--set center_drawing=no`. Si dibujás chico o corrido, B se desploma (como el 7% de la etapa
   4); si dibujás grande y en el medio, casi no cambia. Mirá qué números caen más.
2. **¿Tu trazo es fino o grueso?** El mismo botón con `--set pen_ratio=0.05` y después con
   `--set pen_ratio=0.3`. Muy grueso, los 8 y los 4 tienden a volverse 0 (se tapan los
   agujeros); muy fino, la red duda.
3. **Una pregunta tuya en SQL.** Botón **"Números: consola SQL"** y probá: cuán segura estaba la
   red cuando acertó y cuando erró:

   ```sql
   SELECT predicted = truth AS acerto, COUNT(*) AS dibujos, AVG(confidence) AS confianza FROM drawings WHERE mode = 'exam' GROUP BY acerto
   ```

   Si erra "muy segura" (confianza alta en los errores), tus números se parecen de verdad a
   otro; si erra dudando, están en el límite.
