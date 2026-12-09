# Proyecto 2: reconocer números dibujados a mano (diseño)

Aprobado por Lucas el 9/12/2026. Plan de cada etapa: `docs/plan-etapa-N.md`.

Lo que eligió Lucas: "ver lo que ve la red" con los dibujos y correcciones guardados en SQL; la
red piensa en el servidor (FastAPI); las dos redes en orden (simple, después convolucional); un
repo propio con un PR revisado por etapa; Docker instalado desde ya. Lo que decidió Claude
(revisalo): el modo examen para medir tu letra, la página en castellano e inglés, la meta de 100
dibujos, la red convolucional exportable a ONNX por las dudas, y que la demo online no guarde
dibujos.

## Para qué
Una red neuronal en PyTorch, entrenada en la RTX 2060 con MNIST (70.000 números escritos a mano),
y una página web servida con FastAPI donde Lucas dibuja un número y la red lo adivina. Dos
objetivos, como en el Proyecto 1:
1. Que Lucas entienda a nivel "buen mecánico" cómo aprende una red **corrigiendo sus errores**
   (backprop), sin derivadas: qué hace cada pieza, qué perilla mover, qué síntoma da si anda mal.
2. Que quede como ejemplo real para empleadores, sumando lo que piden los avisos: PyTorch con GPU,
   FastAPI, SQL básico, Docker básico y Git con pull requests.

**Lo que la hace especial (elegido por Lucas):** "ver lo que ve la red". Mientras dibujás, la
página muestra en vivo:
- la imagen de 28×28 que recibe la red (tu dibujo, centrado y achicado como los de MNIST);
- una barra por número, del 0 al 9, con cuán segura está;
- qué partes de la red se encienden (las "lupitas" de la red convolucional).

**Y de "aprende de tu letra", solo una parte (elegido por Lucas):** cada dibujo queda guardado en
una base SQL con lo que la red dijo y lo que era de verdad (si acertó, lo confirmás; si no, la
corregís). Con esos datos se mide cuánto acierta con la letra de Lucas contra el 99% de MNIST:
es la "pista nueva" de este proyecto, como la Costanera del Proyecto 1.

## Objetivos, no-objetivos y lo que sería un fracaso
**Objetivos**
- La app anda en la compu de Lucas: dibujar, ver lo que ve la red, confirmar o corregir.
- La diferencia entre MNIST y la letra de Lucas queda medida con números, no supuesta.
- Un experimento que muestra por qué corregir errores le gana a la evolución cuando la red es
  grande (el puente con el Proyecto 1).
- Repo público, README, demo online y post (con OK explícito, en la última etapa).

**No es**
- Reentrenar la red con la letra de Lucas (queda como extra opcional, con los datos ya guardados).
- Cuentas de usuario, letras o símbolos además de números, otros datasets, generar números.
- Un frontend con framework (React y similares): HTML, CSS y JavaScript a mano, sin compilar.

**Sería un fracaso aunque ande**
- Que diga "99% de acierto" y después no reconozca los números que dibuja una persona.
- Que falle si dibujás el número chico, grande o en una esquina.
- Que parezca "IA genérica": fondo oscuro con neón, degradés violetas, tablero de plantilla.
- Que Lucas no sepa qué tocar si el error no baja o si la app adivina mal.
- Que la demo online tarde tanto en despertar que quien la abre se vaya, o que guarde dibujos de
  desconocidos sin avisar.

## Restricciones
- PyTorch para la red y el entrenamiento (desde este proyecto). NumPy solo donde ayude.
- **GPU RTX 2060, 6 GB:** fp16 con mixed precision (no bf16). MNIST entra holgado.
- **PyTorch 2.15** (el actual) sigue soportando la RTX 2060 (Turing, sm_75) con los paquetes de
  CUDA 13.2 (`cu132`); el driver instalado (621) alcanza. Se instala desde el índice de PyTorch
  para `cu132`, no desde PyPI a secas.
- Python 3.13 del `.venv`, Windows 11. En Windows, `DataLoader` con `num_workers=0` (o con el
  `if __name__ == "__main__"` que pide multiprocessing).
- **Dependencias nuevas** (aprobar este diseño es el OK para agregarlas, con versión fija al
  instalarlas): `torch` y `torchvision` (etapa 1), `fastapi`, `uvicorn` y `httpx` para los tests
  de la API (etapa 4). `pillow` ya está instalada (viene con matplotlib) y pasa a la lista.
  SQL con `sqlite3`, que viene con Python. **Docker Desktop** (con WSL 2) se instala desde ya, a
  pedido de Lucas (9/12/2026).
- La carpeta `proyectos/p02_numeros/` es autocontenida: se copia tal cual a su repo público. No
  importa nada del Proyecto 1 (la evolución de la etapa 3 se reescribe en PyTorch).
- Todas las perillas en un dataclass `Config`. Semillas fijas (`torch.manual_seed` y
  `np.random.default_rng`). Rutas con `pathlib`.
- MNIST se baja a `data/mnist/` (fuera de git), checkpoints en `checkpoints/p02/`, corridas en
  `runs/p02/`, resúmenes de experimentos en `experimentos/p02_*.md`.
- **Tests:** rápidos (todo el Proyecto 2 en menos de un minuto), en CPU y sin internet: nunca
  bajan MNIST, usan imágenes sintéticas. Los que necesitan la GPU se saltean solos si no hay CUDA.
- **Git y pull requests (elegido por Lucas, 9/12/2026):** el trabajo se hace en el taller
  (`neural-networks`, privado) como siempre, en la rama del hilo. El proyecto tiene su repo
  propio desde ya, **privado hasta la etapa 6**: `Lucas-Arce6/digit-lens` (nombre provisorio, se
  puede renombrar), con su copia local en `publico/digit-lens`. Al cerrar cada etapa:
  `herramientas/exportar.py p02_numeros digit-lens` en una rama `etapa-N` de ese repo, un pull
  request con lo que trae la etapa, la revisión de código como comentarios del PR (plugin
  code-review, más el agente `revisor`) y merge con el OK de Lucas. Así, cuando sea público, se
  ven seis PRs revisados. En el taller, la rama del hilo pasa a `main` con el mismo OK.

## Enfoques considerados
**1. Dónde piensa la red cuando dibujás**

| Enfoque | A favor | En contra |
|---|---|---|
| **En el servidor: la página manda el dibujo a FastAPI, que corre la red** (elegido) | Todo en Python y testeable con pytest; el paso que centra y achica el dibujo existe una sola vez; FastAPI hace el trabajo de verdad (lo que piden los avisos) | Online depende de un servidor: en Render gratis tarda cerca de un minuto en despertar |
| En el navegador: la red se exporta (ONNX) y piensa en la página | Demo online instantánea y gratis, sin servidor | El paso de centrar y achicar se escribe dos veces (Python y JavaScript) y tiene que dar igual; FastAPI quedaría solo para el SQL |
| Las dos | Lo mejor de cada una | Doble mantenimiento. Queda como opción para la etapa 6, solo si Render resulta muy lento |

**2. Qué red**

| Enfoque | A favor | En contra |
|---|---|---|
| **Las dos, en orden** (elegido): primero una red "como la de los autos pero grande" (cada píxel es un sensor), después una convolucional | La primera es el puente con el Proyecto 1; la convolucional acierta más con dibujos corridos y sus lupitas son lo que se ve encenderse | Un poco más de trabajo en la etapa 2 |
| Solo la red simple | Más corta | Lo que se enciende no se entiende a simple vista; peor con dibujos corridos |
| Solo la convolucional | Va directo a la mejor | Se saltea el puente con los autos |

## Cómo funciona (decidido)
- **Datos** (`digits/data.py`): MNIST con `torchvision.datasets`. Los 60.000 de entrenamiento se
  parten en 55.000 para entrenar y 5.000 de **validación**: el modelo que se guarda es el de la
  época con mejor acierto en validación (la lección del campeón del Parque). Los 10.000 de test
  se usan solo para el número final.
- **Red simple** (`digits/models.py`, `MLP`): 784 entradas (los píxeles), una capa oculta y 10
  salidas (una por número). Se le puede mirar "qué busca cada neurona": sus 784 pesos dibujados
  como una imagen de 28×28, con el código de colores del Proyecto 1 (azul suma, naranja resta).
- **Red convolucional** (`CNN`): dos capas de lupitas (pocas: del orden de 8 y 16, para que se
  puedan mostrar todas) y una capa final que decide. Es la que usa la app.
- **Entrenamiento** (`digits/training.py`, programa `train.py`): por épocas, con perillas para la
  red, el ritmo de aprendizaje (`lr`), el tamaño de tanda (`batch_size`), las épocas, fp16
  (`use_amp`) y "practicar con dibujos movidos" (`augment`: corrimientos y giros chicos al azar,
  para la diferencia con los dibujos de Lucas). Guarda el CSV por época en `runs/p02/`, los
  gráficos (error y acierto, entrenamiento contra validación) y una **galería de errores** (los
  números de test que la red erró, con lo que dijo y lo que era).
- **Preparar el dibujo** (`digits/preprocess.py`): convierte el dibujo del navegador en una
  imagen como las de MNIST: tinta clara sobre fondo oscuro, recortada al número, achicada para
  que entre en 20×20 sin deformarse y centrada en 28×28 por su "centro de peso" (como se armó
  MNIST). Es la pieza que hace que dibujar chico, grande o en una esquina dé lo mismo. Perilla
  para apagar el centrado y ver qué pasa.
- **La red que usa la app** viaja con el proyecto (`models/`, pesos chicos, menos de 1 MB) para
  que la app ande sin entrenar, como `champions/` en el Proyecto 1. Se carga con
  `torch.load(..., weights_only=True)`. Ojo: `.gitignore` ignora `*.pt` (hace falta una excepción
  para esa carpeta o otra extensión).
- **La app** (`app/`, FastAPI): `GET /` sirve la página; `POST /api/predict` recibe el dibujo y
  devuelve el número, las 10 confianzas, la imagen de 28×28 que vio la red y las lupitas de las
  dos capas (valores de 0 a 255, para que la respuesta sea chica). La página pide una predicción
  mientras dibujás (como mucho cada ~150 ms) y al soltar el trazo. Se dibuja con mouse, lápiz o
  dedo (pointer events), así también anda en el celular.
- **Idioma de la página:** castellano e inglés, según el idioma del navegador, con un botón para
  cambiarlo (unas pocas decenas de textos en una tabla). Lucas la usa en castellano; quien la
  abre desde afuera, en inglés.
- **SQL** (`digits/db.py`, etapa 5): SQLite con `sqlite3` y SQL escrito a mano (que se vea, para
  aprenderlo; sin ORM). Un dibujo se guarda cuando lo confirmás ("acertó") o lo corregís ("era el
  7"): así cada fila tiene la respuesta correcta. Guarda la imagen de 28×28, lo que dijo la red,
  su confianza, lo que era, el modo (libre o examen) y la versión del modelo. Una vista "tu letra
  contra MNIST" muestra, con consultas SQL (`GROUP BY`), el acierto con tus dibujos, el acierto
  por número y las confusiones más comunes.
- **Modo examen** (etapa 5), para medir sin hacer trampa sin querer: con las barras en vivo,
  uno corrige el trazo hasta que la red acierta, y el acierto medido sale inflado. En el examen
  la página pide un número ("dibujá un 7"), esconde la respuesta hasta que terminás y recién ahí
  la muestra. El acierto "tu letra contra MNIST" se calcula solo con los dibujos del examen.
  Meta: 10 por número (100 dibujos, unos 10 minutos); con tan pocos, los números por dígito son
  aproximados y así se dice.
- **Si tu letra sale muy por debajo de MNIST:** no hay un umbral fijo. Las perillas para
  achicar la diferencia son `augment` (practicar con dibujos movidos) y el preparado del
  dibujo; se reentrena y se vuelve a medir con un examen nuevo. Es parte de las perillas de la
  etapa 5.
- **Docker** (etapa 5): un `Dockerfile` con Python 3.13, PyTorch solo CPU (imagen más chica) y la
  app. Se prueba con `docker build` y `docker run` en la compu de Lucas.
- **Evolución contra corrección de errores** (etapa 3, `evolve.py`): la misma red simple,
  entrenada de las dos formas con el mismo tiempo en la GPU. La evolución es la del Proyecto 1
  (élite, torneo, cruce, mutación) reescrita en PyTorch, con la población entera evaluada de una.
  Se repite con redes de distinto tamaño para ver que, cuanto más grande la red, más se queda
  atrás la evolución (el cerebro de los autos tenía 74 números; la red simple de MNIST, unos
  100.000). Resultado: un gráfico de acierto contra segundos y `experimentos/p02_evolucion.md`.

## Etapas (reemplazan las del ROADMAP)
1. **PyTorch con la GPU:** instalar PyTorch con CUDA, `gpu_check.py` (versión, GPU, memoria
   libre) y una carrera CPU contra GPU contra GPU en fp16 con la misma cuenta grande.
2. **Entrenar las dos redes con MNIST:** ver bajar el error y subir el acierto, la galería de
   errores, qué busca cada neurona de la red simple y fp16 como perilla.
3. **Evolución contra corrección de errores** (el experimento de arriba).
4. **La app:** FastAPI, la página para dibujar y "ver lo que ve la red".
5. **SQL y Docker:** guardar dibujos y correcciones, medir tu letra contra MNIST con el modo
   examen y empaquetar la app en Docker.
6. **Publicarlo:** repo público, README en inglés con resumen en español, GIF, demo online, post
   de LinkedIn y práctica de entrevista. Nada público sin el OK de Lucas.

## Estructura
```
proyectos/p02_numeros/
  digits/       lógica: config, datos, preparar el dibujo, redes, entrenamiento, evolución, SQL
  app/          FastAPI (main.py) y la página (static/: html, css, js, fuentes)
  models/       la red que usa la app
  tests/        test_p02_<tema>.py
  docs/         este diseño, los planes y los tours por etapa
  gpu_check.py  etapa 1
  train.py      etapa 2
  evolve.py     etapa 3
  serve.py      etapa 4: levanta la app (botón en VS Code)
  Dockerfile    etapa 5
  conftest.py   cada test en su carpeta temporal, como en el Proyecto 1
```
Nombres de código en inglés (portfolio); comentarios y docstrings en español. Cada programa nuevo
suma su botón en `.vscode/launch.json`.

## Dirección visual (para que no parezca IA genérica)
**Idea (propuesta, se termina con el skill frontend-design en la etapa 4):** una hoja de cuaderno
cuadriculado. Fondo de papel claro con la cuadrícula celeste suave, el trazo en tinta azul de
birome, y "lo que ve la red" dibujado como 28×28 cuadraditos de esa misma cuadrícula (la red ve
cuadraditos, no trazos). Las barras del 0 al 9 como un gráfico hecho con regla; un solo color de
acento para el número elegido. Tipografía libre (OFL) con carácter, incluida en el proyecto. Los
gráficos de entrenamiento siguen el skill de dataviz, con la paleta validada. Cada pantalla se
revisa con una captura.

## Lo que queda para quien construye
- Tamaños exactos de las redes y valores iniciales de las perillas (los que entrenen bien en
  pocos minutos).
- Cómo viaja el dibujo del navegador a FastAPI (por ejemplo, PNG o una grilla de píxeles), y el
  ritmo exacto de las predicciones en vivo.
- El diseño fino de la página y la fuente, con frontend-design.
- Las columnas exactas de la tabla de dibujos.
- Las perillas de la evolución en la etapa 3.

## Para decidir más adelante (con datos)
- **Demo online (etapa 6):** Render gratis (512 MB de memoria, 0,1 de CPU, despierta en cerca de
  un minuto, borra los archivos al reiniciar) contra otras opciones (pagar un plan que no se
  duerme, u otra plataforma), medido con la imagen de Docker real; si cuesta plata, decide Lucas.
  Para no cerrar la puerta del navegador: la etapa 4 deja la red convolucional exportable a ONNX
  (capas comunes) y el preparado del dibujo con pasos simples, fáciles de reescribir en
  JavaScript. Propuesta: la demo online no guarda dibujos (el disco se borra y serían dibujos de
  desconocidos); el SQL se muestra en la compu y en el README.
- Nombre definitivo del repo (hoy `digit-lens`, provisorio).
