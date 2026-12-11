# Tour de la etapa 6: publicarlo

Una ficha por pieza nueva. Sin fórmulas: qué hace, qué recibe y devuelve, qué perilla la
controla y qué síntoma da si anda mal.

![Dibujando un 9: con el círculo solo, la red dice 0; con el palo, 9](media/draw-a-nine.gif)

## La idea en una línea
Pasar del **taller a la vidriera**, como en los autos, con una diferencia: esta app necesita un
servidor que piense. La solución es un **local con la cocina en otra cuadra**. La vidriera (la
página) está en GitHub Pages: gratis y abre al instante. La cocina (la API con la red) está en
Render: gratis, pero se apaga si nadie pide nada en 15 minutos y tarda unos 40 s en prender
los hornos (medido: 37,5 s, y después 0,3 s por pedido). Mientras tanto, un cartel en la vidriera avisa y te deja ir dibujando.

```
 el navegador de un visitante
   │  1. pide la página ──────────────►  GitHub Pages (index.html, app.js, estilos)
   │  2. pide la ficha de la red ─────►  Render: la imagen de Docker de la etapa 5,
   │  3. manda los trazos ────────────►  arrancada con --no-db y --allow-origin
   ◄─────── número, barras, grilla y lupitas
```

## 1. El modo demo (`serve.py --no-db`)
- **Qué hace:** arranca la app sin base de datos. Es la app de la etapa 4: dibujar y ver lo que
  ve la red. Sin pestañas de Examen ni Tu letra, y con una nota al pie que dice que el examen
  corre en tu compu, con el link a GitHub.
- **Por qué:** el disco gratis de Render se borra en cada reinicio, y no está bueno guardar
  dibujos de desconocidos. Además el examen guarda un plan por base: dos visitantes a la vez se
  pisarían el turno.
- **Recibe → devuelve:** nada nuevo; la ficha de la red dice `saving: false` y la página esconde
  lo que necesita guardar.
- **Síntoma si anda mal:** en la compu desaparecieron las pestañas → arrancaste con `--no-db`
  (el botón "Números: la app" no lo usa).

## 2. El portero (`--allow-origin`, `digits/origin.py` y CORS en `app/main.py`)
- **Qué hace:** el navegador, por seguridad, no deja que una página le hable a un servidor de
  otro sitio, salvo que el servidor diga "a esa página la dejo". Es el portero con la lista de
  invitados: `https://lucas-arce6.github.io` está en la lista; cualquier otra página, no.
- **Ojo con cómo se escribe:** el navegador compara letra por letra. Con barra final
  (`https://lucas-arce6.github.io/`) o con ruta (`.../digit-lens`) nunca coincide, y la página
  fallaría sin decir por qué. Por eso `check_origin` frena al arrancar con un mensaje claro (las
  mayúsculas las arregla solo: el navegador manda todo en minúsculas).
- **Qué no hace:** no es una contraseña. Un programa que no es un navegador (curl, Python) le
  puede pedir igual a la API. Solo frena a otras páginas web.
- **Síntoma si anda mal:** la página muestra "No pude hablar con el servidor" y en F12 → Console
  aparece un error rojo con "CORS" → la dirección de `--allow-origin` no es la de la página.

## 3. La página aparte (`build_page.py`)
- **Qué hace:** copia la página de la app (`app/static/`) a otra carpeta con un solo cambio: le
  escribe la dirección de la API en una etiqueta `<meta name="digit-lens-api">`. En la app de la
  compu esa etiqueta está vacía, y vacía quiere decir "la API está donde está la página".
- **Recibe → devuelve:** la dirección de la API → la carpeta `build/page`, lista para GitHub
  Pages. Con `--serve 8011` la arma en una carpeta temporal y la sirve para probarla.
- **Cuidado incluido:** nunca escribe sobre una carpeta que ya tiene cosas.
- **Síntoma si anda mal:** la página online pide la ficha a `lucas-arce6.github.io/api/model`
  (404) → se publicó `app/static` sin pasar por `build_page.py`.

## 4. El cartel de "despertando" (`app.js`, `fetchModel`)
- **Qué hace:** al abrir, la página pide la ficha de la red. Si en 2,5 segundos no llegó, avisa:
  "Despertando al servidor: tarda cerca de un minuto. Podés ir dibujando". Si el pedido falla,
  reintenta cada 5 segundos (cada intento espera como mucho 20). A los 3 minutos se rinde y dice
  "No pude hablar con el servidor". Lo que dibujaste mientras tanto, la red lo lee apenas
  despierta. Mientras espera no manda dibujos: un solo pedido por vez, no uno cada 150 ms.
- **Si se duerme con la página abierta** (volviste después de 20 minutos), pasa lo mismo: el
  dibujo que no llegó dispara el cartel y la espera, y sale apenas el servidor contesta.
- **Solo online:** en la compu (API vacía) no hay cartel: si serve.py no está corriendo, el
  mensaje es el de siempre.
- **Perillas:** al principio de `app.js`, `WAKE_NOTICE_MS` (cuándo avisar), `WAKE_RETRY_MS`
  (cada cuánto reintentar), `WAKE_ATTEMPT_MS` (cuánto espera cada intento) y `WAKE_GIVE_UP_MS`
  (cuándo rendirse).
- **Lo que no puede saber:** para el navegador, "servidor dormido", "portero que no te deja
  pasar" y "sin internet" se ven igual: el pedido falla. Por eso, si `--allow-origin` está mal, el
  cartel dura 3 minutos antes de decir "No pude hablar".
- **Síntoma si anda mal:** el cartel no se va nunca → la API no arrancó; en Render, mirá los
  logs del servicio.

## 5. La receta para Render (`render.yaml`)
- **Qué hace:** le dice a Render cómo armar y arrancar la cocina: la misma imagen de Docker de
  la etapa 5, plan gratis, con el comando de la demo (`--no-db`, `--allow-origin`, puerto 10000,
  que es donde Render manda los pedidos). Render pregunta `/api/model` para saber si está viva.
  Y `OMP_NUM_THREADS=1`: con una décima de CPU, PyTorch armaría un hilo por núcleo de la máquina
  y se pisarían entre ellos; uno solo alcanza para una red tan chica.
- **En la vida real:** el servicio `digit-lens` lo creé con el conector de Render, con estos
  mismos valores (región Virginia, la más cerca de Argentina). Ese conector no deja poner el
  chequeo de `/api/model`: si lo querés, va en Settings → Health Check Path del panel de Render.
- **Un test lo vigila:** toma el comando del archivo, lo corre con un servidor de mentira y
  chequea que no guarde y que deje pasar a la página.
- **Síntoma si anda mal:** Render dice que el servicio no responde → escuchó en otro puerto o
  en 127.0.0.1 (adentro de la caja tiene que ser 0.0.0.0).

## 6. Los controles automáticos (`.github/workflows/`)
- **`tests.yml`:** en cada push y pull request, una máquina de GitHub con Linux instala todo
  (PyTorch solo CPU, `requirements-ci.txt`) y corre ruff y los tests. Es la VTV: la tilde verde
  que ve cualquiera que entra al repo. Un test vigila que `requirements-ci.txt` tenga las mismas
  versiones que el de tu compu.
- **`page.yml`:** en cada push a main arma la página con `build_page.py` y la publica en GitHub
  Pages. Arriba tiene `API_URL`: la dirección que da Render.
- **Síntoma si anda mal:** cruz roja en GitHub → se abre el paso que falló y se lee qué test o
  qué línea.

## 7. El gráfico en inglés (`evolve.py --redraw ... --lang en`)
- **Qué hace:** vuelve a dibujar el gráfico de la etapa 3 con la carrera que ya quedó guardada
  (`resumen.csv` y `carrera.csv`), sin entrenar de nuevo, en castellano o en inglés. Así el
  gráfico del README tiene exactamente los números del experimento.
- **Prueba de que no cambia nada:** redibujado en castellano, sale el mismo archivo, byte por
  byte, que el de la etapa 3.

## 8. El camarógrafo (`herramientas/p02_grabar.mjs`, solo en el taller)
- **Qué hace:** abre la app en un Chromium sin ventana, dibuja un 9 con el "mouse" y graba cada
  cuadro con su hora. ffmpeg arma el GIF del README y el video para LinkedIn. Como en los autos:
  el GIF sale de la app de verdad, no de un editor de video.
- **Por qué un 9:** con el círculo solo, la red dice "un 0, segura al 100%"; con el palo, "un 9".
  Se ve la red cambiar de opinión, y de paso, que el 100% no es una probabilidad real (ver la
  guía de entrevista).

## 9. El README
- **Qué tiene, en orden:** el GIF, el link a la demo (avisando que puede tardar un minuto), qué
  hace, resultados con números (la red, el preparado, evolución contra backprop, la GPU), las
  decisiones con su porqué, cómo correrlo, los seis pull requests y un resumen en castellano.
- **Regla:** cada número sale de un programa o de un experimento del repo.
