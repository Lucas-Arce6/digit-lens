/* digit-lens: dibujar, pedirle a la red que adivine y mostrar lo que vio.

   Sin framework, en cuatro partes:
   1. Textos en castellano e inglés (TEXTS) y el botón para cambiar de idioma.
   2. El lienzo: los trazos con pointer events (mouse, lápiz y dedo).
   3. Los pedidos a la API: como mucho uno cada 150 ms y nunca dos a la vez.
   4. Dibujar la respuesta: el número, las barras, la grilla de 28×28 y las lupitas. */

"use strict";

const PREDICT_EVERY_MS = 150; // pedidos mientras dibujás: como mucho uno cada 150 ms
// Grosor del trazo en pantalla, contra el lado del lienzo. Es solo para verlo: el servidor
// redibuja el número con su propio grosor (la perilla pen_ratio).
const PEN_ON_SCREEN = 0.055;
const MIN_STEP_PX = 1.5; // puntos más juntos que esto no agregan nada al trazo
const SURE = 0.8; // desde acá, "está segura"
const TORN = 0.5; // por debajo, "no se decide"
const LANG_KEY = "digit-lens-lang";

// --- 1. Textos ---------------------------------------------------------------------------
const TEXTS = {
  es: {
    langGroup: "Idioma",
    title: "Dibujá un número y mirá cómo lo ve la red",
    lead: "Una red neuronal convolucional adivina mientras dibujás. No hace falta apretar nada.",
    drawCaption: "Tu dibujo",
    padAria: "Lienzo para dibujar un número",
    padHint: "Dibujá acá un número del 0 al 9",
    undo: "Deshacer trazo",
    clear: "Borrar",
    seenCaption: "Lo que ve la red",
    seenAria: "La imagen de 28 por 28 cuadraditos que recibe la red",
    seenNote:
      "28 × 28 cuadraditos: tu número recortado, achicado y centrado como los de MNIST, " +
      "con los que aprendió.",
    rawNote:
      "El preparado del dibujo está apagado (center_drawing=no): la red ve el lienzo " +
      "entero, achicado tal cual.",
    answerCaption: "Qué número cree que es",
    barsAria: "Confianza para cada número",
    barsNote: "Cada cuadradito de una barra es un 10%.",
    waiting: "Empezá a dibujar y acá aparece su respuesta.",
    sure: (d, p) => `Es un ${d}. Está segura al ${p}.`,
    unsure: (d, p, d2, p2) => `Cree que es un ${d} (${p}), pero duda con el ${d2} (${p2}).`,
    torn: (d, p, d2, p2) => `No se decide: un ${d} (${p}) o un ${d2} (${p2}).`,
    offline:
      "No pude hablar con la app. Fijate que serve.py siga corriendo y volvé a dibujar.",
    tooBig: "El dibujo tiene demasiados puntos. Deshacé algún trazo o borralo.",
    rejected: "La app no pudo leer este dibujo. Borralo y probá de nuevo.",
    insideTitle: "Por dentro: las lupitas",
    insideLead:
      "Entre la grilla y la respuesta, la red pasa tu número por dos capas de lupitas. " +
      "Cada lupita busca un rasgo y se enciende (más tinta) donde lo encuentra.",
    layer1Title: (n) => `Primera capa: ${n} lupitas de 3 × 3`,
    layer1Note:
      "Arriba de cada mapa, lo que busca su lupita: azul, quiere tinta; naranja, quiere fondo.",
    layer1Aria: (n) => `Los mapas de las ${n} lupitas de la primera capa`,
    layer2Title: (n) => `Segunda capa: ${n} lupitas`,
    layer2Note:
      "Miran los mapas de la primera capa, achicados a 14 × 14, y combinan rasgos: una " +
      "curva arriba, una raya al costado.",
    layer2Aria: (n) => `Los mapas de las ${n} lupitas de la segunda capa`,
    insideEnd:
      "La última capa junta todos estos mapas y reparte la confianza entre los 10 números.",
    about: (params, acc, tests) =>
      `Red convolucional de ${params} números ajustables, entrenada en PyTorch con los ` +
      `números escritos a mano de MNIST.` +
      (acc ? ` En un examen con ${tests} números que nunca vio, acierta el ${acc}.` : ""),
    apiLink: "La API, documentada por FastAPI",
  },
  en: {
    langGroup: "Language",
    title: "Draw a digit and see how the network sees it",
    lead: "A convolutional neural network guesses while you draw. No need to press anything.",
    drawCaption: "Your drawing",
    padAria: "Canvas to draw a digit",
    padHint: "Draw a digit from 0 to 9 here",
    undo: "Undo stroke",
    clear: "Clear",
    seenCaption: "What the network sees",
    seenAria: "The 28 by 28 square image the network receives",
    seenNote:
      "28 × 28 squares: your digit cropped, shrunk and centered like the MNIST digits it " +
      "learned from.",
    rawNote:
      "Drawing preparation is off (center_drawing=no): the network sees the whole canvas, " +
      "shrunk as it is.",
    answerCaption: "Which digit it thinks it is",
    barsAria: "Confidence for each digit",
    barsNote: "Each square of a bar is 10%.",
    waiting: "Start drawing and its answer shows up here.",
    sure: (d, p) => `It's a ${d}, ${p} sure.`,
    unsure: (d, p, d2, p2) => `It thinks it's a ${d} (${p}), but the ${d2} is close (${p2}).`,
    torn: (d, p, d2, p2) => `It can't decide: a ${d} (${p}) or a ${d2} (${p2}).`,
    offline: "Can't reach the app. Check that serve.py is still running, then draw again.",
    tooBig: "The drawing has too many points. Undo a stroke or clear it.",
    rejected: "The app couldn't read this drawing. Clear it and try again.",
    insideTitle: "Inside: the lenses",
    insideLead:
      "Between the grid and the answer, the network passes your digit through two layers " +
      "of lenses. Each lens looks for one feature and lights up (more ink) where it finds it.",
    layer1Title: (n) => `First layer: ${n} lenses of 3 × 3`,
    layer1Note: "Above each map, what its lens looks for: blue wants ink, orange wants background.",
    layer1Aria: (n) => `Maps of the ${n} lenses of the first layer`,
    layer2Title: (n) => `Second layer: ${n} lenses`,
    layer2Note:
      "They look at the first layer's maps, shrunk to 14 × 14, and combine features: a curve " +
      "on top, a stroke on the side.",
    layer2Aria: (n) => `Maps of the ${n} lenses of the second layer`,
    insideEnd: "The last layer gathers all these maps and splits its confidence across the 10 digits.",
    about: (params, acc, tests) =>
      `A convolutional network with ${params} adjustable numbers, trained in PyTorch on ` +
      `MNIST's handwritten digits.` +
      (acc ? ` On a test of ${tests} digits it never saw, it gets ${acc} right.` : ""),
    apiLink: "The API, documented by FastAPI",
  },
};

// --- Estado y piezas de la página ----------------------------------------------------------
const state = {
  lang: "es",
  strokes: [], // cada trazo: puntos [x, y] como fracción del lienzo (de 0 a 1)
  current: null, // el trazo que se está dibujando
  pointerId: null, // el dedo (o mouse) que dibuja: uno por vez
  model: null, // la ficha de /api/model
  loadingModel: false,
  result: null, // la última respuesta de /api/predict, ya decodificada
  problem: null, // null, "offline", "tooBig" o "rejected"
  generation: 0, // sube con Borrar y Deshacer: las respuestas de dibujos viejos se descartan
  inFlight: false,
  dirty: false, // el dibujo cambió desde el último pedido
  timer: null,
  lastSent: -Infinity,
  finalPending: false, // el próximo resultado es el de un trazo terminado: se anuncia
};

const $ = (id) => document.getElementById(id);
const el = {
  pad: $("pad"),
  padBox: $("pad-box"),
  hint: $("pad-hint"),
  undo: $("undo"),
  clear: $("clear"),
  seen: $("seen"),
  bars: $("bars"),
  digit: $("verdict-digit"),
  verdict: $("verdict-text"),
  rawNote: $("raw-note"),
  seenNote: $("seen-note"),
  layers: [$("layer-1"), $("layer-2")],
  layerTitles: [$("layer-1-title"), $("layer-2-title")],
  about: $("about"),
  announce: $("announce"),
};

const style = getComputedStyle(document.documentElement);
const cssColor = (name) => style.getPropertyValue(name).trim();
const COLOR = {
  accent: cssColor("--accent"),
  negative: cssColor("--negative"),
  grid: cssColor("--grid"),
  gridStrong: cssColor("--grid-strong"),
};
const SQ = parseFloat(cssColor("--sq"));

function rgb(hex) {
  const n = parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255];
}

function t(key, ...args) {
  const value = TEXTS[state.lang][key];
  return typeof value === "function" ? value(...args) : value;
}

function percent(value) {
  return `${Math.round(value * 100)}%`;
}

function percentFine(value) {
  const text = (value * 100).toFixed(2);
  return `${state.lang === "es" ? text.replace(".", ",") : text}%`;
}

function count(n) {
  return new Intl.NumberFormat(state.lang === "es" ? "es-AR" : "en-US").format(n);
}

function pickLanguage() {
  try {
    const saved = localStorage.getItem(LANG_KEY);
    if (saved in TEXTS) return saved;
  } catch {
    // sin localStorage (modo privado estricto): se elige por el navegador
  }
  const browser = (navigator.languages && navigator.languages[0]) || navigator.language || "";
  return browser.toLowerCase().startsWith("es") ? "es" : "en";
}

function applyLanguage(lang) {
  state.lang = lang;
  document.documentElement.lang = lang;
  try {
    localStorage.setItem(LANG_KEY, lang);
  } catch {
    // no se recuerda, pero anda igual
  }
  for (const node of document.querySelectorAll("[data-i18n]")) {
    node.textContent = t(node.dataset.i18n);
  }
  for (const node of document.querySelectorAll("[data-i18n-aria]")) {
    node.setAttribute("aria-label", t(node.dataset.i18nAria));
  }
  for (const button of document.querySelectorAll("[data-lang]")) {
    button.setAttribute("aria-pressed", String(button.dataset.lang === lang));
  }
  renderModel();
  renderVerdict();
}

// --- 2. El lienzo ---------------------------------------------------------------------------
const padCtx = el.pad.getContext("2d");
const seenCtx = el.seen.getContext("2d");

/** Ajusta los píxeles reales del lienzo a su tamaño en pantalla (nítido en pantallas densas). */
function fitCanvas(canvas, ctx) {
  const ratio = window.devicePixelRatio || 1;
  const { width, height } = canvas.getBoundingClientRect();
  canvas.width = Math.max(1, Math.round(width * ratio));
  canvas.height = Math.max(1, Math.round(height * ratio));
  ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
  return { width, height };
}

function padSize() {
  const { width, height } = el.pad.getBoundingClientRect();
  return { width, height };
}

/** Dónde está el puntero, como fracción del lienzo (de 0 a 1).
 *
 * Si el trazo se sale del lienzo, se lo frena en el borde, como una birome contra una regla:
 * así la red recibe exactamente lo que se ve en pantalla, y no tinta invisible de afuera. */
function padPoint(event) {
  const box = el.pad.getBoundingClientRect();
  const inside = (value) => Math.min(1, Math.max(0, value));
  return [
    inside((event.clientX - box.left) / box.width),
    inside((event.clientY - box.top) / box.height),
  ];
}

function preparePen() {
  const { width } = padSize();
  padCtx.strokeStyle = COLOR.accent;
  padCtx.fillStyle = COLOR.accent;
  padCtx.lineWidth = PEN_ON_SCREEN * width;
  padCtx.lineCap = "round";
  padCtx.lineJoin = "round";
}

function drawDot([x, y]) {
  const { width, height } = padSize();
  padCtx.beginPath();
  padCtx.arc(x * width, y * height, padCtx.lineWidth / 2, 0, Math.PI * 2);
  padCtx.fill();
}

function drawSegment([x0, y0], [x1, y1]) {
  const { width, height } = padSize();
  padCtx.beginPath();
  padCtx.moveTo(x0 * width, y0 * height);
  padCtx.lineTo(x1 * width, y1 * height);
  padCtx.stroke();
}

function redrawPad() {
  fitCanvas(el.pad, padCtx);
  preparePen();
  for (const stroke of state.strokes) {
    drawDot(stroke[0]);
    for (let i = 1; i < stroke.length; i++) drawSegment(stroke[i - 1], stroke[i]);
  }
}

function onPointerDown(event) {
  if (state.pointerId !== null) return; // ya hay un dedo dibujando
  if (event.pointerType === "mouse" && event.button !== 0) return;
  event.preventDefault();
  try {
    el.pad.setPointerCapture(event.pointerId); // seguir el trazo aunque salga del lienzo
  } catch {
    // sin captura, el trazo termina si sale del lienzo: se puede dibujar igual
  }
  state.pointerId = event.pointerId;
  state.current = [padPoint(event)];
  state.strokes.push(state.current);
  drawDot(state.current[0]);
  drawingChanged();
}

function onPointerMove(event) {
  if (event.pointerId !== state.pointerId) return;
  // El navegador junta varios movimientos entre cuadro y cuadro: se usan todos, así el trazo
  // sale suave aunque el mouse vaya rápido.
  const moves = event.getCoalescedEvents ? event.getCoalescedEvents() : [];
  const { width } = padSize();
  for (const move of moves.length ? moves : [event]) {
    const point = padPoint(move);
    const last = state.current[state.current.length - 1];
    if (Math.hypot(point[0] - last[0], point[1] - last[1]) * width < MIN_STEP_PX) continue;
    drawSegment(last, point);
    state.current.push(point);
  }
  schedulePrediction();
}

function onPointerUp(event) {
  if (event.pointerId !== state.pointerId) return;
  state.pointerId = null;
  state.current = null;
  state.finalPending = true;
  schedulePrediction();
}

function drawingChanged() {
  const empty = state.strokes.length === 0;
  el.hint.hidden = !empty;
  el.undo.disabled = empty;
  el.clear.disabled = empty;
  if (empty) {
    state.result = null;
    state.problem = null;
    renderResult();
  } else {
    schedulePrediction();
  }
}

function undoStroke() {
  if (state.pointerId !== null || state.strokes.length === 0) return;
  state.strokes.pop();
  state.generation++;
  state.finalPending = true;
  redrawPad();
  drawingChanged();
}

function clearDrawing() {
  if (state.pointerId !== null) return;
  state.strokes = [];
  state.generation++;
  state.dirty = false; // no queda nada por pedir ni por anunciar
  state.finalPending = false;
  redrawPad();
  drawingChanged();
}

// --- 3. Los pedidos a la API ---------------------------------------------------------------
/** Pide una predicción: enseguida si pasaron 150 ms desde la última, si no, al cumplirse. */
function schedulePrediction() {
  if (state.strokes.length === 0) return;
  state.dirty = true;
  if (state.inFlight || state.timer !== null) return; // al volver la que viaja, sale otra
  const wait = Math.max(0, state.lastSent + PREDICT_EVERY_MS - performance.now());
  state.timer = setTimeout(sendPrediction, wait);
}

async function sendPrediction() {
  state.timer = null;
  if (!state.dirty || state.strokes.length === 0) return;
  if (!state.model) loadModel(); // si la ficha no llegó al abrir la página, otra oportunidad
  state.dirty = false;
  state.inFlight = true;
  state.lastSent = performance.now();
  const generation = state.generation;
  const announceThis = state.finalPending && state.pointerId === null;
  const { width, height } = padSize();
  const round = (value) => Math.round(value * 10) / 10;
  const body = {
    width: Math.max(1, Math.round(width)),
    height: Math.max(1, Math.round(height)),
    strokes: state.strokes.map((stroke) => stroke.map(([x, y]) => [round(x * width), round(y * height)])),
  };
  try {
    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (generation !== state.generation) return; // es de un dibujo que ya no está
    if (response.status === 422) {
      const tooBig = await isTooBig(response);
      if (generation !== state.generation) return;
      state.problem = tooBig ? "tooBig" : "rejected";
    } else if (!response.ok) {
      state.problem = "offline";
    } else {
      const json = await response.json();
      // Mientras bajaba la respuesta se pudo apretar Borrar o Deshacer: se chequea otra vez.
      if (generation !== state.generation) return;
      state.problem = null;
      state.result = decodeResult(json);
    }
    renderResult();
    if (!state.problem && announceThis && !state.dirty) {
      state.finalPending = false;
      el.announce.textContent = el.verdict.textContent; // ya con la respuesta nueva
    }
  } catch {
    if (generation === state.generation) {
      state.problem = "offline";
      renderVerdict();
    }
  } finally {
    state.inFlight = false;
    if (state.dirty) schedulePrediction();
  }
}

/** ¿El 422 es por el tope de puntos? (los otros: un dibujo que la app no pudo leer). */
async function isTooBig(response) {
  try {
    const { detail } = await response.json();
    return Array.isArray(detail) && detail.some((error) => error.type === "too_long" ||
      String(error.msg).includes("too many points"));
  } catch {
    return false;
  }
}

function bytesFromBase64(text) {
  return Uint8Array.from(atob(text), (char) => char.charCodeAt(0));
}

function decodeResult(json) {
  return {
    digit: json.digit,
    confidences: json.confidences,
    image: bytesFromBase64(json.image),
    layers: json.layers.map((layer) => ({ ...layer, bytes: bytesFromBase64(layer.data) })),
  };
}

// --- 4. Dibujar la respuesta ---------------------------------------------------------------
function renderResult() {
  renderVerdict();
  renderBars();
  drawSeen();
  drawMaps();
}

function renderVerdict() {
  const result = state.result;
  if (state.problem) {
    el.digit.textContent = "";
    el.verdict.textContent = t(state.problem);
    return;
  }
  if (!result) {
    el.digit.textContent = "";
    el.verdict.textContent = t("waiting");
    return;
  }
  const order = [...result.confidences.keys()].sort(
    (a, b) => result.confidences[b] - result.confidences[a],
  );
  const [first, second] = order;
  const top = result.confidences[first];
  const args = [first, percent(top), second, percent(result.confidences[second])];
  el.digit.textContent = String(first);
  el.verdict.textContent = t(top >= SURE ? "sure" : top >= TORN ? "unsure" : "torn", ...args);
}

function buildBars() {
  for (let digit = 0; digit < 10; digit++) {
    const span = (className, text = "") => {
      const node = document.createElement("span");
      node.className = className;
      node.textContent = text;
      return node;
    };
    const track = span("bar-track");
    track.append(span("bar"));
    const row = document.createElement("li");
    row.append(span("bar-label", String(digit)), track, span("bar-value"));
    el.bars.append(row);
  }
}

function renderBars() {
  const rows = el.bars.children;
  for (let digit = 0; digit < 10; digit++) {
    const value = state.result ? state.result.confidences[digit] : 0;
    const row = rows[digit];
    row.classList.toggle("chosen", Boolean(state.result) && digit === state.result.digit);
    row.querySelector(".bar").style.width = `${value * 100}%`;
    // Los que quedan por debajo del 1% no se escriben: serían nueve "0%" que tapan lo que importa.
    row.querySelector(".bar-value").textContent = value >= 0.005 ? percent(value) : "";
  }
}

/** La imagen de 28×28 que vio la red: cada cuadradito, con tanta tinta como recibió. */
function drawSeen() {
  const { width } = fitCanvas(el.seen, seenCtx);
  const cell = width / 28;
  seenCtx.clearRect(0, 0, width, width);
  // La cuadrícula: la fina, una línea por cuadradito de la red, y la del cuaderno cada dos.
  for (let k = 1; k < 28; k++) {
    const at = Math.round(k * cell) + 0.5;
    seenCtx.strokeStyle = k % 2 === 0 ? COLOR.grid : "rgba(214, 228, 239, 0.55)";
    seenCtx.lineWidth = 1;
    seenCtx.beginPath();
    seenCtx.moveTo(at, 0);
    seenCtx.lineTo(at, width);
    seenCtx.moveTo(0, at);
    seenCtx.lineTo(width, at);
    seenCtx.stroke();
  }
  if (!state.result) return;
  const [r, g, b] = rgb(COLOR.accent);
  const image = state.result.image;
  for (let i = 0; i < image.length; i++) {
    if (image[i] === 0) continue;
    const row = Math.floor(i / 28);
    const col = i % 28;
    seenCtx.fillStyle = `rgba(${r}, ${g}, ${b}, ${image[i] / 255})`;
    const x = Math.round(col * cell);
    const y = Math.round(row * cell);
    seenCtx.fillRect(x, y, Math.round((col + 1) * cell) - x, Math.round((row + 1) * cell) - y);
  }
}

/** Pinta el mapa de una lupita (bytes de 0 a 255) en un lienzo chico: más tinta, más encendida.
 *
 * Cada capa viene escalada por su punto más encendido, y unos pocos puntos muy fuertes dejan
 * todo lo demás casi invisible. La raíz cuadrada realza lo tenue (0,25 se ve como 0,5) sin
 * cambiar el orden: lo más encendido sigue siendo lo de más tinta. Solo en las lupitas: la
 * grilla de 28×28 se muestra tal cual, porque es exactamente lo que recibe la red. */
function paintMap(canvas, bytes, offset, side) {
  const ctx = canvas.getContext("2d");
  const pixels = ctx.createImageData(side, side);
  const [r, g, b] = rgb(COLOR.accent);
  for (let i = 0; i < side * side; i++) {
    const ink = bytes ? Math.round(Math.sqrt(bytes[offset + i] / 255) * 255) : 0;
    pixels.data.set([r, g, b, ink], i * 4);
  }
  ctx.putImageData(pixels, 0, 0);
}

/** Lo que busca una lupita de la primera capa: azul quiere tinta, naranja quiere fondo. */
function paintKernel(canvas, weights) {
  const ctx = canvas.getContext("2d");
  const pixels = ctx.createImageData(3, 3);
  const positive = rgb(COLOR.accent);
  const negative = rgb(COLOR.negative);
  weights.flat().forEach((w, i) => {
    pixels.data.set([...(w >= 0 ? positive : negative), Math.round(Math.abs(w) * 255)], i * 4);
  });
  ctx.putImageData(pixels, 0, 0);
}

function buildTiles() {
  const info = state.model;
  info.layers.forEach((layer, index) => {
    const box = el.layers[index];
    box.replaceChildren();
    box.setAttribute("role", "img");
    for (let channel = 0; channel < layer.channels; channel++) {
      const tile = document.createElement("figure");
      tile.className = "tile";
      if (index === 0) {
        const kernel = document.createElement("canvas");
        kernel.className = "kernel";
        kernel.width = kernel.height = 3;
        paintKernel(kernel, info.kernels[channel]);
        tile.append(kernel);
      }
      const map = document.createElement("canvas");
      map.className = `map-${layer.side}`;
      map.width = map.height = layer.side;
      tile.append(map);
      box.append(tile);
    }
  });
  drawMaps();
}

function drawMaps() {
  if (!state.model) return;
  state.model.layers.forEach((layer, index) => {
    const maps = el.layers[index].querySelectorAll(`canvas.map-${layer.side}`);
    const bytes = state.result ? state.result.layers[index].bytes : null;
    const area = layer.side * layer.side;
    maps.forEach((canvas, channel) => paintMap(canvas, bytes, channel * area, layer.side));
  });
}

function renderModel() {
  const info = state.model;
  if (!info) return;
  const [first, second] = info.layers;
  el.layerTitles[0].textContent = t("layer1Title", first.channels);
  el.layerTitles[1].textContent = t("layer2Title", second.channels);
  el.layers[0].setAttribute("aria-label", t("layer1Aria", first.channels));
  el.layers[1].setAttribute("aria-label", t("layer2Aria", second.channels));
  el.about.textContent = t(
    "about",
    count(info.parameters),
    info.test_acc === null ? null : percentFine(info.test_acc),
    count(10000),
  );
  // Sin el preparado, la nota de "recortado y centrado" sería mentira: se cambia por el aviso.
  el.rawNote.hidden = info.center_drawing;
  el.seenNote.hidden = !info.center_drawing;
}

async function loadModel() {
  if (state.loadingModel) return;
  state.loadingModel = true;
  try {
    const response = await fetch("/api/model");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.model = await response.json();
    buildTiles();
    renderModel();
  } catch {
    state.problem = "offline";
    renderVerdict();
  } finally {
    state.loadingModel = false;
  }
}

/** Corre la cuadrícula de la página para que sus líneas sigan las del lienzo. */
function alignPageGrid() {
  const box = el.padBox.getBoundingClientRect();
  const x = (((box.left + window.scrollX + 1.5 - 1) % SQ) + SQ) % SQ;
  const y = (((box.top + window.scrollY + 1.5 - 1) % SQ) + SQ) % SQ;
  document.body.style.setProperty("--grid-x", `${x}px`);
  document.body.style.setProperty("--grid-y", `${y}px`);
}

function start() {
  buildBars();
  applyLanguage(pickLanguage());
  redrawPad();
  renderResult();
  alignPageGrid();

  el.pad.addEventListener("pointerdown", onPointerDown);
  el.pad.addEventListener("pointermove", onPointerMove);
  el.pad.addEventListener("pointerup", onPointerUp);
  el.pad.addEventListener("pointercancel", onPointerUp);
  el.undo.addEventListener("click", undoStroke);
  el.clear.addEventListener("click", clearDrawing);
  for (const button of document.querySelectorAll("[data-lang]")) {
    button.addEventListener("click", () => applyLanguage(button.dataset.lang));
  }
  document.addEventListener("keydown", (event) => {
    if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
      event.preventDefault();
      undoStroke();
    } else if (event.key === "Escape") {
      clearDrawing();
    }
  });
  // Si cambia el tamaño (girar el celular, achicar la ventana), se redibuja todo a la medida.
  new ResizeObserver(() => {
    redrawPad();
    drawSeen();
    alignPageGrid();
  }).observe(el.padBox);
  window.addEventListener("resize", alignPageGrid);
  document.fonts.ready.then(alignPageGrid);

  loadModel();
}

start();
