/* digit-lens: dibujar, pedirle a la red que adivine y mostrar lo que vio.

   Sin framework, en ocho partes:
   1. Textos en castellano e inglés (TEXTS) y el botón para cambiar de idioma.
   2. El lienzo: los trazos con pointer events (mouse, lápiz y dedo).
   3. Los pedidos a la API: como mucho uno cada 150 ms y nunca dos a la vez.
   4. Dibujar la respuesta: el número, las barras, la grilla de 28×28 y las lupitas.
   5. (Etapa 5) Las pestañas y "¿acertó?": guardar el dibujo con la respuesta correcta.
   6. (Etapa 5) El examen: pide un número por turno y no muestra nada hasta el final.
   7. (Etapa 5) Tu letra: el boletín que arman las consultas SQL.
   8. El ejemplo que se dibuja solo al abrir, y la lupa que une el dibujo con lo que ve la red. */

"use strict";

const PREDICT_EVERY_MS = 150; // pedidos mientras dibujás: como mucho uno cada 150 ms
// Grosor del trazo en pantalla, contra el lado del lienzo. Es solo para verlo: el servidor
// redibuja el número con su propio grosor (la perilla pen_ratio).
const PEN_ON_SCREEN = 0.055;
const MIN_STEP_PX = 1.5; // puntos más juntos que esto no agregan nada al trazo
const SURE = 0.8; // desde acá, "está segura"
const TORN = 0.5; // por debajo, "no se decide"
const LANG_KEY = "digit-lens-lang";
const EXAM_KEY = "digit-lens-exam"; // el examen en curso, para seguirlo si recargás la página
const VIEWS = { "#dibujar": "draw", "#examen": "exam", "#tu-letra": "report" };

// --- 1. Textos ---------------------------------------------------------------------------
const TEXTS = {
  es: {
    langGroup: "Idioma",
    title: "Dibujá un número",
    lead: "Una red neuronal chica lo lee mientras dibujás.",
    leadMore: "Mirá la imagen que recibe, qué tan segura está y qué se enciende adentro.",
    sampleCaption: "Un ejemplo",
    drawCaption: "Tu dibujo",
    padAria: "Lienzo para dibujar un número",
    padHint: "Dibujá acá un número del 0 al 9",
    undo: "Deshacer",
    clear: "Borrar",
    seenCaption: "Lo que ve la red",
    seenAria: "La imagen de 28 por 28 cuadraditos que recibe la red",
    seenNote:
      "28 × 28 cuadraditos, con tu número siempre recortado y centrado. Probá con uno chiquito " +
      "en una esquina: también lo lee.",
    rawNote:
      "El preparado del dibujo está apagado (center_drawing=no): la red ve el lienzo " +
      "entero, achicado tal cual.",
    answerCaption: "Su respuesta",
    barsAria: "Confianza para cada número",
    barsNote: "Cada cuadradito de una barra es un 10%.",
    waiting: "Empezá a dibujar y acá aparece su respuesta.",
    sure: (d, p) => `Es un ${d}. Está segura al ${p}.`,
    unsure: (d, p, d2, p2) => `Cree que es un ${d} (${p}), pero duda con el ${d2} (${p2}).`,
    torn: (d, p, d2, p2) => `No se decide: un ${d} (${p}) o un ${d2} (${p2}).`,
    offline:
      "No pude hablar con la app. Fijate que serve.py siga corriendo y volvé a dibujar.",
    // Etapa 6, la demo online
    waking: "Despertando al servidor: tarda cerca de un minuto. Podés ir dibujando.",
    wakeNote: "El servidor gratis se duerme después de 15 minutos sin visitas.",
    offlineDemo: "No pude hablar con el servidor. Probá recargar la página en un rato.",
    demoNote:
      "Esta versión online no guarda dibujos. El examen de 100 números a ciegas y el " +
      "boletín de tu letra, armado con SQL, corren en tu compu:",
    demoLink: "el código en GitHub",
    tooBig: "El dibujo tiene demasiados puntos. Deshacé algún trazo o borralo.",
    rejected: "La app no pudo leer este dibujo. Borralo y probá de nuevo.",
    insideTitle: "Lo que se enciende adentro",
    insideLead:
      "Entre la grilla y la respuesta, la red pasa tu número por dos capas de lupitas. " +
      "Cada lupita busca un rasgo y se enciende (más tinta) donde lo encuentra.",
    layer1Title: (n) => `Primera capa: ${n} lupitas de 3 × 3`,
    layer1Note:
      "Al costado de cada mapa, lo que busca su lupita: azul, quiere tinta; naranja, quiere fondo.",
    layer1Aria: (n) => `Los mapas de las ${n} lupitas de la primera capa`,
    layer2Title: (n) => `Segunda capa: ${n} lupitas`,
    layer2Note:
      "Miran los mapas de la primera capa, achicados a la mitad, y combinan rasgos: una curva " +
      "arriba, una raya al costado.",
    layer2Aria: (n) => `Los mapas de las ${n} lupitas de la segunda capa`,
    insideEnd:
      "La última capa junta todos estos mapas y reparte la confianza entre los 10 números.",
    about: (params, acc, tests) =>
      `Es una red convolucional de ${params} números ajustables, entrenada en PyTorch con los ` +
      `números escritos a mano de MNIST.` +
      (acc ? ` En un examen con ${tests} números que nunca vio, acierta el ${acc}.` : ""),
    aboutTitle: "Qué tan bien lee",
    aboutMine:
      "De 100 números escritos por mí, en un examen a ciegas, leyó bien 88. Lo que más le cuesta " +
      "son mis 1: los hago con una bandera larga, y algunos los toma por 7.",
    aboutFound:
      "Lo que descubrí: preparar el dibujo importa más que la red. El mismo número chico en una " +
      "esquina se lee bien el 99% de las veces, o el 7% si no se lo recorta y se lo centra.",
    aboutCode: "El código y las mediciones",
    apiLink: "Su API",
    code: "El código en GitHub",
    otherProjects: "Mis otros proyectos",
    // Etapa 5
    tabsAria: "Partes de la app",
    tabDraw: "Dibujar",
    tabExam: "Examen",
    tabReport: "Tu letra",
    confirmAsk: "¿Acertó?",
    confirmYes: (d) => `Sí, es un ${d}`,
    confirmNo: "No, era el",
    confirmKeys: "Con el teclado: Enter si acertó, o la tecla del número que era.",
    saved: (d, n) =>
      `Guardado como ${d}. ` + (n === 1 ? "Es el primer dibujo guardado." : `Van ${count(n)} dibujos guardados.`),
    saveFailed: "No pude guardar el dibujo. Fijate que serve.py siga corriendo y probá de nuevo.",
    examAsk: "Dibujá un",
    examCount: (i, n) => `Dibujo ${i} de ${n}`,
    examNext: "Listo, el siguiente",
    examFinish: "Listo, terminar",
    examNote:
      "No ves qué dice la red hasta el final (tampoco pases a Dibujar en el medio): así el " +
      "examen mide tu letra, y no cuánto la ayudás.",
    examTurnAnnounce: (d, i, n) => `Dibujá un ${d}. Dibujo ${i} de ${n}.`,
    examIntroTitle: "El examen de tu letra",
    examIntro: (n, per) =>
      `La página te pide ${n} números, ${per} de cada uno, en desorden. Dibujás cada uno ` +
      `como te sale y pasás al siguiente: son unos ${Math.max(1, Math.round(n / 10))} minutos.`,
    examWhy:
      "Mientras dura, no ves qué dice la red. Si la vieras fallar con tus 7, empezarías a " +
      "dibujarlos distinto, y el examen mediría eso en vez de tu letra. La corrección " +
      "aparece al final.",
    examStart: "Empezar el examen",
    examScore: (c, n) => `Leyó bien ${c} de tus ${n} números.`,
    examCorrectionNote:
      "Cada casillero es un turno, en el orden en que dibujaste. En azul, los que leyó bien; " +
      "en naranja y con un círculo, los que leyó mal, con lo que leyó arriba.",
    examSeeReport: "Ver tu letra",
    examAgain: "Hacer otro examen",
    examConflict:
      "Ese turno ya estaba guardado (¿el examen está abierto en otra pestaña?). Seguís " +
      "desde el que toca.",
    examEmpty: "El lienzo está vacío: dibujá el número antes de pasar al siguiente.",
    examOffline: "No pude guardar el dibujo. Fijate que serve.py siga corriendo y probá de nuevo.",
    turnOk: (a) => `Pediste un ${a} y lo leyó bien`,
    turnMiss: (a, s) => `Pediste un ${a} y leyó un ${s}`,
    correctionAria: "La corrección del examen, turno por turno",
    reportTitle: "Tu letra contra MNIST",
    reportEmpty: (n) =>
      `Todavía no terminaste un examen con esta red. El boletín sale del examen: ${n} ` +
      `números, unos ${Math.max(1, Math.round(n / 10))} minutos.`,
    reportGoExam: "Hacer el examen",
    reportLead: (c, n, mine, mnist) =>
      `La red leyó bien ${c} de tus ${n} números del examen: el ${mine}.` +
      (mnist ? ` Con los 10.000 de MNIST que nunca vio, acierta el ${mnist}.` : ""),
    reportSmall: (per, points) =>
      `Con ${per} ${per === 1 ? "dibujo" : "dibujos"} por número, el acierto de cada uno es ` +
      `aproximado: un error de más o de menos lo mueve ${points} puntos.`,
    reportOffline:
      "No pude traer el boletín. Fijate que serve.py siga corriendo y volvé a abrir esta pestaña.",
    sqlSummary: "La consulta SQL",
    byDigitTitle: "Número por número",
    legendMine: "tu letra",
    legendMnist: "MNIST",
    digitValue: (c, n) => `${c} de ${n}`,
    digitNone: "sin dibujos",
    digitTip: (d, c, n, mnist) =>
      (n ? `El ${d}: leyó bien ${c} de ${n}.` : `El ${d}: todavía sin dibujos.`) +
      (mnist ? ` En MNIST acierta el ${mnist}.` : ""),
    confusionsTitle: "Lo que más confunde",
    confusion: (truth, said, times) =>
      `Tus ${truth}, leídos como ${said}: ${times} ${times === 1 ? "vez" : "veces"}`,
    noConfusions: "Nada: leyó bien todos tus números del examen.",
    mistakesTitle: "Los que leyó mal",
    mistake: (truth, said, p) => `era ${truth}, leyó ${said} (${p})`,
    mistakeAria: (truth, said) => `Un ${truth} que la red leyó como ${said}`,
    noMistakes: "Ninguno.",
    examsTitle: "Tus exámenes",
    examsHeadExam: "Examen",
    examsHeadStarted: "Empezó",
    examsHeadDrawn: "Dibujos",
    examsHeadRead: "Leyó bien",
    examDrawn: (n, planned) => (n < planned ? `${n} de ${planned}` : `${n}`),
    freeTitle: "Y el modo libre",
    freeLine: (c, n, p) =>
      `En el modo libre guardaste ${n} ${n === 1 ? "dibujo" : "dibujos"} y leyó bien ${c} ` +
      `(${p}). No cuentan para tu letra: con las barras a la vista, uno retoca el trazo ` +
      `hasta que acierta.`,
    freeNone:
      "Todavía no guardaste dibujos en el modo libre. Cuando la red adivina, en la pestaña " +
      "Dibujar, contestás si acertó y el dibujo queda guardado.",
    setupLine: (version, center, pen) =>
      `Solo cuentan los dibujos corregidos por esta red (versión ${version}), con el ` +
      `preparado del dibujo ${center ? "prendido" : "apagado"} y el trazo en ${pen}.`,
  },
  en: {
    langGroup: "Language",
    title: "Draw a digit",
    lead: "A small neural network reads it while you draw.",
    leadMore: "See the image it gets, how sure it is and what lights up inside.",
    sampleCaption: "An example",
    drawCaption: "Your drawing",
    padAria: "Canvas to draw a digit",
    padHint: "Draw a digit from 0 to 9 here",
    undo: "Undo",
    clear: "Clear",
    seenCaption: "What the network sees",
    seenAria: "The 28 by 28 square image the network receives",
    seenNote:
      "28 × 28 squares, with your digit always cropped and centered. Try a tiny one in a corner: " +
      "it reads that too.",
    rawNote:
      "Drawing preparation is off (center_drawing=no): the network sees the whole canvas, " +
      "shrunk as it is.",
    answerCaption: "Its answer",
    barsAria: "Confidence for each digit",
    barsNote: "Each square of a bar is 10%.",
    waiting: "Start drawing and its answer shows up here.",
    sure: (d, p) => `It's a ${d}, ${p} sure.`,
    unsure: (d, p, d2, p2) => `It thinks it's a ${d} (${p}), but the ${d2} is close (${p2}).`,
    torn: (d, p, d2, p2) => `It can't decide: a ${d} (${p}) or a ${d2} (${p2}).`,
    offline: "Can't reach the app. Check that serve.py is still running, then draw again.",
    // Stage 6, the online demo
    waking: "Waking up the server: it takes about a minute. You can start drawing.",
    wakeNote: "The free server sleeps after 15 minutes without visitors.",
    offlineDemo: "Can't reach the server. Try reloading the page in a while.",
    demoNote:
      "This online version doesn't save drawings. The 100-digit blind test and the report " +
      "on your handwriting, built with SQL, run on your computer:",
    demoLink: "the code on GitHub",
    tooBig: "The drawing has too many points. Undo a stroke or clear it.",
    rejected: "The app couldn't read this drawing. Clear it and try again.",
    insideTitle: "What lights up inside",
    insideLead:
      "Between the grid and the answer, the network passes your digit through two layers " +
      "of lenses. Each lens looks for one feature and lights up (more ink) where it finds it.",
    layer1Title: (n) => `First layer: ${n} lenses of 3 × 3`,
    layer1Note: "Beside each map, what its lens looks for: blue wants ink, orange wants background.",
    layer1Aria: (n) => `Maps of the ${n} lenses of the first layer`,
    layer2Title: (n) => `Second layer: ${n} lenses`,
    layer2Note:
      "They look at the first layer's maps, shrunk to half the size, and combine features: a " +
      "curve on top, a stroke on the side.",
    layer2Aria: (n) => `Maps of the ${n} lenses of the second layer`,
    insideEnd: "The last layer gathers all these maps and splits its confidence across the 10 digits.",
    about: (params, acc, tests) =>
      `It's a convolutional network with ${params} adjustable numbers, trained in PyTorch on ` +
      `MNIST's handwritten digits.` +
      (acc ? ` On a test of ${tests} digits it never saw, it gets ${acc} right.` : ""),
    aboutTitle: "How well it reads",
    aboutMine:
      "Out of 100 digits in my own handwriting, in a blind test, it read 88. Its weak spot is my " +
      "1s: I write them with a long flag on top, and it takes some of them for 7s.",
    aboutFound:
      "What I found: preparing the drawing matters more than the network. The same small digit in " +
      "a corner is read right 99% of the time, or 7% if it isn't cropped and centered.",
    aboutCode: "The code and the measurements",
    apiLink: "Its API",
    code: "Code on GitHub",
    otherProjects: "My other projects",
    // Stage 5
    tabsAria: "Parts of the app",
    tabDraw: "Draw",
    tabExam: "Test",
    tabReport: "Your handwriting",
    confirmAsk: "Did it get it right?",
    confirmYes: (d) => `Yes, it's a ${d}`,
    confirmNo: "No, it was a",
    confirmKeys: "With the keyboard: Enter if it got it right, or the key of the digit it was.",
    saved: (d, n) =>
      `Saved as ${d}. ` + (n === 1 ? "It's the first drawing saved." : `${count(n)} drawings saved so far.`),
    saveFailed: "Couldn't save the drawing. Check that serve.py is still running and try again.",
    examAsk: "Draw a",
    examCount: (i, n) => `Drawing ${i} of ${n}`,
    examNext: "Done, next one",
    examFinish: "Done, finish",
    examNote:
      "You won't see what the network says until the end (don't switch to Draw halfway " +
      "either): that way the test measures your handwriting, not how much you help it.",
    examTurnAnnounce: (d, i, n) => `Draw a ${d}. Drawing ${i} of ${n}.`,
    examIntroTitle: "The handwriting test",
    examIntro: (n, per) =>
      `The page asks you for ${n} digits, ${per} of each, shuffled. Draw each one as it ` +
      `comes and move on: about ${Math.max(1, Math.round(n / 10))} minutes.`,
    examWhy:
      "While it lasts, you don't see what the network says. If you saw it miss your 7s, " +
      "you'd start drawing them differently, and the test would measure that instead of " +
      "your handwriting. The grading shows up at the end.",
    examStart: "Start the test",
    examScore: (c, n) => `It read ${c} of your ${n} digits right.`,
    examCorrectionNote:
      "Each box is a turn, in the order you drew. In blue, the ones it read right; in orange " +
      "and circled, the ones it misread, with what it read on top.",
    examSeeReport: "See your handwriting",
    examAgain: "Take another test",
    examConflict:
      "That turn was already saved (is the test open in another tab?). You go on from the " +
      "right one.",
    examEmpty: "The canvas is empty: draw the digit before moving on.",
    examOffline: "Couldn't save the drawing. Check that serve.py is still running and try again.",
    turnOk: (a) => `You were asked for a ${a} and it read it right`,
    turnMiss: (a, s) => `You were asked for a ${a} and it read a ${s}`,
    correctionAria: "The test's grading, turn by turn",
    reportTitle: "Your handwriting vs. MNIST",
    reportEmpty: (n) =>
      `No finished test with this network yet. The report comes from the test: ${n} ` +
      `digits, about ${Math.max(1, Math.round(n / 10))} minutes.`,
    reportGoExam: "Take the test",
    reportLead: (c, n, mine, mnist) =>
      `The network read ${c} of your ${n} test digits right: ${mine}.` +
      (mnist ? ` On the 10,000 MNIST digits it never saw, it gets ${mnist}.` : ""),
    reportSmall: (per, points) =>
      `With ${per} ${per === 1 ? "drawing" : "drawings"} per digit, each digit's score is ` +
      `rough: one mistake more or less moves it ${points} points.`,
    reportOffline: "Couldn't load the report. Check that serve.py is still running and reopen this tab.",
    sqlSummary: "The SQL query",
    byDigitTitle: "Digit by digit",
    legendMine: "your handwriting",
    legendMnist: "MNIST",
    digitValue: (c, n) => `${c} of ${n}`,
    digitNone: "no drawings",
    digitTip: (d, c, n, mnist) =>
      (n ? `The ${d}: read ${c} of ${n} right.` : `The ${d}: no drawings yet.`) +
      (mnist ? ` On MNIST it gets ${mnist}.` : ""),
    confusionsTitle: "What it mixes up most",
    confusion: (truth, said, times) =>
      `Your ${truth}s, read as ${said}: ${times} ${times === 1 ? "time" : "times"}`,
    noConfusions: "Nothing: it read all your test digits right.",
    mistakesTitle: "The ones it misread",
    mistake: (truth, said, p) => `was ${truth}, read ${said} (${p})`,
    mistakeAria: (truth, said) => `A ${truth} the network read as ${said}`,
    noMistakes: "None.",
    examsTitle: "Your tests",
    examsHeadExam: "Test",
    examsHeadStarted: "Started",
    examsHeadDrawn: "Drawings",
    examsHeadRead: "Read right",
    examDrawn: (n, planned) => (n < planned ? `${n} of ${planned}` : `${n}`),
    freeTitle: "And free drawing",
    freeLine: (c, n, p) =>
      `In free drawing you saved ${n} ${n === 1 ? "drawing" : "drawings"} and it read ${c} ` +
      `right (${p}). They don't count for your handwriting: with the bars in sight, you touch ` +
      `up the stroke until it gets it.`,
    freeNone:
      "No free drawings saved yet. When the network guesses, in the Draw tab, you answer " +
      "whether it got it right and the drawing is saved.",
    setupLine: (version, center, pen) =>
      `Only drawings graded by this network (version ${version}) count, with drawing ` +
      `preparation ${center ? "on" : "off"} and the stroke at ${pen}.`,
  },
};

// --- Dónde está la API (etapa 6) ----------------------------------------------------------
// Con serve.py, la página y la API viven juntas: la dirección queda vacía y los pedidos van al
// mismo lugar que la página. En la demo online, la página vive en GitHub Pages y la API en
// Render: build_page.py escribe la dirección de la API en esta etiqueta.
const API = (document.querySelector('meta[name="digit-lens-api"]')?.content || "").replace(
  /\/+$/,
  "",
);
const REMOTE = API !== "";
const REPO_URL = "https://github.com/Lucas-Arce6/digit-lens";
const PORTFOLIO = { en: "https://lucas-arce6.github.io/", es: "https://lucas-arce6.github.io/es/" };
// El plan gratis de Render se duerme y tarda cerca de un minuto en despertar. Si la ficha de la
// red no llega en 2,5 s, se avisa; si falla, se reintenta cada 5 s, hasta 3 minutos. Cada
// intento espera como mucho 20 s: una conexión colgada no frena la cuenta de los 3 minutos.
const WAKE_NOTICE_MS = 2500;
const WAKE_RETRY_MS = 5000;
const WAKE_ATTEMPT_MS = 20000;
const WAKE_GIVE_UP_MS = 180000;
// Errores de la puerta de Render (502, 503, 504): el servidor de atrás todavía no está listo.
const GATEWAY_ERRORS = [502, 503, 504];

// --- Estado y piezas de la página ----------------------------------------------------------
const state = {
  lang: "es",
  view: "draw", // "draw", "exam" o "report": la pestaña elegida
  strokes: [], // cada trazo: puntos [x, y] como fracción del lienzo (de 0 a 1)
  current: null, // el trazo que se está dibujando
  sample: false, // lo que está en el lienzo es el ejemplo del principio, no un dibujo de la persona
  pointerId: null, // el dedo (o mouse) que dibuja: uno por vez
  model: null, // la ficha de /api/model
  loadingModel: false,
  result: null, // la última respuesta de /api/predict, ya decodificada
  problem: null, // null, "offline", "waking", "tooBig" o "rejected"
  waking: false, // la demo online se quedó sin servidor a mitad de la visita y lo espera
  generation: 0, // sube con Borrar y Deshacer: las respuestas de dibujos viejos se descartan
  inFlight: false,
  dirty: false, // el dibujo cambió desde el último pedido
  timer: null,
  lastSent: -Infinity,
  finalPending: false, // el próximo resultado es el de un trazo terminado: se anuncia
  saving: false, // un "¿acertó?" viajando
  exam: null, // el examen en curso (o el último terminado), como lo devuelve la API
  examBusy: false,
  examProblem: null,
  report: null,
  reportProblem: false,
};

const $ = (id) => document.getElementById(id);
const el = {
  tabs: $("tabs"),
  bench: $("bench"),
  pad: $("pad"),
  padBox: $("pad-box"),
  hint: $("pad-hint"),
  drawCaption: $("draw-caption"),
  lens: $("lens"),
  lensBeam: $("lens-beam"),
  lensEdges: $("lens-edges"),
  lensCrop: $("lens-crop"),
  lensFit: $("lens-fit"),
  undo: $("undo"),
  clear: $("clear"),
  seenPanel: $("seen-panel"),
  seen: $("seen"),
  answerPanel: $("answer-panel"),
  bars: $("bars"),
  digit: $("verdict-digit"),
  verdict: $("verdict-text"),
  rawNote: $("raw-note"),
  seenNote: $("seen-note"),
  confirm: $("confirm"),
  confirmYes: $("confirm-yes"),
  digitKeys: $("digit-keys"),
  saveStatus: $("save-status"),
  examPanel: $("exam-panel"),
  examDigit: $("exam-digit"),
  examCount: $("exam-count"),
  examProgress: $("exam-progress"),
  examNext: $("exam-next"),
  examProblem: $("exam-problem"),
  examSheet: $("exam-sheet"),
  examIntro: $("exam-intro"),
  examIntroText: $("exam-intro-text"),
  examIntroProblem: $("exam-intro-problem"),
  examStart: $("exam-start"),
  examDone: $("exam-done"),
  examScore: $("exam-score"),
  correction: $("correction"),
  examAgain: $("exam-again"),
  report: $("report"),
  reportProblem: $("report-problem"),
  reportEmpty: $("report-empty"),
  reportEmptyText: $("report-empty-text"),
  reportBody: $("report-body"),
  reportLead: $("report-lead"),
  reportSmall: $("report-small"),
  digitRows: $("digit-rows"),
  tip: $("tip"),
  confusions: $("confusions"),
  mistakes: $("mistakes"),
  examsRows: $("exams-rows"),
  freeLine: $("free-line"),
  reportSetup: $("report-setup"),
  inside: $("inside"),
  layers: [$("layer-1"), $("layer-2")],
  layerTitles: [$("layer-1-title"), $("layer-2-title")],
  about: $("about"),
  demoNote: $("demo-note"),
  wakeNote: $("wake-note"),
  waiting: $("waiting"),
  apiLink: $("api-link"),
  more: $("more"),
  announce: $("announce"),
};

const style = getComputedStyle(document.documentElement);
const cssColor = (name) => style.getPropertyValue(name).trim();
const COLOR = {
  accent: cssColor("--accent"),
  negative: cssColor("--negative"),
  grid: cssColor("--grid"),
};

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

function decimal(value) {
  return new Intl.NumberFormat(state.lang === "es" ? "es-AR" : "en-US").format(value);
}

function say(text) {
  el.announce.textContent = text;
}

function pickLanguage() {
  const asked = new URLSearchParams(location.search).get("lang"); // los links del portfolio lo piden
  if (asked === "es" || asked === "en") return asked;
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
  el.more.href = PORTFOLIO[lang];
  renderDrawCaption();
  renderModel();
  renderVerdict();
  renderConfirm();
  renderExam();
  renderReport();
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
  // Mientras viaja el dibujo anterior (examen o "¿Acertó?"), el lienzo espera: si no, la
  // respuesta llegaría y borraría el trazo nuevo, o se mezclaría con el que se está guardando.
  if (state.examBusy || state.saving) return;
  if (event.pointerType === "mouse" && event.button !== 0) return;
  event.preventDefault();
  try {
    el.pad.setPointerCapture(event.pointerId); // seguir el trazo aunque salga del lienzo
  } catch {
    // sin captura, el trazo termina si sale del lienzo: se puede dibujar igual
  }
  if (state.sample) clearDrawing(); // el primer trazo de la persona borra el ejemplo
  state.pointerId = event.pointerId;
  state.current = [padPoint(event)];
  state.strokes.push(state.current);
  el.saveStatus.hidden = true; // un dibujo nuevo: el "guardado" anterior ya no es noticia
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
  drawLens();
  schedulePrediction();
}

function onPointerUp(event) {
  if (event.pointerId !== state.pointerId) return;
  state.pointerId = null;
  state.current = null;
  state.finalPending = true;
  schedulePrediction();
  renderConfirm();
  renderExamButton();
}

function drawingChanged() {
  const empty = state.strokes.length === 0;
  el.hint.hidden = !empty;
  el.undo.disabled = empty;
  el.clear.disabled = empty;
  renderDrawCaption();
  drawLens();
  if (empty) {
    state.result = null;
    if (state.problem !== "waking") state.problem = null; // el cartel sigue hasta que despierte
    renderResult();
  } else {
    schedulePrediction();
  }
  renderConfirm();
  renderExamButton();
}

function undoStroke() {
  if (state.pointerId !== null || state.strokes.length === 0) return;
  if (state.sample) return clearDrawing(); // el ejemplo se va entero: no es un dibujo a corregir
  state.strokes.pop();
  state.generation++;
  state.finalPending = true;
  redrawPad();
  drawingChanged();
}

function clearDrawing() {
  if (state.pointerId !== null) return;
  cancelAnimationFrame(sampleFrame);
  state.sample = false;
  state.strokes = [];
  state.generation++;
  state.dirty = false; // no queda nada por pedir ni por anunciar
  state.finalPending = false;
  redrawPad();
  drawingChanged();
}

/** El dibujo como lo recibe la API: el tamaño del lienzo y los trazos en píxeles. */
function drawingBody() {
  const { width, height } = padSize();
  const round = (value) => Math.round(value * 10) / 10;
  return {
    width: Math.max(1, Math.round(width)),
    height: Math.max(1, Math.round(height)),
    strokes: state.strokes.map((stroke) => stroke.map(([x, y]) => [round(x * width), round(y * height)])),
  };
}

async function postJson(url, body) {
  return fetch(API + url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  });
}

// --- 3. Los pedidos a la API ---------------------------------------------------------------
/** Pide una predicción: enseguida si pasaron 150 ms desde la última, si no, al cumplirse. */
function schedulePrediction() {
  // En el examen no se le pregunta nada a la red mientras dibujás: ni siquiera de reojo.
  if (state.strokes.length === 0 || state.view !== "draw") return;
  state.dirty = true;
  if (state.inFlight || state.timer !== null) return; // al volver la que viaja, sale otra
  const wait = Math.max(0, state.lastSent + PREDICT_EVERY_MS - performance.now());
  state.timer = setTimeout(sendPrediction, wait);
}

/** Manda el dibujo. Render puede retener el pedido mientras despierta, en vez de rechazarlo: si
 * tarda, se avisa igual que al abrir. */
async function askPrediction() {
  if (!REMOTE) return postJson("/api/predict", drawingBody());
  const notice = setTimeout(() => {
    state.waking = true;
    showWaking();
  }, WAKE_NOTICE_MS);
  try {
    return await postJson("/api/predict", drawingBody());
  } finally {
    clearTimeout(notice);
    state.waking = false;
    if (state.problem === "waking") state.problem = null;
  }
}

async function sendPrediction() {
  state.timer = null;
  if (!state.dirty || state.strokes.length === 0 || state.view !== "draw") return;
  if (!state.model) loadModel(); // si la ficha no llegó al abrir la página, otra oportunidad
  // En la demo online, mientras el servidor despierta no se manda nada: el dibujo queda
  // pendiente (dirty) y sale apenas conteste.
  if (REMOTE && (!state.model || state.waking)) return;
  state.dirty = false;
  state.inFlight = true;
  state.lastSent = performance.now();
  const generation = state.generation;
  const announceThis = state.finalPending && state.pointerId === null;
  renderConfirm();
  try {
    const response = await askPrediction();
    if (generation !== state.generation) return; // es de un dibujo que ya no está
    if (response.status === 422) {
      const tooBig = await isTooBig(response);
      if (generation !== state.generation) return;
      state.problem = tooBig ? "tooBig" : "rejected";
    } else if (REMOTE && GATEWAY_ERRORS.includes(response.status)) {
      wakeAgain();
      return;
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
      say(el.verdict.textContent); // ya con la respuesta nueva
    }
  } catch {
    if (REMOTE) {
      wakeAgain(); // la red no contestó: en la demo, lo más probable es que se haya dormido
    } else if (generation === state.generation) {
      state.problem = "offline";
      renderVerdict();
    }
  } finally {
    state.inFlight = false;
    if (state.dirty) schedulePrediction();
    renderVerdict(); // si la respuesta era de un dibujo que ya no está, igual se saca el aviso
    renderConfirm();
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
  renderConfirm();
}

/** La demo publicada, mientras el servidor despierta: la grabación del portfolio (frame.js) va en
 * el lugar de la respuesta. El lienzo queda libre: lo que se dibuje, sale apenas conteste. */
let waiting = null;
let waitingFor = null; // el state.problem que ya se mostró
function renderWaiting() {
  if (state.problem === waitingFor) return;
  waitingFor = state.problem;
  if (waitingFor === "offline") {
    waiting?.fail(); // no despertó: lo dice, y la grabación queda
    return;
  }
  waiting?.done();
  waiting = null;
  if (waitingFor === "waking") waiting = window.demoFrame?.wait(el.waiting, "server") ?? null;
  el.bench.classList.toggle("asleep", waiting !== null);
}

function renderVerdict() {
  renderWaiting();
  drawLens(); // con un problema no hay rayas: la grilla que se ve es la de un dibujo anterior
  const result = state.result;
  el.wakeNote.hidden = state.problem !== "waking";
  if (state.problem) {
    el.digit.textContent = "";
    el.verdict.textContent = t(state.problem === "offline" && REMOTE ? "offlineDemo" : state.problem);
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

function span(className, text = "") {
  const node = document.createElement("span");
  node.className = className;
  node.textContent = text;
  return node;
}

function buildBars() {
  for (let digit = 0; digit < 10; digit++) {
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

/** Pinta una grilla de 28×28 (bytes de 0 a 255) en un lienzo: cada cuadradito con su tinta. */
function paintGrid(ctx, image, width) {
  const cell = width / 28;
  const [r, g, b] = rgb(COLOR.accent);
  for (let i = 0; i < image.length; i++) {
    if (image[i] === 0) continue;
    const row = Math.floor(i / 28);
    const col = i % 28;
    ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${image[i] / 255})`;
    const x = Math.round(col * cell);
    const y = Math.round(row * cell);
    ctx.fillRect(x, y, Math.round((col + 1) * cell) - x, Math.round((row + 1) * cell) - y);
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
    seenCtx.strokeStyle = k % 2 === 0 ? COLOR.grid : "rgba(211, 226, 239, 0.6)";
    seenCtx.lineWidth = 1;
    seenCtx.beginPath();
    seenCtx.moveTo(at, 0);
    seenCtx.lineTo(at, width);
    seenCtx.moveTo(0, at);
    seenCtx.lineTo(width, at);
    seenCtx.stroke();
  }
  if (state.result) paintGrid(seenCtx, state.result.image, width);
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
        // El cuadradito de lo que busca va antes que su mapa, a su izquierda.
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
  renderDemoNote(info);
  // Sin el preparado, la nota de "recortado y centrado" sería mentira: se cambia por el aviso.
  el.rawNote.hidden = info.center_drawing;
  el.seenNote.hidden = !info.center_drawing;
}

/** Sin base (la demo online): avisa que no guarda y dónde está el resto. */
function renderDemoNote(info) {
  el.demoNote.hidden = info.saving;
  if (info.saving) return;
  const link = document.createElement("a");
  link.href = REPO_URL;
  link.textContent = t("demoLink");
  el.demoNote.replaceChildren(`${t("demoNote")} `, link, ".");
}

async function loadModel() {
  if (state.loadingModel) return;
  state.loadingModel = true;
  if (state.problem === "offline") state.problem = null; // se prueba de nuevo
  try {
    state.model = await fetchModel();
    const slept = state.problem === "waking";
    if (slept) state.problem = null;
    buildTiles();
    renderModel();
    el.tabs.hidden = !state.model.saving; // sin base no hay examen ni boletín
    showView(viewFromHash());
    renderResult();
    if (slept && state.sample) playSample(); // de nuevo, ahora con la red contestando
    // Lo que dibujaste mientras despertaba el servidor: ahora sí, que lo lea.
    if (state.strokes.length > 0 && !state.result) schedulePrediction();
  } catch {
    state.problem = "offline";
    renderVerdict();
  } finally {
    state.loadingModel = false;
  }
}

/** La ficha de la red. En la demo online, espera a que el servidor despierte (con aviso). */
async function fetchModel() {
  if (!REMOTE) {
    const response = await fetch("/api/model");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    return response.json();
  }
  const notice = setTimeout(showWaking, WAKE_NOTICE_MS);
  try {
    return await waitForServer();
  } finally {
    clearTimeout(notice);
  }
}

/** Pide la ficha hasta que conteste: cada 5 s, cada intento con su tope, hasta 3 minutos. */
async function waitForServer() {
  const started = performance.now();
  for (;;) {
    try {
      const response = await fetch(`${API}/api/model`, {
        signal: AbortSignal.timeout(WAKE_ATTEMPT_MS),
      });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return await response.json();
    } catch (error) {
      if (performance.now() - started > WAKE_GIVE_UP_MS) throw error;
      showWaking();
      await new Promise((resolve) => setTimeout(resolve, WAKE_RETRY_MS));
    }
  }
}

function showWaking() {
  if (state.problem && state.problem !== "waking") return; // otro problema, más importante
  if (state.model && !state.waking) return;
  state.problem = "waking";
  renderVerdict();
}

/** La demo online se quedó sin servidor con la página ya abierta (el visitante volvió después
 * de 15 minutos y Render se durmió): mismo cartel y misma espera que al abrir. */
async function wakeAgain() {
  if (state.waking) return;
  state.waking = true;
  showWaking();
  try {
    await waitForServer();
    state.problem = null;
    renderResult(); // todo, no solo el texto: la grilla pudo estar tapada por la grabación
    if (state.strokes.length > 0) {
      state.dirty = true; // el dibujo que no llegó: ahora sí
      schedulePrediction();
    }
  } catch {
    state.problem = "offline";
    renderVerdict();
  } finally {
    state.waking = false;
  }
}

// --- 5. Las pestañas y "¿acertó?" -----------------------------------------------------------
function viewFromHash() {
  return VIEWS[location.hash] || "draw";
}

/** Muestra una pestaña. Cambiar de pestaña borra el dibujo: uno del modo libre nunca termina
 * mandado como respuesta del examen, ni al revés. */
function showView(view) {
  if (!state.model || !state.model.saving) view = "draw";
  const changed = view !== state.view;
  state.view = view;
  for (const link of el.tabs.querySelectorAll("a")) {
    if (link.dataset.view === view) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  if (changed) {
    clearDrawing();
    state.result = null;
    state.problem = null;
    el.saveStatus.hidden = true;
    renderResult();
  }
  el.seenPanel.hidden = view !== "draw";
  el.answerPanel.hidden = view !== "draw";
  el.inside.hidden = view !== "draw";
  el.report.hidden = view !== "report";
  if (view === "exam") enterExam();
  else {
    el.examPanel.hidden = true;
    el.examSheet.hidden = true;
    el.bench.hidden = view !== "draw";
  }
  if (view === "report") loadReport();
  requestAnimationFrame(() => {
    redrawPad();
    if (view === "draw") drawSeen();
    drawLens();
  });
}

/** La fila "¿Acertó?": solo con una respuesta al día y sin nada viajando. */
function renderConfirm() {
  const ready =
    state.view === "draw" &&
    Boolean(state.model && state.model.saving) &&
    Boolean(state.result) &&
    !state.sample && // el ejemplo no se guarda: no lo dibujó nadie
    !state.problem;
  el.confirm.hidden = !ready;
  if (!ready) return;
  const busy = state.saving || state.inFlight || state.dirty || state.pointerId !== null;
  el.confirmYes.textContent = t("confirmYes", state.result.digit);
  el.confirmYes.disabled = busy;
  for (const key of el.digitKeys.children) {
    // "No, era el 7" no tiene sentido si dijo 7: esa tecla queda, pero apagada (no corre las otras).
    key.disabled = busy || Number(key.dataset.digit) === state.result.digit;
  }
}

function buildDigitKeys() {
  for (let digit = 0; digit < 10; digit++) {
    const key = document.createElement("button");
    key.type = "button";
    key.textContent = String(digit);
    key.dataset.digit = String(digit);
    key.addEventListener("click", () => saveDrawing(digit));
    el.digitKeys.append(key);
  }
}

/** Guarda el dibujo con la respuesta correcta y deja el lienzo listo para el siguiente. */
async function saveDrawing(truth) {
  if (state.saving || state.sample || !state.result || state.strokes.length === 0) return;
  state.saving = true;
  renderConfirm();
  try {
    const response = await postJson("/api/drawings", { truth, drawing: drawingBody() });
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    const saved = await response.json();
    el.saveStatus.textContent = t("saved", truth, saved.count);
    clearDrawing();
  } catch {
    el.saveStatus.textContent = t("saveFailed");
  } finally {
    state.saving = false;
    el.saveStatus.hidden = false;
    say(el.saveStatus.textContent);
    renderConfirm();
  }
}

// --- 6. El examen ---------------------------------------------------------------------------
function rememberExam(id) {
  try {
    if (id === null) localStorage.removeItem(EXAM_KEY);
    else localStorage.setItem(EXAM_KEY, String(id));
  } catch {
    // sin localStorage: si recargás la página, el examen empieza de nuevo
  }
}

function rememberedExam() {
  try {
    return localStorage.getItem(EXAM_KEY);
  } catch {
    return null;
  }
}

/** Al abrir la pestaña: si había un examen (a medias o terminado), se lo trae de la API. */
async function enterExam() {
  const id = rememberedExam();
  if (id && (!state.exam || String(state.exam.id) !== id)) {
    try {
      const response = await fetch(`${API}/api/exams/${encodeURIComponent(id)}`);
      // Si mientras tanto empezó otro examen ("Empezar"), esta respuesta es vieja: se tira.
      if (rememberedExam() !== id) return;
      if (response.ok) state.exam = await response.json();
      else if (response.status === 404) rememberExam(null); // la base se borró o es otra
    } catch {
      state.examProblem = "examOffline";
    }
  }
  if (state.view === "exam") renderExam();
}

async function startExam() {
  if (state.examBusy) return;
  state.examBusy = true;
  state.examProblem = null;
  renderExam();
  try {
    const response = await postJson("/api/exams");
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.exam = await response.json();
    rememberExam(state.exam.id);
    clearDrawing();
    announceTurn();
  } catch {
    state.examProblem = "examOffline";
  } finally {
    state.examBusy = false;
    renderExam();
    requestAnimationFrame(redrawPad);
  }
}

/** "Listo, el siguiente": guarda el dibujo de este turno y pasa al que sigue. */
async function submitTurn() {
  const exam = state.exam;
  if (state.examBusy || !exam || exam.done || state.pointerId !== null) return;
  if (state.strokes.length === 0) {
    state.examProblem = "examEmpty";
    renderExam();
    return;
  }
  state.examBusy = true;
  state.examProblem = null;
  renderExamButton();
  try {
    const response = await postJson(`/api/exams/${exam.id}/answers`, {
      position: exam.answered,
      drawing: drawingBody(),
    });
    if (response.ok) {
      state.exam = await response.json();
      clearDrawing();
      if (!state.exam.done) announceTurn();
    } else if (response.status === 409) {
      // Otra pestaña avanzó el examen: se sigue desde el turno que toca de verdad.
      const again = await fetch(`${API}/api/exams/${exam.id}`);
      if (again.ok) state.exam = await again.json();
      state.examProblem = "examConflict";
      clearDrawing();
    } else if (response.status === 422) {
      state.examProblem = "examEmpty";
    } else {
      state.examProblem = "examOffline";
    }
  } catch {
    state.examProblem = "examOffline";
  } finally {
    state.examBusy = false;
    renderExam();
  }
}

function announceTurn() {
  const exam = state.exam;
  say(t("examTurnAnnounce", exam.asked, exam.answered + 1, exam.size));
}

function renderExamButton() {
  const exam = state.exam;
  if (!exam || exam.done) return;
  el.examNext.textContent = t(exam.answered + 1 === exam.size ? "examFinish" : "examNext");
  el.examNext.disabled = state.examBusy || state.strokes.length === 0 || state.pointerId !== null;
}

function renderExam() {
  if (state.view !== "exam") return;
  const exam = state.exam;
  const running = Boolean(exam) && !exam.done;
  el.bench.hidden = !running;
  el.examPanel.hidden = !running;
  el.examSheet.hidden = running;
  el.examIntro.hidden = Boolean(exam) && exam.done ? true : running;
  el.examDone.hidden = !(exam && exam.done);
  el.examStart.disabled = state.examBusy;
  el.examAgain.disabled = state.examBusy;
  const per = state.model ? state.model.exam_per_digit : 10;
  el.examIntroText.textContent = t("examIntro", per * 10, per);
  const problem = state.examProblem ? t(state.examProblem) : "";
  el.examProblem.textContent = problem;
  el.examProblem.hidden = !problem || !running;
  el.examIntroProblem.textContent = problem;
  el.examIntroProblem.hidden = !problem || running;
  if (running) {
    el.examDigit.textContent = String(exam.asked);
    el.examCount.textContent = t("examCount", exam.answered + 1, exam.size);
    renderProgress(exam);
    renderExamButton();
  } else if (exam && exam.done) {
    renderCorrection(exam);
  }
}

/** La grilla del avance: rayado los dibujados, con birome el que toca. */
function renderProgress(exam) {
  if (el.examProgress.children.length !== exam.size) {
    el.examProgress.replaceChildren(
      ...Array.from({ length: exam.size }, () => document.createElement("li")),
    );
  }
  [...el.examProgress.children].forEach((cell, i) => {
    cell.className = i < exam.answered ? "drawn" : i === exam.answered ? "now" : "";
  });
}

/** La corrección: cada turno en su casillero, bien en azul, mal en naranja con lo que leyó. */
function renderCorrection(exam) {
  const results = exam.results || [];
  const right = results.filter((turn) => turn.asked === turn.said).length;
  el.examScore.textContent = t("examScore", right, results.length);
  el.correction.setAttribute("aria-label", t("correctionAria"));
  el.correction.replaceChildren(
    ...results.map((turn) => {
      const cell = document.createElement("li");
      const ok = turn.asked === turn.said;
      cell.className = ok ? "ok" : "miss";
      cell.append(span("asked", String(turn.asked)));
      if (!ok) cell.append(span("said", String(turn.said)));
      cell.title = ok ? t("turnOk", turn.asked) : t("turnMiss", turn.asked, turn.said);
      cell.setAttribute("aria-label", cell.title);
      return cell;
    }),
  );
}

// --- 7. Tu letra: el boletín ---------------------------------------------------------------
async function loadReport() {
  try {
    const response = await fetch(`${API}/api/report`);
    if (!response.ok) throw new Error(`HTTP ${response.status}`);
    state.report = await response.json();
    state.reportProblem = false;
  } catch {
    state.reportProblem = true;
  }
  renderReport();
}

function renderReport() {
  if (state.view !== "report") return;
  el.reportProblem.textContent = state.reportProblem ? t("reportOffline") : "";
  el.reportProblem.hidden = !state.reportProblem;
  const report = state.report;
  const empty = !report || report.total === 0;
  el.reportEmpty.hidden = !report || !empty;
  el.reportBody.hidden = empty;
  const per = state.model ? state.model.exam_per_digit : 10;
  el.reportEmptyText.textContent = t("reportEmpty", per * 10);
  if (empty) return;

  const mnist = report.mnist.acc === null ? null : percentFine(report.mnist.acc);
  el.reportLead.textContent = t(
    "reportLead",
    report.correct,
    report.total,
    percent(report.correct / report.total),
    mnist,
  );
  // Cuántos dibujos tiene un número, típicamente: con eso se dice cuán aproximado es cada uno.
  const typical = Math.max(1, Math.min(...report.by_digit.filter((d) => d.total).map((d) => d.total)));
  el.reportSmall.textContent = t("reportSmall", typical, Math.round(100 / typical));
  for (const code of el.reportBody.querySelectorAll("code[data-sql]")) {
    code.textContent = report.sql[code.dataset.sql];
  }
  renderDigitRows(report);
  renderConfusions(report);
  renderExamsTable(report);
  const free = report.free;
  el.freeLine.textContent = free.total
    ? t("freeLine", free.correct, free.total, percent(free.correct / free.total))
    : t("freeNone");
  el.reportSetup.textContent = t(
    "setupLine",
    report.setup.model,
    report.setup.center_drawing,
    decimal(report.setup.pen_ratio),
  );
}

/** Una fila por número: la barra es tu letra, la rayita es MNIST, y al final "9 de 10". */
function renderDigitRows(report) {
  const mnist = report.mnist.by_digit;
  el.digitRows.replaceChildren(
    ...report.by_digit.map((score) => {
      const row = document.createElement("li");
      const track = span("bar-track");
      const share = score.total ? score.correct / score.total : 0;
      const bar = span("bar");
      bar.style.width = `${share * 100}%`;
      if (score.total) track.append(bar);
      const mnistText = mnist ? percentFine(mnist[score.digit]) : null;
      if (mnist) {
        const tick = span("mnist");
        tick.style.left = `${mnist[score.digit] * 100}%`;
        track.append(tick);
      }
      row.className = score.total ? "" : "empty";
      row.append(
        span("bar-label", String(score.digit)),
        track,
        span("bar-value", score.total ? t("digitValue", score.correct, score.total) : t("digitNone")),
      );
      row.tabIndex = 0;
      row.dataset.tip = t("digitTip", score.digit, score.correct, score.total, mnistText);
      row.setAttribute("aria-label", row.dataset.tip);
      return row;
    }),
  );
}

/** El cartelito de una fila: aparece al pasar el mouse o al llegar con el teclado. */
function showTip(row) {
  if (!row || !row.dataset.tip) return hideTip();
  el.tip.textContent = row.dataset.tip;
  el.tip.hidden = false;
  const chart = el.digitRows.getBoundingClientRect();
  const box = row.getBoundingClientRect();
  el.tip.style.top = `${box.bottom - chart.top + 4}px`;
}

function hideTip() {
  el.tip.hidden = true;
}

function renderConfusions(report) {
  el.confusions.replaceChildren(
    ...(report.confusions.length
      ? report.confusions.map((c) => {
          const item = document.createElement("li");
          item.textContent = t("confusion", c.truth, c.predicted, c.times);
          return item;
        })
      : [Object.assign(document.createElement("p"), { textContent: t("noConfusions") })]),
  );
  el.mistakes.replaceChildren(
    ...(report.mistakes.length
      ? report.mistakes.map((m) => {
          const figure = document.createElement("figure");
          const canvas = document.createElement("canvas");
          canvas.width = canvas.height = 56;
          canvas.setAttribute("role", "img");
          canvas.setAttribute("aria-label", t("mistakeAria", m.truth, m.predicted));
          paintGrid(canvas.getContext("2d"), bytesFromBase64(m.image), 56);
          const caption = document.createElement("figcaption");
          caption.textContent = t("mistake", m.truth, m.predicted, percent(m.confidence));
          figure.append(canvas, caption);
          return figure;
        })
      : [Object.assign(document.createElement("p"), { textContent: t("noMistakes") })]),
  );
}

function renderExamsTable(report) {
  const when = new Intl.DateTimeFormat(state.lang === "es" ? "es-AR" : "en-US", {
    dateStyle: "short",
    timeStyle: "short",
  });
  el.examsRows.replaceChildren(
    ...report.exams.map((exam) => {
      const row = document.createElement("tr");
      const cells = [
        [String(exam.id), ""],
        [when.format(new Date(exam.started_at)), ""],
        [t("examDrawn", exam.total, exam.planned), "num"],
        [`${exam.correct} (${percent(exam.correct / exam.total)})`, "num"],
      ];
      for (const [text, className] of cells) {
        const cell = document.createElement("td");
        cell.textContent = text;
        cell.className = className;
        row.append(cell);
      }
      return row;
    }),
  );
}

// --- 8. El ejemplo y la lupa ----------------------------------------------------------------
/** Un 9 a mano alzada, chico y corrido: el círculo y, en otro trazo, el palo. Con el círculo solo,
 * la red dice 0. */
const SAMPLE = {
  strokes: [
    Array.from({ length: 40 }, (_, i) => {
      const turn = -0.12 * Math.PI - (i / 39) * 2.08 * Math.PI; // un poco más que una vuelta
      const wobble = 1 + 0.035 * Math.sin(i * 0.75);
      return [0.33 + 0.105 * wobble * Math.cos(turn), 0.5 + 0.095 * wobble * Math.sin(turn)];
    }),
    Array.from({ length: 22 }, (_, i) => [0.435 - 0.045 * (i / 21) ** 2, 0.47 + 0.33 * (i / 21)]),
  ],
  // Cuándo empieza y cuándo termina cada trazo, en milisegundos: en el medio se lee el 0.
  times: [[350, 1250], [2150, 2650]],
};
let sampleFrame = 0;

/** Al abrir, la página dibuja sola el ejemplo, como lo haría una persona. */
function playSample() {
  clearDrawing();
  state.sample = true;
  renderDrawCaption();
  const started = performance.now();
  const calm = matchMedia("(prefers-reduced-motion: reduce)").matches;
  const step = () => {
    const now = calm ? Infinity : performance.now() - started;
    let grew = false;
    SAMPLE.strokes.forEach((points, i) => {
      const [from, to] = SAMPLE.times[i];
      const share = Math.min(1, (now - from) / (to - from));
      if (!(share > 0)) return;
      const shown = points.slice(0, Math.max(1, Math.round(share * points.length)));
      if (shown.length === (state.strokes[i] ?? []).length) return;
      state.strokes[i] = shown;
      grew = true;
    });
    if (grew) {
      redrawPad();
      drawingChanged();
    }
    if (now < SAMPLE.times.at(-1)[1]) sampleFrame = requestAnimationFrame(step);
  };
  step();
}

function renderDrawCaption() {
  el.drawCaption.textContent = t(state.sample ? "sampleCaption" : "drawCaption");
}

/** El rectángulo que ocupa la tinta en la grilla de 28×28, en cuadraditos. */
function inkOnGrid(image) {
  let [left, top, right, bottom] = [28, 28, 0, 0];
  image.forEach((ink, i) => {
    if (ink === 0) return;
    const [col, row] = [i % 28, Math.floor(i / 28)];
    [left, top] = [Math.min(left, col), Math.min(top, row)];
    [right, bottom] = [Math.max(right, col + 1), Math.max(bottom, row + 1)];
  });
  return { left, top, right, bottom };
}

/** La lupa: un recuadro alrededor de lo que se recorta del dibujo y dos rayas hasta donde termina en
 * la grilla de la red. Sigue al trazo; las rayas aparecen con la respuesta. */
function drawLens() {
  const base = el.bench.getBoundingClientRect();
  const [pad, seen] = [el.pad, el.seen].map((one) => one.getBoundingClientRect());
  const drawn = state.view === "draw" && state.strokes.length > 0 && base.width > 0;
  el.lens.toggleAttribute("hidden", !drawn);
  if (!drawn) return;

  const whole = state.model && !state.model.center_drawing; // sin el preparado va el lienzo entero
  const points = whole ? [[0, 0], [1, 1]] : state.strokes.flat();
  const pen = whole ? 0 : PEN_ON_SCREEN / 2 + 0.012; // la tinta sobresale de la línea, y un poco de aire
  const inside = (value) => Math.min(1, Math.max(0, value));
  const [xs, ys] = [0, 1].map((axis) => points.map((point) => point[axis]));
  const from = {
    left: pad.left - base.left + inside(Math.min(...xs) - pen) * pad.width,
    right: pad.left - base.left + inside(Math.max(...xs) + pen) * pad.width,
    top: pad.top - base.top + inside(Math.min(...ys) - pen) * pad.height,
    bottom: pad.top - base.top + inside(Math.max(...ys) + pen) * pad.height,
  };
  place(el.lensCrop, from);

  const reads = Boolean(state.result) && !state.problem && seen.width > 0;
  for (const one of [el.lensBeam, el.lensEdges, el.lensFit]) one.toggleAttribute("hidden", !reads);
  if (!reads) return;
  const ink = whole ? { left: 0, top: 0, right: 28, bottom: 28 } : inkOnGrid(state.result.image);
  const cell = seen.width / 28;
  const to = {
    left: seen.left - base.left + ink.left * cell,
    right: seen.left - base.left + ink.right * cell,
    top: seen.top - base.top + ink.top * cell,
    bottom: seen.top - base.top + ink.bottom * cell,
  };
  place(el.lensFit, to);
  // De costado en la compu; en el celular, lo que ve la red está abajo.
  const beside = seen.left >= pad.right;
  const [a, b, c, d] = beside
    ? [[from.right, from.top], [to.left, to.top], [to.left, to.bottom], [from.right, from.bottom]]
    : [[from.left, from.bottom], [to.left, to.top], [to.right, to.top], [from.right, from.bottom]];
  el.lensBeam.setAttribute("points", [a, b, c, d].join(" "));
  el.lensEdges.setAttribute("d", `M${a}L${b}M${d}L${c}`);
}

function place(rect, { left, top, right, bottom }) {
  for (const [name, value] of Object.entries({ x: left, y: top, width: right - left, height: bottom - top })) {
    rect.setAttribute(name, value);
  }
}

/** Enter, Escape, Ctrl+Z y las teclas del 0 al 9, según la pestaña. */
function onKeyDown(event) {
  if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "z") {
    event.preventDefault();
    undoStroke();
    return;
  }
  if (event.key === "Escape") {
    clearDrawing();
    return;
  }
  // Sobre un botón o un link, Enter ya hace lo suyo: no se lo pisa (sería guardar dos veces).
  const onControl = event.target.closest("button, a, summary, input, textarea, select");
  if (event.ctrlKey || event.metaKey || event.altKey || onControl) return;
  if (state.view === "exam" && event.key === "Enter") {
    event.preventDefault();
    submitTurn();
  } else if (state.view === "draw" && !el.confirm.hidden && !el.confirmYes.disabled) {
    if (event.key === "Enter") {
      event.preventDefault();
      saveDrawing(state.result.digit);
    } else if (/^[0-9]$/.test(event.key) && Number(event.key) !== state.result.digit) {
      event.preventDefault();
      saveDrawing(Number(event.key));
    }
  }
}

function start() {
  el.apiLink.href = `${API}/docs`;
  buildBars();
  buildDigitKeys();
  applyLanguage(pickLanguage());
  redrawPad();
  renderResult();

  el.pad.addEventListener("pointerdown", onPointerDown);
  el.pad.addEventListener("pointermove", onPointerMove);
  el.pad.addEventListener("pointerup", onPointerUp);
  el.pad.addEventListener("pointercancel", onPointerUp);
  el.undo.addEventListener("click", undoStroke);
  el.clear.addEventListener("click", clearDrawing);
  el.confirmYes.addEventListener("click", () => state.result && saveDrawing(state.result.digit));
  el.examStart.addEventListener("click", startExam);
  el.examAgain.addEventListener("click", startExam);
  el.examNext.addEventListener("click", submitTurn);
  el.digitRows.addEventListener("pointerover", (event) => showTip(event.target.closest("li")));
  el.digitRows.addEventListener("pointerleave", hideTip);
  el.digitRows.addEventListener("focusin", (event) => showTip(event.target.closest("li")));
  el.digitRows.addEventListener("focusout", hideTip);
  for (const button of document.querySelectorAll("[data-lang]")) {
    button.addEventListener("click", () => applyLanguage(button.dataset.lang));
  }
  addEventListener("demo:lang", (event) => applyLanguage(event.detail)); // la barra del portfolio
  document.addEventListener("keydown", onKeyDown);
  window.addEventListener("hashchange", () => showView(viewFromHash()));
  // Si cambia el tamaño (girar el celular, achicar la ventana), se redibuja todo a la medida.
  new ResizeObserver(() => {
    redrawPad();
    drawSeen();
    drawLens();
  }).observe(el.bench);

  if (viewFromHash() === "draw") playSample();
  loadModel();
}

start();
