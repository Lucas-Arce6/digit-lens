-- La base de digit-lens (etapa 5): tus dibujos, cada uno con la respuesta correcta.
--
-- Dos tablas, como dos planillas: una fila por examen y una fila por dibujo. SQLite tiene pocos
-- tipos: INTEGER (entero), REAL (con coma), TEXT y BLOB (bytes sueltos, como la grilla).
-- Los CHECK son reglas que la base hace cumplir sola: una fila que las rompe no entra.
-- "IF NOT EXISTS": correrlo de nuevo con la base ya armada no borra ni cambia nada.

-- Un examen: el orden de los números que va a pedir la página, decidido al empezar.
CREATE TABLE IF NOT EXISTS exams (
    id          INTEGER PRIMARY KEY,  -- 1, 2, 3...: lo numera SQLite solo
    started_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),  -- en UTC
    plan        TEXT    NOT NULL      -- "7302918...": el número pedido en cada turno
                CHECK (length(plan) > 0 AND plan NOT GLOB '*[^0-9]*')  -- solo dígitos
);

-- Un dibujo: lo que dijo la red, lo que era de verdad y con qué red y perillas se corrigió.
CREATE TABLE IF NOT EXISTS drawings (
    id              INTEGER PRIMARY KEY,
    created_at      TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now')),
    mode            TEXT    NOT NULL CHECK (mode IN ('free', 'exam')),  -- libre o examen
    exam_id         INTEGER REFERENCES exams (id),  -- de qué examen (vacío en el modo libre)
    position        INTEGER,                        -- qué turno del examen: 0, 1, 2...
    truth           INTEGER NOT NULL CHECK (truth BETWEEN 0 AND 9),      -- lo que era
    predicted       INTEGER NOT NULL CHECK (predicted BETWEEN 0 AND 9),  -- lo que dijo la red
    confidence      REAL    NOT NULL CHECK (confidence BETWEEN 0 AND 1), -- cuán segura estaba
    model           TEXT    NOT NULL,  -- la versión de la red: la huella de su archivo
    center_drawing  INTEGER NOT NULL CHECK (center_drawing IN (0, 1)),   -- perilla: 1 = sí
    pen_ratio       REAL    NOT NULL,  -- perilla: el grosor del trazo
    image           BLOB    NOT NULL CHECK (length(image) = 784),  -- la grilla de 28×28 que vio
    strokes         TEXT    NOT NULL,  -- los trazos en JSON: para volver a corregir sin dibujar
    -- Un dibujo del examen tiene examen y turno; uno libre, ninguno de los dos.
    CHECK ((mode = 'exam') = (exam_id IS NOT NULL AND position IS NOT NULL)),
    CHECK (mode = 'exam' OR (exam_id IS NULL AND position IS NULL)),
    -- Un solo dibujo por turno: ni un doble clic ni dos pestañas guardan el mismo turno dos veces.
    UNIQUE (exam_id, position)
);

-- Un índice es como el índice de un libro: encuentra los dibujos de un modo y una red sin leer
-- la tabla entera, renglón por renglón.
CREATE INDEX IF NOT EXISTS drawings_by_setup ON drawings (mode, model);

-- Una vista es una consulta guardada con nombre: se usa como si fuera una tabla más.
-- Los exámenes terminados, los que tienen un dibujo por cada número pedido. El boletín cuenta
-- solo estos: uno a medias diría qué leyó la red antes de tiempo (y con 20 de 100 dibujos, los
-- números no están parejos).
CREATE VIEW IF NOT EXISTS finished_exams AS
SELECT exams.id
FROM exams
JOIN drawings ON drawings.exam_id = exams.id
GROUP BY exams.id
HAVING COUNT(*) = length(exams.plan);
