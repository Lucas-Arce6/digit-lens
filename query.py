"""Etapa 5: una consola SQL de solo lectura, para hacerle tus propias preguntas a tus dibujos.

Correr desde la carpeta neural_networks, con el .venv activado (o con el botón "Números: consola
SQL" de VS Code):

    python proyectos/p02_numeros/query.py          # consola: una consulta por línea, Enter vacío sale
    python proyectos/p02_numeros/query.py "SELECT truth, COUNT(*) FROM drawings GROUP BY truth"

La base se abre de solo lectura: un DELETE o un DROP TABLE dan error y no borran nada. Así se
puede practicar SQL sin miedo a romper los dibujos guardados.
"""

import argparse
import sqlite3
from contextlib import closing
from pathlib import Path

from digits.db import DEFAULT_DB, open_read_only

MAX_ROWS = 50  # más filas no entran en la pantalla: se avisa cuántas faltan
MAX_TEXT = 40  # los textos largos (los trazos en JSON) se cortan acá
EXAMPLES = (
    "SELECT mode, COUNT(*) AS dibujos FROM drawings GROUP BY mode",
    (
        "SELECT truth, COUNT(*) AS dibujos, SUM(predicted = truth) AS acerto "
        "FROM drawings WHERE mode = 'exam' GROUP BY truth"
    ),
    (
        "SELECT truth, predicted, COUNT(*) AS veces FROM drawings "
        "WHERE predicted != truth GROUP BY truth, predicted ORDER BY veces DESC"
    ),
)


def run(conn: sqlite3.Connection, sql: str) -> str:
    """Corre una consulta y devuelve la tabla como texto. Si SQLite la rechaza, dice por qué."""
    try:
        cursor = conn.execute(sql)
        rows = cursor.fetchall()
    except sqlite3.Error as error:
        if "readonly" in str(error):
            return "La base está abierta de solo lectura: acá se pregunta (SELECT), no se cambia."
        return f"SQLite no la aceptó: {error}"
    if cursor.description is None:
        return "(la consulta no devolvió una tabla)"
    columns = [column[0] for column in cursor.description]
    return table(columns, rows)


def table(columns: list[str], rows: list) -> str:
    """Las filas alineadas en columnas; los números a la derecha, como en una planilla."""
    shown = [[cell(value) for value in row] for row in rows[:MAX_ROWS]]
    widths = [max([len(name)] + [len(row[i]) for row in shown]) for i, name in enumerate(columns)]
    numeric = [
        all(isinstance(row[i], int | float) or row[i] is None for row in rows[:MAX_ROWS])
        for i in range(len(columns))
    ]

    def line(values: list[str]) -> str:
        parts = [
            value.rjust(width) if right else value.ljust(width)
            for value, width, right in zip(values, widths, numeric, strict=True)
        ]
        return "  ".join(parts).rstrip()

    lines = [line(columns), line(["-" * width for width in widths])]
    lines += [line(row) for row in shown]
    lines.append(_row_count(len(rows)))
    return "\n".join(lines)


def cell(value) -> str:
    """Un valor como se lee en la tabla. Las grillas (bytes) muestran solo su tamaño."""
    if value is None:
        return "NULL"
    if isinstance(value, bytes):
        return f"<{len(value)} bytes>"
    if isinstance(value, float):
        return f"{value:.4f}".rstrip("0").rstrip(".")  # 0.998765 → 0.9988; 0.15 → 0.15
    text = str(value)
    return text if len(text) <= MAX_TEXT else text[: MAX_TEXT - 1] + "…"


def _row_count(total: int) -> str:
    if total == 0:
        return "(ninguna fila)"
    if total == 1:
        return "(1 fila)"
    if total > MAX_ROWS:
        return (
            f"({total} filas: se ven las primeras {MAX_ROWS} y quedan {total - MAX_ROWS} más; "
            f"achicala con WHERE o LIMIT)"
        )
    return f"({total} filas)"


def tables(conn: sqlite3.Connection) -> str:
    """Las tablas de la base con sus columnas, para saber qué se puede preguntar."""
    names = conn.execute(
        "SELECT name FROM sqlite_schema WHERE type = 'table' ORDER BY name"
    ).fetchall()
    described = []
    for (name,) in names:
        # table_info da una fila por columna; la segunda es el nombre.
        columns = [row[1] for row in conn.execute("SELECT * FROM pragma_table_info(?)", (name,))]
        described.append(f"  {name} ({', '.join(columns)})")
    return "\n".join(described)


def console(conn: sqlite3.Connection, path: Path) -> None:
    """Pregunta consultas una por una hasta un Enter vacío (o Ctrl+Z y Enter, en Windows)."""
    print(f"\nLa base {path.as_posix()}, de solo lectura. Las tablas:\n{tables(conn)}")
    print("\nPor ejemplo:")
    for example in EXAMPLES:
        print(f"  {example}")
    print("\nUna consulta por línea. Enter vacío para salir.\n")
    while True:
        try:
            sql = input("sql> ").strip()
        except EOFError:
            break
        if not sql:
            break
        print(run(conn, sql), end="\n\n")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Consola SQL de solo lectura para tus dibujos.")
    parser.add_argument(
        "--db", type=Path, default=DEFAULT_DB, help="la base de dibujos (data/p02/drawings.db)"
    )
    parser.add_argument("sql", nargs="?", help="una consulta; sin consulta, abre la consola")
    args = parser.parse_args(argv)
    try:
        conn = open_read_only(args.db)
        conn.execute("SELECT 1 FROM sqlite_schema LIMIT 1")  # ¿es una base? (si no: error acá)
    except (OSError, sqlite3.Error) as error:
        raise SystemExit(f"\nNo pude abrir la base: {error}") from None
    with closing(conn):
        if args.sql:
            print(run(conn, args.sql))
        else:
            console(conn, args.db)


if __name__ == "__main__":
    main()
