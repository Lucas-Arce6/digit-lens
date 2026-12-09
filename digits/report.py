"""Gráficos del Proyecto 2 (matplotlib, sin ventana: se guardan como PNG en `runs/p02/`)."""

from pathlib import Path

from matplotlib.patches import FancyBboxPatch, Rectangle

from digits import theme
from digits.benchmark import RaceResult

BAR_HEIGHT = 0.34  # alto de cada barra, en "filas" (fina: el resto del renglón queda de aire)
END_RADIUS_PX = 4  # esquina redondeada en la punta de la barra; el lado del cero queda recto


def _pyplot():
    """matplotlib sin ventana (solo dibuja en el archivo)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def format_times(speedup: float) -> str:
    """'×74', o con un decimal si es chico ('×3,4'). La CPU contra sí misma da '×1'."""
    if speedup >= 10 or speedup == round(speedup):
        return f"×{speedup:.0f}"
    return f"×{speedup:.1f}".replace(".", ",")


def _radius_in_data(ax) -> tuple[float, float]:
    """El radio de la punta (en píxeles) pasado a unidades de cada eje.

    matplotlib redondea en unidades del gráfico, y una unidad del eje x y una del y no miden lo
    mismo en pantalla: sin esta cuenta la curva saldría aplastada.
    """
    ax.figure.canvas.draw()  # para que el eje ya sepa cuántos píxeles mide
    box = ax.get_window_extent()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    return END_RADIUS_PX * (x1 - x0) / box.width, END_RADIUS_PX * abs(y1 - y0) / box.height


def _rounded_hbar(ax, y: float, width: float, color: str, radius: tuple[float, float]) -> None:
    """Una barra horizontal con la punta redondeada y el lado del cero recto."""
    radius_x = min(radius[0], width / 2)
    bottom = y - BAR_HEIGHT / 2
    ax.add_patch(
        FancyBboxPatch(
            (0, bottom),
            width,
            BAR_HEIGHT,
            boxstyle=f"round,pad=0,rounding_size={radius_x}",
            mutation_aspect=radius[1] / radius_x,
            linewidth=0,
            facecolor=color,
        )
    )
    # Tapa las dos esquinas del lado del cero: la barra "nace" recta de la línea de base.
    ax.add_patch(Rectangle((0, bottom), radius_x, BAR_HEIGHT, linewidth=0, facecolor=color))


def save_race_chart(results: list[RaceResult], path: Path, subtitle: str = "") -> None:
    """Barras horizontales: cuántas veces más rápido que la CPU es cada corredor.

    Una barra por corredor, la más rápida en el acento y las demás en gris, con "×N" en la
    punta. Los segundos y los TFLOPS quedan en la tabla que imprime gpu_check.py.
    """
    plt = _pyplot()
    rows = len(results)
    fig, ax = plt.subplots(figsize=(8, 1.4 + 0.62 * rows), dpi=150)
    fig.patch.set_facecolor(theme.PAPER)
    ax.set_facecolor(theme.PAPER)
    fig.text(0.02, 0.93, "Veces más rápido que la CPU", color=theme.INK, fontsize=13, va="top")
    if subtitle:
        fig.text(0.02, 0.80, subtitle, color=theme.INK_SOFT, fontsize=9.5, va="top")
    fig.subplots_adjust(left=0.17, right=0.97, top=0.66 if subtitle else 0.78, bottom=0.08)

    fastest = max(r.speedup for r in results)
    ax.set_xlim(0, fastest * 1.12)  # aire a la derecha para la etiqueta de la más rápida
    ax.set_ylim(rows - 0.5, -0.5)  # el primero (la CPU) arriba
    ax.set_yticks(range(rows), [r.label for r in results])
    ax.tick_params(axis="y", length=0, colors=theme.INK, labelsize=10, pad=8)
    ax.set_xticks([])
    for side in ("top", "right", "bottom"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(theme.INK_SOFT)

    radius = _radius_in_data(ax)
    for row, result in enumerate(results):
        color = theme.ACCENT if result.speedup == fastest and rows > 1 else theme.CONTEXT
        _rounded_hbar(ax, row, result.speedup, color, radius)
        ax.annotate(
            format_times(result.speedup),
            (result.speedup, row),
            xytext=(6, 0),
            textcoords="offset points",
            va="center",
            color=theme.INK,
            fontsize=11,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=theme.PAPER)
    plt.close(fig)
