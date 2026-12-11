"""Gráficos del Proyecto 2 (matplotlib, sin ventana: se guardan como PNG en `runs/p02/`)."""

from pathlib import Path

import torch
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.text import Annotation

from digits import theme
from digits.benchmark import RaceResult
from digits.race import RunResult
from digits.text import decimal, thousands
from digits.training import EpochStats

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


# --- Etapa 2: entrenamiento -----------------------------------------------------------------

LINE_WIDTH = 2.0
MARKER_SIZE = 5  # puntos chicos en cada época (son pocas): se ve dónde hay dato


def _style_axis(ax) -> None:
    """Ejes discretos: grilla celeste de cuaderno, sin marco arriba ni a la derecha."""
    ax.set_facecolor(theme.PAPER)
    ax.grid(True, color=theme.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(theme.INK_SOFT)
    ax.tick_params(colors=theme.INK_SOFT, labelsize=9)


def save_training_chart(
    history: list[EpochStats], best_epoch: int, path: Path, title: str, subtitle: str = ""
) -> None:
    """Dos paneles, uno al lado del otro: el error (tiene que bajar) y el acierto (subir).

    Validación en el acento (es lo que importa: dibujos que no practicó) y entrenamiento en
    gris. Si las dos líneas se separan (entrenamiento sigue mejorando y validación no), la red
    se está memorizando los ejercicios: sobreajuste. La línea punteada es la mejor época.
    """
    plt = _pyplot()
    epochs = [s.epoch for s in history]
    fig, (ax_loss, ax_acc) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=150)
    fig.patch.set_facecolor(theme.PAPER)
    fig.text(0.02, 0.95, title, color=theme.INK, fontsize=13, va="top")
    if subtitle:  # por ejemplo, cómo leer las curvas cuando se practica con dibujos movidos
        fig.text(0.02, 0.885, subtitle, color=theme.INK_SOFT, fontsize=9.5, va="top")
    legend_y = 0.84 if subtitle else 0.89
    # Leyenda: la marca con el color de la serie y el texto en tinta (además de los nombres al
    # final de las líneas).
    handles = [
        Line2D(
            [],
            [],
            color=theme.ACCENT,
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE,
            label="validación",
        ),
        Line2D(
            [],
            [],
            color=theme.CONTEXT,
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE,
            label="entrenamiento",
        ),
        Line2D(
            [],
            [],
            color=theme.INK_SOFT,
            linewidth=1,
            linestyle=(0, (2, 3)),
            label=f"mejor época: {best_epoch}",
        ),
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.012, legend_y),
        ncol=3,
        frameon=False,
        labelcolor=theme.INK,
        fontsize=9.5,
        handlelength=2.2,
        columnspacing=1.6,
    )
    fig.subplots_adjust(
        left=0.06, right=0.865, top=0.67 if subtitle else 0.72, bottom=0.12, wspace=0.3
    )

    panels = (
        (
            ax_loss,
            "Error (más bajo, mejor)",
            [s.train_loss for s in history],
            [s.val_loss for s in history],
            lambda v: decimal(v, 2),
        ),
        (
            ax_acc,
            "Acierto (más alto, mejor)",
            [s.train_acc * 100 for s in history],
            [s.val_acc * 100 for s in history],
            lambda v: f"{decimal(v)}%",
        ),
    )
    for ax, label, train_values, val_values, fmt in panels:
        _style_axis(ax)
        ax.set_title(label, color=theme.INK, fontsize=10.5, loc="left", pad=8)
        ax.plot(
            epochs,
            train_values,
            color=theme.CONTEXT,
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE,
        )
        ax.plot(
            epochs,
            val_values,
            color=theme.ACCENT,
            linewidth=LINE_WIDTH,
            marker="o",
            markersize=MARKER_SIZE,
        )
        ax.axvline(best_epoch, color=theme.INK_SOFT, linewidth=1, linestyle=(0, (2, 3)))
        ax.set_xlabel("época", color=theme.INK_SOFT, fontsize=9)
        ax.set_xticks(epochs if len(epochs) <= 12 else epochs[:: max(1, len(epochs) // 10)])
        # fmt=fmt: el formato se usa al guardar, cuando el for ya pasó al otro panel.
        ax.yaxis.set_major_formatter(lambda v, _, fmt=fmt: fmt(v))
        # Nombre y valor al final de cada línea: se lee sin ir a la leyenda.
        for values, name in ((val_values, "validación"), (train_values, "entrenamiento")):
            # Los nombres van solo en el panel del acierto: en el del error, el nombre se
            # pisaría con los números del panel de al lado (y la leyenda ya los dice).
            ax.annotate(
                f"{fmt(values[-1])} {name}" if ax is ax_acc else fmt(values[-1]),
                (epochs[-1], values[-1]),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                color=theme.INK,
                fontsize=8.5,
                annotation_clip=False,
            )
        if len(epochs) == 1:
            ax.set_xlim(0.5, 1.5)
    _separate_end_labels(ax_loss)
    _separate_end_labels(ax_acc)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=theme.PAPER)
    plt.close(fig)


def _separate_end_labels(ax, min_gap_px: float = 12) -> None:
    """Si las dos etiquetas del final quedan encimadas, las abre un poco en vertical."""
    # Solo las etiquetas de punta de línea (annotate): no los textos sueltos del panel.
    labels = [t for t in ax.texts if isinstance(t, Annotation)]
    if len(labels) != 2:
        return
    ax.figure.canvas.draw()
    y = [t.get_window_extent().y0 for t in labels]
    gap = abs(y[0] - y[1])
    if gap >= min_gap_px:
        return
    push = (min_gap_px - gap) / 2 + 1
    upper, lower = (0, 1) if y[0] >= y[1] else (1, 0)
    for index, sign in ((upper, 1), (lower, -1)):
        x_off, y_off = labels[index].xyann
        labels[index].xyann = (x_off, y_off + sign * push)


def _ink_on_paper():
    """Escala para mostrar un dibujo de MNIST como tinta sobre papel (0 = papel, 1 = tinta)."""
    return LinearSegmentedColormap.from_list("tinta", [theme.PAPER, theme.INK])


def save_mistakes_gallery(
    images: torch.Tensor,
    predictions: torch.Tensor,
    labels: torch.Tensor,
    path: Path,
    limit: int = 40,
) -> None:
    """La galería de errores: los dibujos de test que la red erró, con lo que dijo.

    Muchas veces el error se entiende al verlo: un 4 que parece 9, un 7 con palito que parece 2.
    Si los errores son dibujos claros, la red tiene para mejorar; si son garabatos, no tanto.
    """
    plt = _pyplot()
    wrong = (predictions != labels).nonzero().flatten()
    shown = wrong[:limit]
    columns = 8
    rows = max(1, -(-len(shown) // columns))
    fig, axes = plt.subplots(rows, columns, figsize=(10, 1.45 * rows + 1.0), dpi=150, squeeze=False)
    fig.patch.set_facecolor(theme.PAPER)
    fig.text(
        0.02,
        1 - 0.28 / (1.45 * rows + 1.0),
        f"Los que erró: {thousands(len(wrong))} de {thousands(len(labels))} dibujos de test",
        color=theme.INK,
        fontsize=13,
        va="top",
    )
    fig.text(
        0.02,
        1 - 0.62 / (1.45 * rows + 1.0),
        f"Abajo de cada uno: lo que era y lo que dijo la red (se muestran {len(shown)})",
        color=theme.INK_SOFT,
        fontsize=9.5,
        va="top",
    )
    fig.subplots_adjust(
        left=0.02,
        right=0.98,
        bottom=0.4 / (1.45 * rows + 1.0),
        top=1 - 1.0 / (1.45 * rows + 1.0),
        hspace=0.45,
        wspace=0.12,
    )
    cmap = _ink_on_paper()
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, shown.tolist()):
        ax.imshow(images[index].numpy(), cmap=cmap, vmin=0, vmax=255, interpolation="nearest")
        ax.set_title(
            f"era {labels[index].item()} · dijo {predictions[index].item()}",
            color=theme.INK,
            fontsize=8.5,
            y=-0.22,
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=theme.PAPER)
    plt.close(fig)


def save_neurons_gallery(weights: torch.Tensor, path: Path, count: int = 24) -> None:
    """Qué busca cada neurona de la red simple: sus 784 pesos dibujados como una imagen.

    Azul: si hay tinta ahí, la neurona se enciende (suma). Naranja: si hay tinta ahí, se apaga
    (resta). Papel: no le importa. Cada neurona tiene su propia escala (la más intensa de cada
    una llega al color pleno), para que se vea su forma aunque sus pesos sean chicos.
    """
    plt = _pyplot()
    shown = weights[:count].detach().float().cpu()
    columns = 8
    rows = -(-len(shown) // columns)
    height = 1.3 * rows + 1.0
    fig, axes = plt.subplots(rows, columns, figsize=(10, height), dpi=150, squeeze=False)
    fig.patch.set_facecolor(theme.PAPER)
    fig.text(
        0.02,
        1 - 0.28 / height,
        "Qué busca cada neurona de la red simple",
        color=theme.INK,
        fontsize=13,
        va="top",
    )
    fig.text(
        0.02,
        1 - 0.62 / height,
        f"Sus 784 pesos como una imagen de 28×28 (las primeras {len(shown)} de "
        f"{len(weights)}). Azul: tinta ahí la enciende · naranja: tinta ahí la apaga",
        color=theme.INK_SOFT,
        fontsize=9.5,
        va="top",
    )
    fig.subplots_adjust(
        left=0.02, right=0.98, bottom=0.35 / height, top=1 - 0.95 / height, hspace=0.35, wspace=0.12
    )
    cmap = LinearSegmentedColormap.from_list("pesos", [theme.NEGATIVE, theme.PAPER, theme.POSITIVE])
    for ax in axes.flat:
        ax.axis("off")
    for number, (ax, neuron) in enumerate(zip(axes.flat, shown), start=1):
        strongest = neuron.abs().max().item() or 1.0
        ax.imshow(
            neuron.reshape(28, 28).numpy(),
            cmap=cmap,
            vmin=-strongest,
            vmax=strongest,
            interpolation="nearest",
        )
        ax.set_title(f"neurona {number}", color=theme.INK_SOFT, fontsize=8, y=-0.2)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=theme.PAPER)
    plt.close(fig)


# --- Etapa 3: la carrera entre corregir errores y la evolución ------------------------------

METHOD_NAMES = {"backprop": "corregir errores", "evolution": "evolución"}
METHOD_COLORS = {"backprop": theme.BACKPROP, "evolution": theme.EVOLUTION}

# Los textos del gráfico de la etapa 3, en castellano y en inglés (el del README, etapa 6).
EVOLUTION_TEXTS = {
    "es": {
        "title": "La misma red, {seconds} segundos de GPU: corregir errores contra evolución",
        "subtitle": "Acierto en validación (dibujos que no practicó) mientras aprende. De "
        "izquierda a derecha, redes más grandes",
        "backprop": "corregir errores",
        "evolution": "evolución",
        "panel": "{size} neuronas · {weights} números",
        "x": "segundos de GPU",
        "verdict": "examen: la evolución hace\n{more}",
        "more": "{ratio} veces más errores",
        "fewer": "menos errores",
        "none": "errores, contra ninguno",
    },
    "en": {
        "title": "Same network, {seconds} seconds of GPU: backpropagation vs. evolution",
        "subtitle": "Validation accuracy (digits it never trained on) while it learns. Left to "
        "right, bigger networks",
        "backprop": "backpropagation",
        "evolution": "evolution",
        "panel": "{size} neurons · {weights} weights",
        "x": "seconds of GPU",
        "verdict": "test set: evolution makes\n{more}",
        "more": "{ratio}× more errors",
        "fewer": "fewer errors",
        "none": "errors, against none",
    },
}


def _decimal(value: float, decimals: int, lang: str) -> str:
    """5,9 en castellano; 5.9 en inglés."""
    return decimal(value, decimals) if lang == "es" else f"{value:.{decimals}f}"


def _thousands(count: int, lang: str) -> str:
    """101.770 en castellano; 101,770 en inglés."""
    return thousands(count) if lang == "es" else f"{count:,}"


def more_errors(backprop_acc: float, evolution_acc: float, lang: str = "es") -> str:
    """Cuántos errores hace la evolución al lado de corregir errores: '6 veces más errores'."""
    texts = EVOLUTION_TEXTS[lang]
    backprop_errors, evolution_errors = 1 - backprop_acc, 1 - evolution_acc
    if backprop_errors <= 0:
        return texts["none"]
    ratio = evolution_errors / backprop_errors
    if ratio < 1:
        return texts["fewer"]
    text = f"{ratio:.0f}" if ratio >= 3.95 else _decimal(ratio, 1, lang)
    return texts["more"].format(ratio=text)


def save_evolution_chart(
    results: list[RunResult], path: Path, seconds: float, lang: str = "es"
) -> None:
    """Un panel por tamaño de red: el acierto en validación contra los segundos de GPU.

    En cada panel corren las dos formas de aprender con la misma red y el mismo reloj. De
    izquierda a derecha la red crece: si la distancia entre las dos líneas se abre, la
    evolución se queda más atrás cuanto más grande es la red. Todos los paneles comparten el
    eje del acierto (de 0 a 100%), para comparar alturas de un vistazo. `lang`: "es" o "en".
    """
    texts = EVOLUTION_TEXTS[lang]
    plt = _pyplot()
    sizes = sorted({r.hidden_size for r in results})
    fig, axes = plt.subplots(
        1, len(sizes), figsize=(2.9 * len(sizes) + 1.3, 4.4), dpi=150, sharey=True, squeeze=False
    )
    axes = axes[0]
    fig.patch.set_facecolor(theme.PAPER)
    fig.text(
        0.02,
        0.95,
        texts["title"].format(seconds=_decimal(seconds, 0, lang)),
        color=theme.INK,
        fontsize=13,
        va="top",
    )
    fig.text(
        0.02,
        0.885,
        texts["subtitle"],
        color=theme.INK_SOFT,
        fontsize=9.5,
        va="top",
    )
    handles = [
        Line2D([], [], color=METHOD_COLORS[m], linewidth=LINE_WIDTH, label=texts[m])
        for m in ("backprop", "evolution")
    ]
    fig.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.012, 0.84),
        ncol=2,
        frameon=False,
        labelcolor=theme.INK,
        fontsize=9.5,
        handlelength=2.2,
        columnspacing=1.6,
    )
    fig.subplots_adjust(left=0.05, right=0.95, top=0.68, bottom=0.13, wspace=0.42)

    for ax, size in zip(axes, sizes):
        _style_axis(ax)
        runs = {r.method: r for r in results if r.hidden_size == size}
        weights = next(iter(runs.values())).n_weights
        ax.set_title(
            texts["panel"].format(size=size, weights=_thousands(weights, lang)),
            color=theme.INK,
            fontsize=10,
            loc="left",
            pad=8,
        )
        for method in ("evolution", "backprop"):  # backprop encima: es la referencia
            if method not in runs:
                continue
            run = runs[method]
            x = [p.seconds for p in run.points]
            y = [p.val_acc * 100 for p in run.points]
            color = METHOD_COLORS[method]
            ax.plot(x, y, color=color, linewidth=LINE_WIDTH, solid_capstyle="round")
            # Un punto al final, con un anillo de papel para que se separe de la otra línea.
            ax.plot(
                x[-1:],
                y[-1:],
                marker="o",
                markersize=MARKER_SIZE + 1,
                color=color,
                markeredgecolor=theme.PAPER,
                markeredgewidth=1.5,
            )
            ax.annotate(
                f"{_decimal(y[-1], 1, lang)}%",
                (x[-1], y[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                color=theme.INK,
                fontsize=8.5,
                annotation_clip=False,
            )
        ax.set_xlim(0, seconds)
        ax.set_ylim(0, 100)
        ax.set_xlabel(texts["x"], color=theme.INK_SOFT, fontsize=9)
        ax.yaxis.set_major_formatter(lambda v, _: f"{v:.0f}%")
        if len(runs) == 2:  # el veredicto del examen final, abajo a la derecha del panel
            ax.text(
                0.97,
                0.06,
                texts["verdict"].format(
                    more=more_errors(runs["backprop"].test_acc, runs["evolution"].test_acc, lang)
                ),
                transform=ax.transAxes,
                ha="right",
                va="bottom",
                color=theme.INK_SOFT,
                fontsize=8.5,
                linespacing=1.4,
                # Fondo de papel: que la cuadrícula no le pase por encima al texto.
                bbox={"facecolor": theme.PAPER, "edgecolor": "none", "pad": 1.5},
            )
        _separate_end_labels(ax)

    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, facecolor=theme.PAPER)
    plt.close(fig)
