"""Colores de la dirección visual del Proyecto 2: una hoja de cuaderno cuadriculado.

Papel claro, tinta oscura para el texto, cuadrícula celeste suave y azul de birome como único
acento. La tipografía se elige en la etapa 4 (la app); hasta entonces, la de matplotlib.

Marcas validadas con el script de dataviz contra el papel: ACCENT y CONTEXT pasan contraste
(3:1 o más), visión normal y daltonismo. CONTEXT "falla" el piso de color a propósito: es gris,
la serie de fondo que deja resaltar al acento (como el promedio del Proyecto 1).
"""

PAPER = "#f7f5ef"  # fondo: papel
INK = "#1d2733"  # texto principal: tinta casi negra
INK_SOFT = "#5b6675"  # texto secundario
GRID = "#d6e4ef"  # cuadrícula celeste del cuaderno (líneas de fondo)
ACCENT = "#2350c4"  # azul birome: lo que importa en cada gráfico
CONTEXT = "#7a8595"  # gris: lo demás

# Pesos de las neuronas (etapa 2): azul suma, naranja resta, como en el Proyecto 1; el cero es
# el papel. Par validado con el script de dataviz sobre PAPER (contraste, daltonismo y visión
# normal: todo pasa).
POSITIVE = ACCENT
NEGATIVE = "#c8661a"  # naranja

# La carrera de la etapa 3: corregir errores en el acento y la evolución en naranja (el mismo
# par validado de arriba: contraste, daltonismo y visión normal pasan sobre PAPER).
BACKPROP = ACCENT
EVOLUTION = NEGATIVE
