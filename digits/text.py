"""Números escritos como se escriben acá: coma decimal y punto de miles.

Viven aparte de los gráficos (`report.py`, que usa matplotlib) para que la app los use sin
cargar matplotlib: la imagen de Docker no lo necesita.
"""


def decimal(value: float, decimals: int = 1) -> str:
    """Número con coma decimal, como se escribe acá: 5,9."""
    return f"{value:.{decimals}f}".replace(".", ",")


def thousands(count: int) -> str:
    """Entero con punto de miles: 101.770."""
    return f"{count:,}".replace(",", ".")


def percent(fraction: float, decimals: int = 1) -> str:
    """0.9876 → '98,8%'."""
    return f"{decimal(fraction * 100, decimals)}%"
