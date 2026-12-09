"""La evolución del Proyecto 1, con redes simples de MNIST en vez de autos (etapa 3).

El mismo criadero de pilotos, pieza por pieza (ver `proyectos/p01_autos/autos/evolution.py`):
    1. puntaje (fitness): cada red adivina los mismos 1000 dibujos; menos error, más puntaje
    2. élite: las mejores pasan intactas a la generación siguiente
    3. torneo: para cada lugar que queda se sortean unas pocas redes; gana la de más puntaje
    4. cruce: la hija arma su capa oculta con neuronas enteras de la mamá y del papá
    5. mutación: a algunos números de la hija se les da un empujoncito al azar

Lo nuevo es la escala: el cerebro de un auto tenía 74 números; una red simple de MNIST con 128
neuronas, 101.770. Y en vez de una red por auto en NumPy, las 200 redes viven en la GPU como
cuatro planillas apiladas (`Population`), y adivinan todas a la vez con una sola cuenta.

Nadie le dice a ningún número hacia dónde moverse (eso es lo que hace backprop): las redes con
menos error tienen más hijas, y las hijas se parecen a sus padres con alguna novedad.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from digits.config import Config
from digits.models import DIGITS, MLP, PIXELS


@dataclass(frozen=True)
class Population:
    """N redes simples, guardadas como cuatro planillas apiladas (una "hoja" por red).

    Cada hoja tiene la misma forma que los pesos de la red simple (`MLP`): filas = neuronas,
    como la planilla W del módulo 1. Así el campeón se copia a un `MLP` sin dar vuelta nada.
    """

    hidden_w: torch.Tensor  # [N, H, 784]: cada neurona oculta, qué mira de cada píxel
    hidden_b: torch.Tensor  # [N, H]: el sesgo de cada neurona oculta
    output_w: torch.Tensor  # [N, 10, H]: cada número, cuánto escucha a cada neurona oculta
    output_b: torch.Tensor  # [N, 10]: el sesgo de cada número

    @classmethod
    def random(
        cls, n: int, hidden: int, device: torch.device, generator: torch.Generator
    ) -> "Population":
        """N redes al azar, nacidas igual que la red simple de PyTorch (`nn.Linear`).

        Cada peso y sesgo, al azar entre ±1/√(entradas de su neurona): ±0,036 en la capa oculta
        (784 entradas) y ±0,09 en la de salida con 128 neuronas. Mismo punto de partida que la
        red que aprende corrigiendo errores: la carrera es pareja desde la largada.
        """

        def uniform(shape: tuple[int, ...], fan_in: int) -> torch.Tensor:
            bound = 1 / fan_in**0.5
            return (torch.rand(shape, device=device, generator=generator) * 2 - 1) * bound

        return cls(
            hidden_w=uniform((n, hidden, PIXELS), PIXELS),
            hidden_b=uniform((n, hidden), PIXELS),
            output_w=uniform((n, DIGITS, hidden), hidden),
            output_b=uniform((n, DIGITS), hidden),
        )

    def __len__(self) -> int:
        return self.hidden_w.shape[0]

    @property
    def hidden_size(self) -> int:
        return self.hidden_w.shape[1]

    @property
    def n_weights(self) -> int:
        """Números ajustables de cada red (pesos y sesgos), como `count_parameters` del MLP."""
        return sum(
            t[0].numel() for t in (self.hidden_w, self.hidden_b, self.output_w, self.output_b)
        )

    def select(self, which: torch.Tensor) -> "Population":
        """Las redes de esos lugares, en ese orden, como copias nuevas.

        Indexar con una lista de lugares siempre arma planillas nuevas en PyTorch (como en
        NumPy): la élite elegida no comparte memoria con la generación vieja.
        """
        return Population(
            self.hidden_w[which], self.hidden_b[which], self.output_w[which], self.output_b[which]
        )

    @classmethod
    def concat(cls, groups: list["Population"]) -> "Population":
        """Junta varios grupos de redes en una sola población, en orden."""
        return cls(*(torch.cat([getattr(g, name) for g in groups]) for name in _FIELDS))

    def logits(self, x: torch.Tensor, use_amp: bool) -> torch.Tensor:
        """Todas las redes adivinan los mismos dibujos, de una: [B, 1, 28, 28] → [N, B, 10].

        La misma cuenta que `MLP.forward`, pero con una hoja por red: PyTorch multiplica las N
        planillas a la vez (como los 200 autos pensando juntos en el Proyecto 1). En la GPU, con
        `use_amp`, la multiplicación grande va en fp16 (regla de cm); el resultado vuelve en fp32.
        """
        x = x.flatten(1)  # cada dibujo en fila: [B, 784]
        with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=use_amp):
            # [B, 784] contra [N, 784, H] → [N, B, H]: cada red mira cada dibujo.
            hidden = torch.relu(x @ self.hidden_w.transpose(1, 2) + self.hidden_b[:, None, :])
            out = hidden @ self.output_w.transpose(1, 2) + self.output_b[:, None, :]
        return out.float()

    def to_mlp(self, i: int) -> MLP:
        """La red `i` como una red simple más (`MLP`), con copias de sus pesos.

        Así el campeón de la evolución rinde el mismo simulacro y el mismo examen que la red que
        aprendió corrigiendo errores, con el mismo código (`training.evaluate`). En fp32 da
        exactamente lo mismo que `logits`; en fp16 puede diferir en el redondeo (el `MLP` suma
        el sesgo en fp16 y la población en fp32), milésimas que no cambian la comparación.
        """
        mlp = MLP(self.hidden_size).to(self.hidden_w.device)
        mlp.load_state_dict(
            {
                "hidden.weight": self.hidden_w[i].clone(),
                "hidden.bias": self.hidden_b[i].clone(),
                "out.weight": self.output_w[i].clone(),
                "out.bias": self.output_b[i].clone(),
            }
        )
        return mlp.eval()


_FIELDS = ("hidden_w", "hidden_b", "output_w", "output_b")


# --- 1. El puntaje (fitness) ---------------------------------------------------------------


@torch.no_grad()  # la evolución no corrige con backprop: no hace falta anotar nada
def fitness(
    population: Population, x: torch.Tensor, y: torch.Tensor, use_amp: bool
) -> torch.Tensor:
    """El puntaje de cada red: menos su error promedio con estos dibujos. [N]

    Es el mismo error que corrige backprop en la etapa 2 (cross entropy): no solo si acertó,
    sino cuán segura estaba de la respuesta correcta (como el progreso fino por la pista del
    Proyecto 1, que casi no deja empates). Va con signo menos para que más sea mejor: 0 sería
    perfecto. Así, las dos formas de aprender usan el mismo puntaje; lo que cambia es cómo.

    Una red rota (pesos tan grandes que en fp16 dan infinito o NaN) queda última: para PyTorch
    un NaN es "el más grande" al ordenar, y sin esto ganaría todos los torneos.
    """
    logits = population.logits(x, use_amp)  # [N, B, 10]
    n, b, _ = logits.shape
    errors = F.cross_entropy(logits.reshape(n * b, DIGITS), y.repeat(n), reduction="none")
    scores = -errors.view(n, b).mean(dim=1)
    return torch.nan_to_num(scores, nan=-torch.inf)


# --- 2 a 5. De una generación a la siguiente -----------------------------------------------


def tournament(scores: torch.Tensor, n: int, size: int, generator: torch.Generator) -> torch.Tensor:
    """Elige n padres por torneo: devuelve sus lugares en la población. [n]

    Para cada padre se sacan `size` redes de un sombrero (puede salir dos veces la misma) y gana
    la de más puntaje. Las buenas ganan seguido, pero alguna del montón a veces cae en un torneo
    flojo y también es madre: eso mantiene variedad.
    """
    entrants = torch.randint(
        0, len(scores), (n, size), device=scores.device, generator=generator
    )  # [n, size]
    winner = scores[entrants].argmax(dim=1)  # en qué columna está la mejor de cada fila
    return entrants[torch.arange(n, device=scores.device), winner]


def crossover(mothers: Population, fathers: Population, generator: torch.Generator) -> Population:
    """Una hija por cada pareja (mothers[i], fathers[i]), mezclando neuronas enteras.

    Para cada neurona oculta se tira una moneda: la hija se la lleva entera de la mamá o del
    papá, con todo lo que la define (sus 784 pesos de entrada, su sesgo y cuánto la escucha
    cada número de la salida). Es el cruce de asesores enteros de los autos: mezclar números
    sueltos rompería neuronas que funcionaban bien a medias de cada lado.
    """
    n, hidden = mothers.hidden_b.shape
    device = mothers.hidden_b.device
    from_father = torch.rand((n, hidden), device=device, generator=generator) < 0.5  # [N, H]
    bias_from_father = torch.rand((n, DIGITS), device=device, generator=generator) < 0.5

    # torch.where siempre arma planillas nuevas: la hija no comparte memoria con ningún padre.
    return Population(
        hidden_w=torch.where(from_father[:, :, None], fathers.hidden_w, mothers.hidden_w),
        hidden_b=torch.where(from_father, fathers.hidden_b, mothers.hidden_b),
        output_w=torch.where(from_father[:, None, :], fathers.output_w, mothers.output_w),
        output_b=torch.where(bias_from_father, fathers.output_b, mothers.output_b),
    )


def mutate(
    population: Population, rate: float, strength: float, generator: torch.Generator
) -> Population:
    """Las mismas redes con algunos números cambiados un poco (copias nuevas).

    Cada número tiene `rate` de chances de mutar (0.1 = 1 de cada 10). Al que muta se le suma
    un empujoncito al azar de tamaño `strength`, para un lado o para el otro. Es la única forma
    de que aparezca algo que ningún padre tenía: el "precio de probar" del Proyecto 1.
    """

    def nudge(weights: torch.Tensor) -> torch.Tensor:
        hit = torch.rand(weights.shape, device=weights.device, generator=generator) < rate
        push = torch.randn(weights.shape, device=weights.device, generator=generator)
        return weights + hit * push * strength  # suma nueva: el original no se toca

    return Population(*(nudge(getattr(population, name)) for name in _FIELDS))


def next_generation(
    population: Population, scores: torch.Tensor, cfg: Config, generator: torch.Generator
) -> Population:
    """La generación siguiente: misma cantidad de redes, todas en planillas nuevas.

    Las primeras `elite` son las mejores de esta generación, intactas y ordenadas (la 0 es la
    mejor). El resto son hijas: torneo para elegir mamá y papá, cruce y mutación.
    """
    best_first = torch.argsort(scores, descending=True, stable=True)
    elite = population.select(best_first[: cfg.elite])  # select copia: la élite no se toca más

    n_children = len(population) - cfg.elite
    mothers = population.select(tournament(scores, n_children, cfg.tournament_size, generator))
    fathers = population.select(tournament(scores, n_children, cfg.tournament_size, generator))
    children = mutate(
        crossover(mothers, fathers, generator), cfg.mutation_rate, cfg.mutation_strength, generator
    )
    return Population.concat([elite, children])
