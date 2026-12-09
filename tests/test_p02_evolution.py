"""Tests de la evolución en PyTorch: la población de redes y el criadero (etapa 3)."""

import pytest
import torch
from torch import nn

from digits.config import Config
from digits.evolution import (
    Population,
    crossover,
    fitness,
    mutate,
    next_generation,
    tournament,
)
from digits.models import MLP, count_parameters

CPU = torch.device("cpu")


def gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def small(n: int = 6, hidden: int = 4, seed: int = 0) -> Population:
    return Population.random(n, hidden, CPU, gen(seed))


def test_random_shapes_and_count_match_the_mlp():
    pop = small(n=5, hidden=8)
    assert len(pop) == 5
    assert pop.hidden_size == 8
    assert pop.hidden_w.shape == (5, 8, 784)  # filas = neuronas, como la planilla de m01
    assert pop.hidden_b.shape == (5, 8)
    assert pop.output_w.shape == (5, 10, 8)
    assert pop.output_b.shape == (5, 10)
    assert pop.n_weights == count_parameters(MLP(8))  # 6.370: los mismos números ajustables


def test_born_like_pytorch_linear():
    # Mismo punto de partida que la red de backprop: entre ±1/√entradas.
    pop = small(n=20, hidden=16)
    assert pop.hidden_w.abs().max() <= 1 / 784**0.5
    assert pop.hidden_b.abs().max() <= 1 / 784**0.5
    assert pop.output_w.abs().max() <= 1 / 16**0.5
    assert pop.hidden_w.abs().max() > 0.8 / 784**0.5  # y no todos chiquitos: usa el rango


def test_random_is_repeatable():
    a, b, c = small(seed=1), small(seed=1), small(seed=2)
    assert torch.equal(a.hidden_w, b.hidden_w)
    assert not torch.equal(a.hidden_w, c.hidden_w)


def test_to_mlp_gives_the_same_answers_as_inside_the_population():
    pop = small(n=4, hidden=8)
    x = torch.rand(7, 1, 28, 28, generator=gen(3))
    all_logits = pop.logits(x, use_amp=False)  # [4 redes, 7 dibujos, 10 puntajes]
    assert all_logits.shape == (4, 7, 10)
    for i in range(4):
        mlp = pop.to_mlp(i)
        assert isinstance(mlp, MLP)
        torch.testing.assert_close(mlp(x), all_logits[i])


def test_to_mlp_is_a_copy():
    pop = small()
    mlp = pop.to_mlp(0)
    with torch.no_grad():
        mlp.hidden.weight.zero_()
    assert pop.hidden_w[0].abs().sum() > 0  # la población no se enteró


def test_select_copies():
    # La lección del .copy(): la élite no puede ser un link a los pesos de la generación vieja.
    pop = small()
    chosen = pop.select(torch.tensor([2, 0]))
    torch.testing.assert_close(chosen.hidden_w[0], pop.hidden_w[2])
    chosen.hidden_w.zero_()
    assert pop.hidden_w[2].abs().sum() > 0


def test_concat_joins_in_order():
    a, b = small(n=2, seed=1), small(n=3, seed=2)
    both = Population.concat([a, b])
    assert len(both) == 5
    torch.testing.assert_close(both.output_b[2], b.output_b[0])


def test_less_error_means_more_fitness():
    # Una red que pone el puntaje alto en la respuesta correcta tiene que ganarle a una que no.
    pop = small(n=2, hidden=4)
    x = torch.rand(10, 1, 28, 28, generator=gen(4))
    y = torch.arange(10)
    with torch.no_grad():
        pop.output_w.zero_()
        pop.output_b.zero_()
        pop.output_b[0] = torch.linspace(-1, 1, 10)  # la 0: un poco de todo
        pop.output_b[1, 3] = 10.0  # la 1: siempre dice 3, muy segura
    scores = fitness(pop, x, y, use_amp=False)
    assert scores.shape == (2,)
    # Las dos aciertan 1 de 10, pero la 1 está muy segura de 9 respuestas equivocadas.
    assert scores[0] > scores[1]
    assert (scores < 0).all()  # el puntaje es "menos el error": cero sería perfecto


def test_broken_network_comes_last():
    # Una red con pesos rotos (NaN) no puede ganar: para PyTorch, NaN es "el más grande".
    pop = small(n=3, hidden=4)
    with torch.no_grad():
        pop.hidden_w[1].fill_(float("nan"))
    x = torch.rand(10, 1, 28, 28, generator=gen(12))
    scores = fitness(pop, x, torch.arange(10), use_amp=False)
    assert scores[1] == -torch.inf
    assert scores.argmax() != 1
    assert torch.argsort(scores, descending=True)[-1] == 1


def test_tournament_picks_the_best_entrant():
    scores = torch.tensor([0.0, 5.0, 1.0, 2.0])
    picks = tournament(scores, 200, 4, gen(5))
    assert picks.shape == (200,)
    # Con torneos de 4 entre 4 redes, la mejor (la 1) gana casi siempre.
    assert (picks == 1).float().mean() > 0.6
    assert (picks == 0).float().mean() < 0.05  # la peor solo gana si sale sola 4 veces


def test_tournament_of_one_is_pure_luck():
    scores = torch.tensor([0.0, 5.0, 1.0, 2.0])
    picks = tournament(scores, 4000, 1, gen(6))
    shares = torch.bincount(picks, minlength=4).float() / 4000
    assert shares.min() > 0.2  # todas salen más o menos lo mismo


def test_crossover_takes_whole_neurons():
    # Cada neurona del hijo viene entera de la mamá o del papá: sus 784 pesos de entrada, su
    # sesgo y lo que le dice a cada número de la salida (como los asesores de los autos).
    mothers = small(n=50, hidden=6, seed=1)
    fathers = small(n=50, hidden=6, seed=2)
    kids = crossover(mothers, fathers, gen(7))
    from_father = kids.hidden_b == fathers.hidden_b  # [50, 6]
    assert torch.equal(
        kids.hidden_w, torch.where(from_father[:, :, None], fathers.hidden_w, mothers.hidden_w)
    )
    assert torch.equal(
        kids.output_w, torch.where(from_father[:, None, :], fathers.output_w, mothers.output_w)
    )
    share = from_father.float().mean().item()
    assert 0.35 < share < 0.65  # moneda pareja


def test_mutation_changes_some_numbers_and_not_the_parent():
    pop = small(n=10, hidden=16)
    before = pop.hidden_w.clone()
    mutant = mutate(pop, rate=0.1, strength=0.01, generator=gen(8))
    assert torch.equal(pop.hidden_w, before)  # el padre quedó igual
    changed = (mutant.hidden_w != pop.hidden_w).float().mean().item()
    assert 0.08 < changed < 0.12  # 1 de cada 10
    step = (mutant.hidden_w - pop.hidden_w).abs().max().item()
    assert 0 < step < 0.01 * 6  # empujones del tamaño de la perilla


def test_mutation_rate_zero_copies():
    pop = small()
    same = mutate(pop, rate=0.0, strength=0.5, generator=gen(9))
    assert torch.equal(same.hidden_w, pop.hidden_w)
    same.hidden_w.zero_()
    assert pop.hidden_w.abs().sum() > 0  # copia, no link


def test_next_generation_keeps_the_elite_in_order():
    cfg = Config(population=8, elite=2)
    pop = small(n=8, hidden=4)
    scores = torch.tensor([0.1, 0.9, 0.3, 0.5, 0.2, 0.8, 0.0, 0.4])
    new = next_generation(pop, scores, cfg, gen(10))
    assert len(new) == 8
    torch.testing.assert_close(new.hidden_w[0], pop.hidden_w[1])  # la mejor, primera
    torch.testing.assert_close(new.hidden_w[1], pop.hidden_w[5])  # la segunda
    new.hidden_w.zero_()
    assert pop.hidden_w.abs().sum() > 0  # la generación nueva no comparte memoria


def test_next_generation_without_elite():
    cfg = Config(population=6, elite=0)
    new = next_generation(small(n=6), torch.zeros(6), cfg, gen(11))
    assert len(new) == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="necesita la GPU")
def test_logits_in_fp16_on_the_gpu_are_close():
    cuda = torch.device("cuda")
    pop = Population.random(3, 32, cuda, torch.Generator(device=cuda).manual_seed(0))
    x = torch.rand(50, 1, 28, 28, device=cuda)
    full = pop.logits(x, use_amp=False)
    half = pop.logits(x, use_amp=True)
    assert half.dtype == torch.float32  # se devuelve en fp32 aunque se calcule en fp16
    torch.testing.assert_close(half, full, atol=0.02, rtol=0.02)


def test_population_is_not_a_module():
    # Una población no es una red de PyTorch: son N redes en cuatro planillas. Solo el
    # campeón (to_mlp) se vuelve un nn.Module.
    assert not isinstance(small(), nn.Module)
