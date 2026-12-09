"""Tests de las perillas (Config) y de cómo se tocan desde la línea de comandos (--set)."""

import pytest

from digits.config import Config


def test_defaults():
    cfg = Config()
    assert cfg.seed == 0
    assert cfg.device == "auto"
    assert cfg.bench_size == 4096
    assert cfg.bench_repeats == 10
    assert cfg.bench_warmup == 3


def test_override_converts_type():
    cfg = Config.with_overrides(["bench_size=512"])
    assert cfg.bench_size == 512
    assert isinstance(cfg.bench_size, int)
    assert cfg.bench_repeats == 10  # las que no se nombran quedan de fábrica


def test_override_keeps_the_base():
    base = Config(bench_repeats=2)
    cfg = Config.with_overrides(["device=cpu"], base=base)
    assert cfg.device == "cpu"
    assert cfg.bench_repeats == 2


def test_unknown_knob_lists_the_real_ones():
    with pytest.raises(ValueError, match="no existe") as error:
        Config.with_overrides(["bench_sise=512"])
    assert "bench_size" in str(error.value)


def test_bad_type_says_what_it_expects():
    with pytest.raises(ValueError, match="número entero"):
        Config.with_overrides(["bench_size=mucho"])


def test_override_needs_an_equals_sign():
    with pytest.raises(ValueError, match="campo=valor"):
        Config.with_overrides(["bench_size"])


@pytest.mark.parametrize(
    "pair, named",
    [
        ("bench_size=0", "bench_size"),
        ("bench_size=20000", "16384"),  # más grande, la CPU tarda minutos y no entra en memoria
        ("bench_repeats=0", "bench_repeats"),
        ("bench_warmup=-1", "bench_warmup"),
        ("device=gpu", "auto"),  # el mensaje nombra los valores válidos
    ],
)
def test_rejects_invalid_values(pair, named):
    with pytest.raises(ValueError) as error:
        Config.with_overrides([pair])
    assert named in str(error.value)
