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


# --- Etapa 2: las perillas de entrenamiento ---


def test_stage2_defaults():
    cfg = Config()
    assert cfg.model == "mlp"
    assert cfg.hidden_size == 128
    assert (cfg.conv1_channels, cfg.conv2_channels) == (8, 16)
    assert cfg.epochs == 10
    assert cfg.batch_size == 128
    assert cfg.lr == 0.001
    assert cfg.use_amp is True
    assert cfg.augment is False
    assert cfg.max_shift == 2
    assert cfg.max_rotation == 10.0
    assert cfg.val_size == 5000
    assert cfg.train_limit == 0
    assert cfg.test_shift == 3


@pytest.mark.parametrize("raw", ["false", "False", "no", "NO", "0"])
def test_bool_knob_parses_false(raw):
    # bool("false") da True en Python: sin cuidado, "apagar fp16" lo dejaría prendido.
    assert Config.with_overrides([f"use_amp={raw}"]).use_amp is False


@pytest.mark.parametrize("raw", ["true", "sí", "si", "Sí", "1"])
def test_bool_knob_parses_true(raw):
    assert Config.with_overrides([f"augment={raw}"]).augment is True


def test_bool_knob_rejects_garbage():
    with pytest.raises(ValueError, match="sí o no"):
        Config.with_overrides(["use_amp=talvez"])


@pytest.mark.parametrize(
    "pair, named",
    [
        ("model=rnn", "cnn"),  # el mensaje nombra las redes que hay
        ("epochs=0", "epochs"),
        ("batch_size=0", "batch_size"),
        ("hidden_size=0", "hidden_size"),
        ("conv1_channels=0", "conv1_channels"),
        ("conv2_channels=0", "conv2_channels"),
        ("lr=0", "lr"),
        ("val_size=0", "val_size"),
        ("train_limit=-1", "train_limit"),
        ("test_shift=7", "test_shift"),  # más de 6, el número se sale de la imagen
        ("max_shift=7", "max_shift"),
        ("max_rotation=46", "max_rotation"),
    ],
)
def test_rejects_invalid_stage2_values(pair, named):
    with pytest.raises(ValueError) as error:
        Config.with_overrides([pair])
    assert named in str(error.value)
    assert "no existe" not in str(error.value)  # la perilla existe: falla por el valor
