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


@pytest.mark.parametrize("raw", ["true", "sí", "si", "Sí", "yes", "Yes", "1"])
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


# --- Etapa 3: las perillas de la evolución y de la carrera ---


def test_stage3_defaults():
    cfg = Config()
    assert cfg.population == 200  # como los 200 autos
    assert cfg.elite == 10
    assert cfg.tournament_size == 3
    assert cfg.mutation_rate == 0.1
    assert cfg.mutation_strength == 0.01  # 30 veces menos que en los autos (ver config.py)
    assert cfg.fitness_size == 1000
    assert cfg.race_seconds == 20.0
    assert cfg.check_every == 1.0
    assert cfg.race_sizes == "8,32,128,512"
    assert cfg.race_hidden_sizes() == (8, 32, 128, 512)


def test_race_sizes_accepts_spaces():
    cfg = Config.with_overrides(["race_sizes= 16, 64 "])
    assert cfg.race_hidden_sizes() == (16, 64)


@pytest.mark.parametrize(
    "pair, named",
    [
        ("population=1", "population"),  # con una sola red no hay a quién cruzar
        ("elite=200", "population"),  # si pasan todos intactos, no nace ningún hijo
        ("elite=-1", "elite"),
        ("tournament_size=0", "tournament_size"),
        ("mutation_rate=1.5", "mutation_rate"),
        ("mutation_rate=-0.1", "mutation_rate"),
        ("mutation_strength=-1", "mutation_strength"),
        ("fitness_size=0", "fitness_size"),
        ("race_seconds=0", "race_seconds"),
        ("check_every=0", "check_every"),
        ("race_sizes=", "race_sizes"),
        ("race_sizes=8,muchas", "race_sizes"),
        ("race_sizes=8,0", "race_sizes"),
    ],
)
def test_rejects_invalid_stage3_values(pair, named):
    with pytest.raises(ValueError) as error:
        Config.with_overrides([pair])
    assert named in str(error.value)


def test_population_that_does_not_fit_the_gpu_is_refused():
    # 200 redes de 1024 neuronas no entran en los 6 GB: mejor frenar antes que a mitad de carrera.
    with pytest.raises(ValueError, match="memoria") as error:
        Config.with_overrides(["race_sizes=8,1024"])
    assert "population" in str(error.value)
    # Con menos redes, la misma red grande sí entra.
    assert Config.with_overrides(["race_sizes=1024", "population=100"]).race_hidden_sizes() == (
        1024,
    )


def test_stage4_defaults():
    cfg = Config()
    assert cfg.center_drawing is True
    assert cfg.pen_ratio == 0.15


def test_center_drawing_can_be_turned_off():
    assert Config.with_overrides(["center_drawing=no"]).center_drawing is False


@pytest.mark.parametrize("raw", ["0.01", "0.6", "-0.1"])
def test_rejects_pen_ratio_out_of_range(raw):
    with pytest.raises(ValueError, match="pen_ratio"):
        Config.with_overrides([f"pen_ratio={raw}"])


def test_stage5_exam_size():
    # 10 de cada número: 100 dibujos, unos 10 minutos.
    assert Config().exam_per_digit == 10
    assert Config.with_overrides(["exam_per_digit=1"]).exam_per_digit == 1


@pytest.mark.parametrize("raw", ["0", "51", "-3"])
def test_rejects_exam_size_out_of_range(raw):
    with pytest.raises(ValueError, match="exam_per_digit"):
        Config.with_overrides([f"exam_per_digit={raw}"])
