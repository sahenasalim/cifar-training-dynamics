import pytest

from trainkit.config import Config, load_config, parse_overrides, save_config


def write_yaml(tmp_path, text: str):
    path = tmp_path / "config.yaml"
    path.write_text(text)
    return path


def test_defaults():
    cfg = load_config()
    assert cfg == Config()
    assert cfg.optim.lr == 0.1
    assert cfg.data.batch_size == 128


def test_yaml_overrides_defaults_and_keeps_the_rest(tmp_path):
    path = write_yaml(tmp_path, "optim:\n  lr: 0.05\n")
    cfg = load_config([path])
    assert cfg.optim.lr == 0.05
    assert cfg.optim.momentum == 0.9  # untouched sibling keeps its default


def test_later_files_override_earlier_ones(tmp_path):
    first = tmp_path / "first.yaml"
    second = tmp_path / "second.yaml"
    first.write_text("optim:\n  lr: 0.05\n  momentum: 0.8\n")
    second.write_text("optim:\n  lr: 0.01\n")
    cfg = load_config([first, second])
    assert cfg.optim.lr == 0.01  # from the second file
    assert cfg.optim.momentum == 0.8  # kept from the first file (deep merge)


def test_command_line_overrides_win(tmp_path):
    path = write_yaml(tmp_path, "optim:\n  lr: 0.05\n")
    cfg = load_config([path], ["optim.lr=0.01", "train.epochs=2"])
    assert cfg.optim.lr == 0.01
    assert cfg.train.epochs == 2


def test_parse_overrides_types():
    parsed = parse_overrides(["optim.lr=0.05", "train.epochs=2", "name=run_a", "data.root=null"])
    assert parsed == {
        "optim": {"lr": 0.05},
        "train": {"epochs": 2},
        "name": "run_a",
        "data": {"root": None},
    }


def test_scientific_notation_becomes_float(tmp_path):
    # PyYAML reads 1e-3 (no dot) as a string; the loader must convert it.
    path = write_yaml(tmp_path, "optim:\n  lr: 1e-3\n")
    cfg = load_config([path])
    assert isinstance(cfg.optim.lr, float)
    assert cfg.optim.lr == 0.001


@pytest.mark.parametrize(
    ("override", "reported"),
    [
        ("optim.lrr=0.05", "optim.lrr"),  # typo in a setting: full path is reported
        ("trian.epochs=2", "trian"),  # typo in a section name: the section is reported
        ("seeed=1", "seeed"),  # typo at the top level
    ],
)
def test_unknown_keys_raise(override, reported):
    with pytest.raises(KeyError, match=reported):
        load_config(overrides=[override])


def test_override_without_equals_raises():
    with pytest.raises(ValueError):
        parse_overrides(["optim.lr"])


def test_empty_yaml_file_is_fine(tmp_path):
    path = write_yaml(tmp_path, "")
    assert load_config([path]) == Config()


def test_save_then_load_round_trip(tmp_path):
    cfg = load_config(overrides=["optim.lr=0.01", "seed=3", "name=round_trip"])
    path = tmp_path / "saved.yaml"
    save_config(cfg, path)
    assert load_config([path]) == cfg
