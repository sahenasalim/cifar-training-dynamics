import torch

from trainkit.checkpoint import load_checkpoint, save_checkpoint


def test_round_trip(tmp_path):
    model = torch.nn.Linear(3, 2)
    state = {"model": model.state_dict(), "epoch": 4, "config": {"optim": {"lr": 0.1}}}
    save_checkpoint(tmp_path / "last.pt", state)
    loaded = load_checkpoint(tmp_path / "last.pt")
    assert loaded["epoch"] == 4 and loaded["config"] == {"optim": {"lr": 0.1}}
    assert torch.equal(loaded["model"]["weight"], model.weight)


def test_no_temporary_file_is_left_behind(tmp_path):
    save_checkpoint(tmp_path / "last.pt", {"epoch": 1})
    assert [p.name for p in tmp_path.iterdir()] == ["last.pt"]


def test_saving_again_replaces_the_checkpoint(tmp_path):
    save_checkpoint(tmp_path / "last.pt", {"epoch": 1})
    save_checkpoint(tmp_path / "last.pt", {"epoch": 2})
    assert load_checkpoint(tmp_path / "last.pt")["epoch"] == 2
