import json

from train import main


def test_train_script_end_to_end(tmp_path):
    summary = main(
        [
            "--config",
            "configs/base.yaml",
            "data.dataset=synthetic",
            "data.num_workers=0",
            "model.width=8",
            "train.epochs=1",
            "train.device=cpu",
            f"out_dir={tmp_path}",
            "name=smoke",
        ]
    )
    run_dir = tmp_path / "smoke" / "seed0"
    assert json.loads((run_dir / "summary.json").read_text()) == summary
    assert "optim:" in (run_dir / "config.yaml").read_text()
