import os

from linear_training import train_linear


def test_train_linear_cpu():
    os.environ.setdefault("WANDB_MODE", "disabled")
    result = train_linear(steps=64, device="cpu")
    assert result["device"] == "cpu"
    assert result["loss"] < 0.2
    assert "wandb_run_id" in result
