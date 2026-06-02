import torch

from checkpoint import load_checkpoint, save_checkpoint
from config import namespace_from_dict
from model.gpt import GPT


def test_checkpoint_round_trip(tmp_path):
    config = {
        "model": {
            "vocab_size": 64,
            "block_size": 16,
            "n_layer": 1,
            "n_head": 2,
            "n_embd": 16,
            "dropout": 0.0,
        }
    }
    model = GPT(namespace_from_dict(config["model"]))
    optimizer = torch.optim.AdamW(model.parameters(), lr = 0.001)
    path = tmp_path / "checkpoint.pt"

    save_checkpoint(torch, path, model, optimizer, 3, config, [{"step": 3}], best_val_loss = 1.2)
    loaded = load_checkpoint(torch, path)

    assert loaded["step"] == 3
    assert loaded["best_val_loss"] == 1.2
    assert "model_state" in loaded
    assert (tmp_path / "latest.pt").exists()
