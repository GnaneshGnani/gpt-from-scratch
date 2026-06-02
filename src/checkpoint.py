import json
from pathlib import Path


def unwrap_model(model):
    return model.module if hasattr(model, "module") else model


def checkpoint_payload(model, optimizer, step, config, history, best_val_loss = None):
    payload = {
        "model_state": unwrap_model(model).state_dict(),
        "step": step,
        "config": config,
        "history": history,
        "best_val_loss": best_val_loss,
    }
    if optimizer is not None:
        payload["optimizer_state"] = optimizer.state_dict()
    return payload


def save_checkpoint(torch, path, model, optimizer, step, config, history, best_val_loss = None):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(
        checkpoint_payload(model, optimizer, step, config, history, best_val_loss),
        path,
    )
    latest_path = path.parent / "latest.pt"
    if latest_path != path:
        if latest_path.exists():
            latest_path.unlink()
        latest_path.hardlink_to(path)
    return path


def load_checkpoint(torch, path, map_location = "cpu"):
    return torch.load(path, map_location = map_location)


def save_history(history, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(history, indent = 2), encoding = "utf-8")


def append_jsonl(record, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("a", encoding = "utf-8") as handle:
        handle.write(json.dumps(record, sort_keys = True) + "\n")


def prune_checkpoints(checkpoint_dir, keep_last):
    if keep_last is None or keep_last <= 0:
        return
    checkpoint_dir = Path(checkpoint_dir)
    checkpoints = sorted(checkpoint_dir.glob("ckpt_step_*.pt"))
    removable = checkpoints[:-keep_last]
    for path in removable:
        path.unlink()
