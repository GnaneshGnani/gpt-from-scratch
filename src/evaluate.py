import argparse
import contextlib
import json
import math
from pathlib import Path

import torch
import tqdm

from checkpoint import load_checkpoint
from config import load_config, model_config, project_path
from data_tokens import get_batch, load_token_memmap
from model.gpt import GPT


def parse_args():
    parser = argparse.ArgumentParser(description = "Evaluate validation loss and perplexity for a checkpoint.")
    parser.add_argument("--checkpoint", type = str, required = True, help = "Path to checkpoint .pt file.")
    parser.add_argument("--config", type = str, default = None, help = "Optional config path. Defaults to config saved in checkpoint.")
    parser.add_argument("--val-tokens", type = str, default = None, help = "Override validation token .bin path.")
    parser.add_argument("--batch-size", type = int, default = None, help = "Override eval batch size.")
    parser.add_argument("--num-batches", type = int, default = None, help = "Number of validation batches.")
    parser.add_argument("--device", type = str, default = None, help = "cuda, cuda:0, or cpu.")
    parser.add_argument("--output", type = str, default = None, help = "Output JSON path.")
    return parser.parse_args()


def autocast_context(device, dtype_name):
    if not str(device).startswith("cuda") or dtype_name == "float32":
        return contextlib.nullcontext()
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return torch.autocast(device_type = "cuda", dtype = dtype_map.get(dtype_name, torch.bfloat16))


def evaluate(model, val_tokens, batch_size, block_size, num_batches, device, dtype_name):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in tqdm.tqdm(range(num_batches), desc = "Evaluating", unit = "batch"):
            x, y = get_batch(val_tokens, batch_size, block_size, device)
            with autocast_context(device, dtype_name):
                _, loss = model(x, y)
            losses.append(float(loss.item()))
    mean_loss = sum(losses) / max(1, len(losses))
    perplexity = math.exp(mean_loss) if mean_loss < 700 else float("inf")
    return mean_loss, perplexity


def default_output_path(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.parent.name == "checkpoints":
        return checkpoint_path.parent.parent / "eval" / ("eval_%s.json" % checkpoint_path.stem)
    return project_path("artifacts/evaluations/eval_%s.json" % checkpoint_path.stem)


def main():
    args = parse_args()
    checkpoint = load_checkpoint(torch, args.checkpoint, map_location = "cpu")
    config = load_config(args.config) if args.config is not None else checkpoint["config"]
    training = config["training"]
    mconfig = model_config(config)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    val_tokens_path = args.val_tokens or training["val_tokens_path"]
    val_tokens = load_token_memmap(project_path(val_tokens_path), mconfig.vocab_size)

    model = GPT(mconfig).to(device)
    model.load_state_dict(checkpoint["model_state"])

    batch_size = args.batch_size or int(training["batch_size"])
    num_batches = args.num_batches or int(training["eval_iters"])
    mean_loss, perplexity = evaluate(
        model,
        val_tokens,
        batch_size,
        int(config["model"]["block_size"]),
        num_batches,
        device,
        training.get("dtype", "bfloat16"),
    )

    result = {
        "checkpoint": str(args.checkpoint),
        "step": int(checkpoint.get("step", 0)),
        "validation_loss": mean_loss,
        "validation_perplexity": perplexity,
        "num_batches": num_batches,
        "batch_size": batch_size,
    }

    output_path = Path(args.output) if args.output else default_output_path(args.checkpoint)
    output_path.parent.mkdir(parents = True, exist_ok = True)
    output_path.write_text(json.dumps(result, indent = 2), encoding = "utf-8")
    print(json.dumps(result, indent = 2))
    print("Wrote %s" % output_path)


if __name__ == "__main__":
    main()
