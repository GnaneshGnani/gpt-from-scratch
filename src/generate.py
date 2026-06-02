import argparse
import json
from pathlib import Path

import torch
import tqdm

from checkpoint import load_checkpoint
from config import load_config, model_config, project_path
from model.gpt import GPT
from tokenizer.bpe import ByteLevelBPETokenizer


def parse_args():
    parser = argparse.ArgumentParser(description = "Generate text from a trained GPT checkpoint.")
    parser.add_argument("--checkpoint", type = str, required = True, help = "Path to checkpoint .pt file.")
    parser.add_argument("--config", type = str, default = None, help = "Optional config path. Defaults to config saved in checkpoint.")
    parser.add_argument("--tokenizer", type = str, default = None, help = "Tokenizer JSON path.")
    parser.add_argument("--prompt", type = str, default = "Once upon a time", help = "Prompt text.")
    parser.add_argument("--max-new-tokens", type = int, default = 128)
    parser.add_argument("--temperature", type = float, default = 0.8)
    parser.add_argument("--top-k", type = int, default = 50)
    parser.add_argument("--seed", type = int, default = 1337)
    parser.add_argument("--device", type = str, default = None, help = "cuda, cuda:0, or cpu.")
    parser.add_argument("--output-dir", type = str, default = None, help = "Directory for generated text and generation config.")
    return parser.parse_args()


def default_output_dir(checkpoint_path):
    checkpoint_path = Path(checkpoint_path)
    if checkpoint_path.parent.name == "checkpoints":
        return checkpoint_path.parent.parent / "generations"
    return project_path("artifacts/generations")


def generate_with_progress(model, idx, max_new_tokens, temperature, top_k):
    for _ in tqdm.tqdm(range(max_new_tokens), desc = "Generating", unit = "tok"):
        idx_cond = idx[:, -model.block_size:]
        logits, _ = model(idx_cond)
        logits = logits[:, -1, :]
        if temperature <= 0:
            next_id = torch.argmax(logits, dim = -1, keepdim = True)
        else:
            logits = logits / temperature
            if top_k is not None and top_k > 0:
                top_values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < top_values[:, [-1]]] = -float("inf")
            probs = torch.softmax(logits, dim = -1)
            next_id = torch.multinomial(probs, num_samples = 1)
        idx = torch.cat((idx, next_id), dim = 1)
    return idx


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    checkpoint = load_checkpoint(torch, args.checkpoint, map_location = "cpu")
    config = load_config(args.config) if args.config is not None else checkpoint["config"]
    training = config["training"]
    mconfig = model_config(config)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer_path = project_path(args.tokenizer or training["tokenizer_path"])
    tokenizer = ByteLevelBPETokenizer.from_file(tokenizer_path)

    model = GPT(mconfig).to(device)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()

    ids = tokenizer.encode(args.prompt, add_special_tokens = True)
    idx = torch.tensor([ids], dtype = torch.long, device = device)
    with torch.no_grad():
        out = generate_with_progress(
            model,
            idx,
            args.max_new_tokens,
            args.temperature,
            args.top_k,
        )

    text = tokenizer.decode(out[0].tolist(), skip_special_tokens = True)
    output_dir = Path(args.output_dir) if args.output_dir else default_output_dir(args.checkpoint)
    output_dir.mkdir(parents = True, exist_ok = True)

    generation_config = {
        "checkpoint": str(args.checkpoint),
        "tokenizer": str(tokenizer_path),
        "prompt": args.prompt,
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "seed": args.seed,
        "step": int(checkpoint.get("step", 0)),
    }
    (output_dir / "generation_config.json").write_text(
        json.dumps(generation_config, indent = 2),
        encoding = "utf-8",
    )
    (output_dir / "generated.txt").write_text(text, encoding = "utf-8")
    generations_md = [
        "# Generation",
        "",
        "## Prompt",
        "",
        args.prompt,
        "",
        "## Output",
        "",
        text,
        "",
    ]
    (output_dir / "generations.md").write_text("\n".join(generations_md), encoding = "utf-8")

    print(text)
    print("Wrote %s" % output_dir)


if __name__ == "__main__":
    main()
