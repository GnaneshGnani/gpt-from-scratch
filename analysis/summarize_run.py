import argparse
import json
from pathlib import Path


def read_json(path, default = None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding = "utf-8"))


def latest_eval(run_dir):
    eval_dir = run_dir / "eval"
    if not eval_dir.exists():
        return None
    eval_files = sorted(eval_dir.glob("*.json"))
    if not eval_files:
        return None
    return read_json(eval_files[-1])


def infer_parallelism(config, throughput, existing_summary):
    if throughput.get("parallelism") is not None:
        return throughput.get("parallelism")
    if existing_summary.get("parallelism") is not None:
        return existing_summary.get("parallelism")
    if bool(config.get("fsdp", {}).get("enabled", False)):
        return "fsdp"
    if config.get("pipeline") is not None:
        return "pipeline"
    return "ddp"


def model_parameter_count(model, parallelism):
    if not model:
        return None
    vocab_size = int(model["vocab_size"])
    block_size = int(model["block_size"])
    n_layer = int(model["n_layer"])
    n_embd = int(model["n_embd"])

    token_embedding = vocab_size * n_embd
    position_embedding_type = model.get("position_embedding_type", "learned")
    position_embedding = block_size * n_embd if position_embedding_type == "learned" else 0
    attention = (3 * n_embd * n_embd + 3 * n_embd) + (n_embd * n_embd + n_embd)
    mlp = (n_embd * 4 * n_embd + 4 * n_embd) + (4 * n_embd * n_embd + n_embd)
    layer_norms = 4 * n_embd
    final_layer_norm = 2 * n_embd
    tied_count = token_embedding + position_embedding + n_layer * (attention + mlp + layer_norms) + final_layer_norm
    if parallelism == "pipeline":
        return tied_count + token_embedding
    return tied_count


def summarize_run(run_dir, output_json = None, output_md = None):
    run_dir = Path(run_dir)
    existing_summary = read_json(run_dir / "run_summary.json", default = {})
    config = read_json(run_dir / "config.json", default = {})
    history = read_json(run_dir / "history.json", default = [])
    throughput = read_json(run_dir / "throughput.json", default = {})
    gpu_memory = read_json(run_dir / "gpu_memory.json", default = {})
    eval_result = latest_eval(run_dir)
    final_record = history[-1] if history else {}
    tokens_trained_total = throughput.get("tokens_trained_total")
    if tokens_trained_total is None and throughput.get("final_step") is not None:
        tokens_trained_total = int(throughput["final_step"]) * int(throughput.get("tokens_per_step", 0))
    if tokens_trained_total is None:
        tokens_trained_total = final_record.get("tokens_trained")
    wall_clock_seconds = throughput.get("wall_clock_seconds")

    checkpoint = run_dir / "checkpoints" / "best.pt"
    if not checkpoint.exists():
        checkpoint = run_dir / "checkpoints" / "final.pt"

    parallelism = infer_parallelism(config, throughput, existing_summary)
    model = config.get("model", {})
    model_parameters = (
        existing_summary.get("model_parameters")
        or throughput.get("model_parameters")
        or model_parameter_count(model, parallelism)
    )
    summary = {
        "run_dir": str(run_dir),
        "dataset": "HuggingFaceFW/fineweb-edu/sample-10BT",
        "model": model,
        "training": config.get("training", {}),
        "model_parameters": model_parameters,
        "tokens_trained": tokens_trained_total,
        "tokens_trained_this_run": throughput.get("tokens_trained_this_run"),
        "tokens_per_second": throughput.get("tokens_per_second", final_record.get("tokens_per_second")),
        "world_size": throughput.get("world_size", existing_summary.get("world_size")),
        "parallelism": parallelism,
        "wall_clock_hours": wall_clock_seconds / 3600.0 if wall_clock_seconds is not None else existing_summary.get("wall_clock_hours"),
        "validation_loss": final_record.get("val_loss"),
        "validation_perplexity": final_record.get("perplexity"),
        "estimated_mfu": final_record.get("estimated_mfu", existing_summary.get("estimated_mfu")),
        "estimated_flops_per_second": final_record.get(
            "estimated_flops_per_second",
            existing_summary.get("estimated_flops_per_second"),
        ),
        "eval": eval_result,
        "gpu_memory": gpu_memory,
        "checkpoint": str(checkpoint),
    }

    if output_json is None:
        output_json = run_dir / "run_summary.json"
    output_json = Path(output_json)
    output_json.parent.mkdir(parents = True, exist_ok = True)
    output_json.write_text(json.dumps(summary, indent = 2, sort_keys = True), encoding = "utf-8")

    if output_md is None:
        output_md = run_dir / "run_summary.md"
    output_md = Path(output_md)
    output_md.parent.mkdir(parents = True, exist_ok = True)
    output_md.write_text(render_markdown(summary), encoding = "utf-8")

    return summary


def render_markdown(summary):
    lines = [
        "# GPT Run Summary",
        "",
        "| Field | Value |",
        "| --- | --- |",
        "| Run directory | `%s` |" % summary["run_dir"],
        "| Checkpoint | `%s` |" % summary["checkpoint"],
        "| Tokens trained | `%s` |" % summary.get("tokens_trained"),
        "| Tokens/sec | `%s` |" % summary.get("tokens_per_second"),
        "| World size | `%s` |" % summary.get("world_size"),
        "| Parallelism | `%s` |" % summary.get("parallelism"),
        "| Model parameters | `%s` |" % summary.get("model_parameters"),
        "| Estimated MFU | `%s` |" % summary.get("estimated_mfu"),
        "| Wall-clock hours | `%s` |" % summary.get("wall_clock_hours"),
        "| Validation loss | `%s` |" % summary.get("validation_loss"),
        "| Validation perplexity | `%s` |" % summary.get("validation_perplexity"),
        "",
        "## Model",
        "",
        "```json",
        json.dumps(summary.get("model", {}), indent = 2, sort_keys = True),
        "```",
        "",
        "## GPU Memory",
        "",
        "```json",
        json.dumps(summary.get("gpu_memory", {}), indent = 2, sort_keys = True),
        "```",
        "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description = "Summarize a GPT training run.")
    parser.add_argument("--run-dir", type = str, required = True, help = "Run directory under artifacts/runs or artifacts/ablations.")
    parser.add_argument("--output-json", type = str, default = None, help = "Optional output JSON path.")
    parser.add_argument("--output-md", type = str, default = None, help = "Optional output markdown path.")
    args = parser.parse_args()

    summary = summarize_run(
        args.run_dir,
        output_json = args.output_json,
        output_md = args.output_md,
    )
    print(json.dumps(summary, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()
