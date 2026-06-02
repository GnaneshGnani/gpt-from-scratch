import argparse
import json
from pathlib import Path


DEFAULT_RUNS = [
    ("baseline", "artifacts/runs/baseline_bpe"),
    ("sdpa", "artifacts/ablations/sdpa"),
    ("small", "artifacts/ablations/small"),
    ("short_context", "artifacts/ablations/short_context"),
    ("no_dropout", "artifacts/ablations/no_dropout"),
    ("sdpa_no_dropout", "artifacts/ablations/sdpa_no_dropout"),
    ("rope", "artifacts/ablations/rope"),
    ("rope_no_dropout", "artifacts/ablations/rope_no_dropout"),
    ("quality_filtered_small", "artifacts/ablations/quality_filtered_small"),
    ("training_50m", "artifacts/ablations/training_50m"),
    ("attention_manual_small", "artifacts/ablations/attention_manual_small"),
    ("attention_sdpa_small", "artifacts/ablations/attention_sdpa_small"),
    ("attention_flash_small", "artifacts/ablations/attention_flash_small"),
    ("fine_tune_sft", "artifacts/finetunes/text_sft"),
    ("scale_tiny_100m", "artifacts/scale_runs/tiny_100m_8xa5000"),
    ("scale_small_100m", "artifacts/scale_runs/small_100m_8xa5000"),
    ("scale_medium_100m", "artifacts/scale_runs/medium_100m_8xa5000"),
    ("ddp_medium_400", "artifacts/systems/ddp_a6000_medium_400"),
    ("fsdp_medium", "artifacts/systems/fsdp_a6000_medium"),
    ("fsdp_medium_400", "artifacts/systems/fsdp_a6000_medium_400"),
    ("ddp_300m", "artifacts/systems/ddp_300m_a6000"),
    ("tensor_parallel_small", "artifacts/systems/tp_a5000_small_corrected"),
    ("tensor_parallel_medium", "artifacts/systems/tp_a6000_medium_corrected"),
    ("pipeline_parallel_medium_400", "artifacts/systems/pp_a6000_medium_400_corrected"),
    ("fsdp_05b_a6000_long", "artifacts/systems/fsdp_05b_a6000_long"),
    ("fsdp_05b_block1024", "artifacts/systems/fsdp_05b_a5000_block1024"),
    ("fsdp_05b_block2048", "artifacts/systems/fsdp_05b_a5000_block2048"),
    ("tensor_parallel_05b_200", "artifacts/systems/tp_05b_a6000_200"),
    ("pipeline_parallel_05b_200", "artifacts/systems/pp_05b_a6000_200"),
    ("tensor_parallel_05b_l40s_200", "artifacts/systems/tp_05b_l40s_200"),
    ("pipeline_parallel_05b_l40s_200", "artifacts/systems/pp_05b_l40s_200"),
    ("fsdp_1b_smoke", "artifacts/systems/fsdp_1b_scavenger_smoke"),
]


PROJECT_DIR = Path(__file__).resolve().parent.parent


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def read_json(path, default = None):
    path = Path(path)
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding = "utf-8"))


def read_text(path, default = ""):
    path = Path(path)
    if not path.exists():
        return default
    return path.read_text(encoding = "utf-8")


def model_parameter_count(model, parallelism = None):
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
    block_params = attention + mlp + layer_norms
    final_layer_norm = 2 * n_embd
    tied_count = token_embedding + position_embedding + n_layer * block_params + final_layer_norm
    if parallelism == "pipeline":
        return tied_count + token_embedding
    return tied_count


def as_float(value):
    if value is None:
        return None
    return float(value)


def first_not_none(*values):
    for value in values:
        if value is not None:
            return value
    return None


def metric_sort_key(row):
    value = row.get("validation_loss")
    if value is None:
        return float("inf")
    return value


def format_int(value):
    if value is None:
        return ""
    return str(int(value))


def format_float(value, digits = 4):
    if value is None:
        return ""
    return ("%%0.%df" % digits) % float(value)


def format_string(value):
    if value is None:
        return ""
    return str(value)


def max_gpu_memory_gb(gpu_memory):
    if isinstance(gpu_memory, list):
        values = [
            float(item.get("max_allocated_bytes", 0))
            for item in gpu_memory
            if isinstance(item, dict)
        ]
        return max(values, default = 0.0) / (1024 ** 3)
    if isinstance(gpu_memory, dict):
        return float(gpu_memory.get("max_allocated_bytes", 0)) / (1024 ** 3)
    return 0.0


def infer_parallelism(name, config, throughput, summary):
    if throughput.get("parallelism") is not None:
        return throughput.get("parallelism")
    if bool(config.get("fsdp", {}).get("enabled", False)):
        return "fsdp"
    if config.get("pipeline") is not None:
        return "pipeline"
    if name.startswith("tensor_parallel"):
        return "tensor"
    return summary.get("parallelism", "ddp")


def parse_run(value):
    if "=" not in value:
        raise ValueError("Run must be name=path, got %s" % value)
    name, path = value.split("=", 1)
    return name, path


def collect_run(name, run_dir):
    run_dir = project_path(run_dir)
    summary = read_json(run_dir / "run_summary.json")
    if summary is None:
        return None

    config = read_json(run_dir / "config.json", default = {})
    history = read_json(run_dir / "history.json", default = [])
    throughput = read_json(run_dir / "throughput.json", default = {})
    final_record = history[-1] if history else {}
    model = summary.get("model") or config.get("model", {})
    training = summary.get("training") or config.get("training", {})
    if not model and not history:
        return None
    eval_result = summary.get("eval") or {}
    gpu_memory = summary.get("gpu_memory") or read_json(run_dir / "gpu_memory.json", default = {})
    generation_path = run_dir / "generations" / "generated.txt"
    generated = read_text(generation_path)
    max_memory_gb = max_gpu_memory_gb(gpu_memory)
    validation_loss = first_not_none(
        eval_result.get("validation_loss"),
        final_record.get("val_loss"),
        summary.get("validation_loss"),
    )
    validation_perplexity = first_not_none(
        eval_result.get("validation_perplexity"),
        final_record.get("perplexity"),
        summary.get("validation_perplexity"),
    )
    tokens_trained = first_not_none(
        summary.get("tokens_trained_total"),
        summary.get("tokens_trained"),
        throughput.get("tokens_trained_total"),
        throughput.get("tokens_trained_this_run"),
        final_record.get("tokens_trained"),
    )
    tokens_per_second = first_not_none(
        summary.get("tokens_per_second"),
        throughput.get("tokens_per_second"),
        final_record.get("tokens_per_second"),
    )
    world_size = first_not_none(
        throughput.get("world_size"),
        summary.get("world_size"),
        final_record.get("world_size"),
    )
    wall_clock_hours = first_not_none(
        summary.get("wall_clock_hours"),
        throughput.get("wall_clock_seconds", None) / 3600.0 if throughput.get("wall_clock_seconds") is not None else None,
    )

    parallelism = infer_parallelism(name, config, throughput, summary)
    parameter_count = summary.get("model_parameters")
    if parameter_count is None and model:
        parameter_count = model_parameter_count(model, parallelism)
    return {
        "name": name,
        "run_dir": str(run_dir.relative_to(PROJECT_DIR)),
        "parameter_count": parameter_count,
        "vocab_size": model.get("vocab_size"),
        "block_size": model.get("block_size"),
        "n_layer": model.get("n_layer"),
        "n_head": model.get("n_head"),
        "n_embd": model.get("n_embd"),
        "dropout": model.get("dropout"),
        "position_embedding_type": model.get("position_embedding_type", "learned"),
        "attention_backend": model.get("attention_backend", "manual"),
        "parallelism": parallelism,
        "world_size": world_size,
        "max_steps": training.get("max_steps"),
        "tokens_trained": tokens_trained,
        "tokens_per_second": tokens_per_second,
        "estimated_mfu": summary.get("estimated_mfu", final_record.get("estimated_mfu")),
        "wall_clock_hours": wall_clock_hours,
        "validation_loss": as_float(validation_loss),
        "validation_perplexity": as_float(validation_perplexity),
        "max_gpu_memory_gb": max_memory_gb,
        "checkpoint": summary.get("checkpoint"),
        "generation_path": str(generation_path.relative_to(PROJECT_DIR)) if generation_path.exists() else None,
        "generation_preview": generated[:400].replace("\n", " "),
    }


def write_json(path, payload):
    path = project_path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(payload, indent = 2, sort_keys = True), encoding = "utf-8")


def render_markdown(rows):
    sorted_rows = sorted(rows, key = metric_sort_key)
    best = sorted_rows[0] if sorted_rows else None
    lines = [
        "# GPT Ablation Report",
        "",
        "## Results",
        "",
        "| Run | Params | Parallel | World | Pos | Attention | Ctx | Layers | Heads | Embd | Dropout | Steps | Tokens | Val Loss | Val PPL | Tok/s | MFU | Max GPU GB |",
        "| --- | ---: | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]

    for row in sorted_rows:
        lines.append(
            "| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                row["name"],
                format_int(row["parameter_count"]),
                format_string(row["parallelism"]),
                format_int(row["world_size"]),
                format_string(row["position_embedding_type"]),
                format_string(row["attention_backend"]),
                format_int(row["block_size"]),
                format_int(row["n_layer"]),
                format_int(row["n_head"]),
                format_int(row["n_embd"]),
                format_float(row["dropout"], digits = 2),
                format_int(row["max_steps"]),
                format_int(row["tokens_trained"]),
                format_float(row["validation_loss"], digits = 4),
                format_float(row["validation_perplexity"], digits = 2),
                format_int(row["tokens_per_second"]),
                format_float(row["estimated_mfu"], digits = 3),
                format_float(row["max_gpu_memory_gb"], digits = 2),
            )
        )

    if best is not None and best.get("validation_loss") is not None:
        lines.extend([
            "",
            "## Best Run",
            "",
            "Best validation loss: `%s` with `%0.4f` loss and `%0.2f` perplexity." % (
                best["name"],
                best["validation_loss"],
                best["validation_perplexity"],
            ),
        ])

    lines.extend([
        "",
        "## Generations",
        "",
    ])

    for row in sorted_rows:
        lines.extend([
            "### %s" % row["name"],
            "",
            "- Generation file: `%s`" % row["generation_path"],
            "- Preview: %s" % row["generation_preview"],
            "",
        ])

    return "\n".join(lines)


def write_markdown(path, rows):
    path = project_path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(render_markdown(rows), encoding = "utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description = "Compare GPT ablation runs.")
    parser.add_argument("--run", action = "append", default = [], help = "Run as name=run_dir. Defaults to the current GPT ablation set.")
    parser.add_argument("--output-json", type = str, default = "artifacts/ablation_report.json")
    parser.add_argument("--output-md", type = str, default = "reports/gpt_ablation_report.md")
    return parser.parse_args()


def main():
    args = parse_args()
    runs = [parse_run(value) for value in args.run] if args.run else DEFAULT_RUNS
    rows = []
    for name, run_dir in runs:
        row = collect_run(name, run_dir)
        if row is not None:
            rows.append(row)

    write_json(args.output_json, rows)
    write_markdown(args.output_md, rows)
    print(json.dumps(rows, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()
