import argparse
import contextlib
import json
import math
import os
import time
from datetime import datetime

import numpy as np
import torch
import tqdm
from torch.distributed import destroy_process_group, init_process_group
from torch.nn.parallel import DistributedDataParallel as DDP

from checkpoint import append_jsonl, load_checkpoint, prune_checkpoints, save_checkpoint, save_history
from config import env_int, load_config, model_config, project_path, save_config
from data_tokens import get_batch, load_token_memmap
from model.gpt import GPT
from plots import save_training_plots
from systems_metrics import estimate_mfu


def write_json(path, payload):
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(payload, indent = 2, sort_keys = True), encoding = "utf-8")


def count_parameters(model):
    module = model.module if hasattr(model, "module") else model
    return sum(param.numel() for param in module.parameters())


def gpu_memory_report(device):
    if not str(device).startswith("cuda"):
        return {}
    return {
        "device": str(device),
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "max_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def parse_args():
    parser = argparse.ArgumentParser(description = "Train a GPT language model.")
    parser.add_argument("--config", type = str, default = "configs/gpt_tiny.json", help = "Path to JSON/YAML training config.")
    parser.add_argument("--resume", type = str, default = None, help = "Optional checkpoint to resume from.")
    parser.add_argument("--init-from", type = str, default = None, help = "Optional checkpoint for model-only initialization.")
    parser.add_argument("--init-strict", action = "store_true", help = "Require exact model key match when using --init-from.")
    parser.add_argument("--no-auto-resume", action = "store_true", help = "Disable automatic resume from run_dir/checkpoints/latest.pt.")
    parser.add_argument("--run-dir", type = str, default = None, help = "Override output run directory.")
    parser.add_argument(
        "--override",
        action = "append",
        default = [],
        help = "Override config values, e.g. --override training.max_steps 100 is not supported; pass key/value with an equals sign.",
    )
    return parser.parse_args()


def setup_distributed():
    ddp = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if ddp:
        init_process_group(backend = "nccl")
        rank = env_int("RANK", 0)
        local_rank = env_int("LOCAL_RANK", 0)
        world_size = env_int("WORLD_SIZE", 1)
        torch.cuda.set_device(local_rank)
        device = "cuda:%d" % local_rank
        return ddp, rank, local_rank, world_size, device

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return False, 0, 0, 1, device


def cleanup_distributed(ddp):
    if ddp:
        destroy_process_group()


def build_run_dir(config, override_run_dir):
    run_dir = override_run_dir or config["training"].get("run_dir")
    if run_dir is None:
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = "artifacts/runs/%s" % run_id
    return project_path(run_dir)


def latest_checkpoint_path(run_dir):
    latest_path = run_dir / "checkpoints" / "latest.pt"
    if latest_path.exists():
        return latest_path
    checkpoints = sorted((run_dir / "checkpoints").glob("ckpt_step_*.pt"))
    if checkpoints:
        return checkpoints[-1]
    return None


def get_lr(step, training_config):
    max_lr = float(training_config["learning_rate"])
    min_lr = float(training_config["min_lr"])
    warmup_steps = int(training_config["warmup_steps"])
    max_steps = int(training_config["max_steps"])

    if warmup_steps > 0 and step < warmup_steps:
        return max_lr * float(step + 1) / float(warmup_steps)
    if step >= max_steps:
        return min_lr

    decay_steps = max(1, max_steps - warmup_steps)
    decay_ratio = float(step - warmup_steps) / float(decay_steps)
    decay_ratio = min(1.0, max(0.0, decay_ratio))
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (max_lr - min_lr)


def autocast_context(device, dtype_name):
    if not str(device).startswith("cuda") or dtype_name == "float32":
        return contextlib.nullcontext()
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return torch.autocast(device_type = "cuda", dtype = dtype_map.get(dtype_name, torch.bfloat16))


def estimate_loss(model, token_array, batch_size, block_size, eval_iters, device, dtype_name, progress_factory = None):
    was_training = model.training
    model.eval()
    losses = []
    iterator = range(eval_iters)
    if progress_factory is not None:
        iterator = progress_factory(iterator)
    with torch.no_grad():
        for _ in iterator:
            x, y = get_batch(token_array, batch_size, block_size, device)
            with autocast_context(device, dtype_name):
                _, loss = model(x, y)
            losses.append(float(loss.item()))
    if was_training:
        model.train()
    return sum(losses) / max(1, len(losses))


def main():
    args = parse_args()
    if args.resume is not None and args.init_from is not None:
        raise ValueError("--resume restores training state; use either --resume or --init-from, not both.")

    config = load_config(args.config, overrides = args.override)
    training = config["training"]
    run_dir = build_run_dir(config, args.run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    metrics_path = run_dir / "metrics.jsonl"
    history_path = run_dir / "history.json"
    throughput_path = run_dir / "throughput.json"
    gpu_memory_path = run_dir / "gpu_memory.json"
    run_summary_path = run_dir / "run_summary.json"

    ddp, rank, local_rank, world_size, device = setup_distributed()
    master_process = rank == 0

    torch.manual_seed(int(training["seed"]) + rank)
    np.random.seed(int(training["seed"]) + rank)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    mconfig = model_config(config)
    train_tokens = load_token_memmap(project_path(training["train_tokens_path"]), mconfig.vocab_size)
    val_tokens = load_token_memmap(project_path(training["val_tokens_path"]), mconfig.vocab_size)

    resume_path = None
    if args.resume is not None:
        resume_path = project_path(args.resume)
    elif not args.no_auto_resume:
        resume_path = latest_checkpoint_path(run_dir)
    init_path = project_path(args.init_from) if args.init_from is not None and resume_path is None else None

    model = GPT(mconfig).to(device)
    if resume_path is not None:
        resume_checkpoint = load_checkpoint(torch, resume_path, map_location = "cpu")
        model.load_state_dict(resume_checkpoint["model_state"])
    elif init_path is not None:
        init_checkpoint = load_checkpoint(torch, init_path, map_location = "cpu")
        load_result = model.load_state_dict(init_checkpoint["model_state"], strict = args.init_strict)
        if master_process and (load_result.missing_keys or load_result.unexpected_keys):
            print("Initialized with non-strict checkpoint loading.")
            print("Missing keys: %s" % list(load_result.missing_keys))
            print("Unexpected keys: %s" % list(load_result.unexpected_keys))
        resume_checkpoint = None
    else:
        resume_checkpoint = None

    if bool(training.get("compile", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)

    if ddp:
        model = DDP(model, device_ids = [local_rank])

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = float(training["learning_rate"]),
        betas = (float(training["beta1"]), float(training["beta2"])),
        weight_decay = float(training["weight_decay"]),
    )

    start_step = 0
    history = []
    best_val_loss = None
    if resume_checkpoint is not None:
        if "optimizer_state" in resume_checkpoint:
            try:
                optimizer.load_state_dict(resume_checkpoint["optimizer_state"])
            except ValueError as exc:
                if master_process:
                    print("Could not load optimizer state; continuing with a fresh optimizer.")
                    print(str(exc))
        start_step = int(resume_checkpoint.get("step", 0))
        history = resume_checkpoint.get("history", [])
        best_val_loss = resume_checkpoint.get("best_val_loss")

    if master_process:
        run_dir.mkdir(parents = True, exist_ok = True)
        checkpoint_dir.mkdir(parents = True, exist_ok = True)
        save_config(config, run_dir / "config.json")
        print("Run directory: %s" % run_dir)
        print("Train tokens: %d" % len(train_tokens))
        print("Validation tokens: %d" % len(val_tokens))
        print("World size: %d" % world_size)
        print("Model parameters: %d" % count_parameters(model))
        if resume_path is not None:
            print("Resumed from checkpoint: %s" % resume_path)
        if init_path is not None:
            print("Initialized model weights from checkpoint: %s" % init_path)

    max_steps = int(training["max_steps"])
    batch_size = int(training["batch_size"])
    grad_accum_steps = int(training["gradient_accumulation_steps"])
    block_size = int(config["model"]["block_size"])
    eval_interval = int(training["eval_interval"])
    eval_iters = int(training["eval_iters"])
    checkpoint_interval = int(training["checkpoint_interval"])
    dtype_name = training.get("dtype", "bfloat16")
    tokens_per_step = batch_size * block_size * grad_accum_steps * world_size
    training_start = time.time()
    completed_steps = start_step

    model.train()
    with tqdm.tqdm(
        total = max_steps,
        initial = start_step,
        desc = "Training",
        unit = "step",
        disable = not master_process,
    ) as progress:
        for step in range(start_step + 1, max_steps + 1):
            step_start = time.time()
            lr = get_lr(step, training)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.zero_grad(set_to_none = True)
            train_loss = 0.0
            for _ in range(grad_accum_steps):
                x, y = get_batch(train_tokens, batch_size, block_size, device)
                with autocast_context(device, dtype_name):
                    _, loss = model(x, y)
                    loss = loss / grad_accum_steps
                train_loss += float(loss.item()) * grad_accum_steps
                loss.backward()

            grad_clip = float(training["grad_clip"])
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            if str(device).startswith("cuda"):
                torch.cuda.synchronize()

            train_loss_value = train_loss / grad_accum_steps
            should_eval = step == 1 or step % eval_interval == 0 or step == max_steps
            should_checkpoint = step % checkpoint_interval == 0 or step == max_steps

            if should_eval:
                eval_progress = None
                if master_process:
                    eval_progress = lambda iterator: tqdm.tqdm(
                        iterator,
                        total = eval_iters,
                        desc = "Validation",
                        unit = "batch",
                        leave = False,
                    )
                val_loss = estimate_loss(
                    model,
                    val_tokens,
                    batch_size,
                    block_size,
                    eval_iters,
                    device,
                    dtype_name,
                    progress_factory = eval_progress,
                )
                record = {
                    "step": step,
                    "train_loss": train_loss_value,
                    "val_loss": val_loss,
                    "perplexity": math.exp(val_loss) if val_loss < 700 else float("inf"),
                    "lr": lr,
                    "seconds": time.time() - step_start,
                    "tokens_per_step": tokens_per_step,
                    "tokens_trained": step * tokens_per_step,
                    "tokens_per_second": tokens_per_step / max(1e-9, time.time() - step_start),
                }
                mfu = estimate_mfu(
                    record["tokens_per_second"],
                    count_parameters(model),
                    world_size,
                    float(training.get("gpu_peak_tflops", 125.0)),
                )
                record["estimated_mfu"] = mfu["estimated_mfu"]
                record["estimated_flops_per_second"] = mfu["estimated_flops_per_second"]

                if master_process:
                    history.append(record)
                    append_jsonl(record, metrics_path)
                    save_history(history, history_path)
                    progress.write(
                        "step %d | train %.4f | val %.4f | ppl %.2f | lr %.3e"
                        % (step, record["train_loss"], val_loss, record["perplexity"], lr)
                    )

                    if best_val_loss is None or val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(
                            torch,
                            checkpoint_dir / "best.pt",
                            model,
                            optimizer,
                            step,
                            config,
                            history,
                            best_val_loss = best_val_loss,
                        )

            if master_process:
                completed_steps = step
                progress.set_postfix(train_loss = "%.4f" % train_loss_value, lr = "%.2e" % lr)
                progress.update(1)

            if master_process and should_checkpoint:
                save_checkpoint(
                    torch,
                    checkpoint_dir / ("ckpt_step_%08d.pt" % step),
                    model,
                    optimizer,
                    step,
                    config,
                    history,
                    best_val_loss = best_val_loss,
                )
                prune_checkpoints(checkpoint_dir, int(training["keep_last_checkpoints"]))

    if master_process:
        wall_clock_seconds = time.time() - training_start
        effective_steps = max(0, completed_steps - start_step)
        total_tokens = effective_steps * tokens_per_step
        total_tokens_to_step = completed_steps * tokens_per_step
        throughput = {
            "start_step": start_step,
            "final_step": completed_steps,
            "effective_steps": effective_steps,
            "tokens_per_step": tokens_per_step,
            "tokens_trained_this_run": total_tokens,
            "tokens_trained_total": total_tokens_to_step,
            "wall_clock_seconds": wall_clock_seconds,
            "tokens_per_second": total_tokens / max(1e-9, wall_clock_seconds),
            "world_size": world_size,
        }
        write_json(throughput_path, throughput)
        write_json(gpu_memory_path, gpu_memory_report(device))
        save_checkpoint(
            torch,
            checkpoint_dir / "final.pt",
            model,
            optimizer,
            max_steps,
            config,
            history,
            best_val_loss = best_val_loss,
        )
        saved_plots = save_training_plots(history, run_dir / "plots")
        final_record = history[-1] if history else {}
        run_summary = {
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_dir / "final.pt"),
            "best_checkpoint": str(checkpoint_dir / "best.pt"),
            "config": str(run_dir / "config.json"),
            "model": config.get("model", {}),
            "training": config.get("training", {}),
            "model_parameters": count_parameters(model),
            "tokens_trained": throughput["tokens_trained_total"],
            "tokens_trained_this_run": throughput["tokens_trained_this_run"],
            "tokens_per_second": throughput["tokens_per_second"],
            "world_size": world_size,
            "precision": dtype_name,
            "validation_loss": final_record.get("val_loss"),
            "validation_perplexity": final_record.get("perplexity"),
            "estimated_mfu": final_record.get("estimated_mfu"),
            "estimated_flops_per_second": final_record.get("estimated_flops_per_second"),
            "wall_clock_hours": wall_clock_seconds / 3600.0,
        }
        write_json(run_summary_path, run_summary)
        if saved_plots:
            print("Saved plots:")
            for path in saved_plots:
                print(path)

    cleanup_distributed(ddp)


if __name__ == "__main__":
    main()
