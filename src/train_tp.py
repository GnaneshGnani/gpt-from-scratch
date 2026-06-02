import argparse
import contextlib
import json
import math
import os
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import tqdm
from torch.distributed import destroy_process_group, init_process_group
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor
from torch.distributed.tensor.parallel import ColwiseParallel, RowwiseParallel, parallelize_module

from config import env_int, load_config, model_config, project_path, save_config
from data_tokens import get_batch, load_token_memmap
from model.gpt import GPT
from systems_metrics import estimate_mfu


def write_json(path, payload):
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(payload, indent = 2, sort_keys = True), encoding = "utf-8")


def append_jsonl(record, path):
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("a", encoding = "utf-8") as handle:
        handle.write(json.dumps(record, sort_keys = True) + "\n")


def parse_args():
    parser = argparse.ArgumentParser(description = "Train GPT with tensor parallelism.")
    parser.add_argument("--config", type = str, required = True)
    parser.add_argument("--resume", type = str, default = None)
    parser.add_argument("--no-auto-resume", action = "store_true")
    parser.add_argument("--run-dir", type = str, default = None)
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def setup_distributed():
    init_process_group(backend = "nccl")
    rank = env_int("RANK", 0)
    local_rank = env_int("LOCAL_RANK", 0)
    world_size = env_int("WORLD_SIZE", 1)
    torch.cuda.set_device(local_rank)
    return rank, local_rank, world_size, torch.device("cuda", local_rank)


def cleanup_distributed():
    destroy_process_group()


def build_run_dir(config, override_run_dir):
    run_dir = override_run_dir or config["training"].get("run_dir")
    if run_dir is None:
        run_dir = "artifacts/tensor_parallel/%s" % datetime.now().strftime("%Y%m%d_%H%M%S")
    return project_path(run_dir)


def latest_checkpoint_path(run_dir):
    latest_path = run_dir / "checkpoints" / "latest.pt"
    if latest_path.exists():
        return latest_path
    checkpoints = sorted((run_dir / "checkpoints").glob("ckpt_step_*.pt"))
    if checkpoints:
        return checkpoints[-1]
    return None


def link_latest(path, latest_path):
    if latest_path.exists():
        latest_path.unlink()
    latest_path.hardlink_to(path)


def load_checkpoint(path):
    return torch.load(path, map_location = "cpu", weights_only = False)


def count_parameters(model):
    return sum(param.numel() for param in model.parameters())


def get_lr(step, training):
    max_lr = float(training["learning_rate"])
    min_lr = float(training["min_lr"])
    warmup_steps = int(training["warmup_steps"])
    max_steps = int(training["max_steps"])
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
    if device.type != "cuda" or dtype_name == "float32":
        return contextlib.nullcontext()
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return torch.autocast(device_type = "cuda", dtype = dtype_map.get(dtype_name, torch.bfloat16))


def build_parallel_plan(config):
    plan = {}
    for layer_idx in range(int(config["model"]["n_layer"])):
        prefix = "blocks.%d" % layer_idx
        # Sharding attention projections needs local-head-aware reshaping.
        # Keep this tensor-parallel ablation on the MLP path so it stays
        # comparable with the existing GPT attention implementation.
        plan["%s.mlp.net.0" % prefix] = ColwiseParallel()
        plan["%s.mlp.net.2" % prefix] = RowwiseParallel()
    return plan


def reduce_average(value, device, world_size):
    tensor = torch.tensor([float(value)], dtype = torch.float64, device = device)
    dist.all_reduce(tensor, op = dist.ReduceOp.SUM)
    return float(tensor.item() / float(world_size))


def tensor_to_cpu(value):
    if isinstance(value, DTensor):
        full = value.full_tensor()
        return full.detach().cpu()
    return value.detach().cpu()


def clip_grad_norm_tp(parameters, max_norm, device):
    dtensor_sq = torch.zeros((), dtype = torch.float32, device = device)
    tensor_sq = torch.zeros((), dtype = torch.float32, device = device)
    grads = []
    for parameter in parameters:
        if parameter.grad is None:
            continue
        grad = parameter.grad.detach()
        grads.append(parameter.grad)
        if isinstance(grad, DTensor):
            local_grad = grad.to_local()
            dtensor_sq = dtensor_sq + local_grad.float().pow(2).sum()
        else:
            tensor_sq = tensor_sq + grad.float().pow(2).sum()

    dist.all_reduce(dtensor_sq, op = dist.ReduceOp.SUM)
    total_norm = torch.sqrt(tensor_sq + dtensor_sq)
    clip_coef = float(max_norm) / float(total_norm.item() + 1e-6)
    if clip_coef < 1.0:
        for grad in grads:
            grad.mul_(clip_coef)
    return float(total_norm.item())


def save_model_checkpoint(path, model, step, config, history, best_val_loss, rank, update_latest = True):
    state = {}
    for key, value in model.state_dict().items():
        cpu_value = tensor_to_cpu(value)
        if rank == 0:
            state[key] = cpu_value
    if rank == 0:
        payload = {
            "model_state": state,
            "step": int(step),
            "config": config,
            "history": history,
            "best_val_loss": best_val_loss,
            "checkpoint_type": "tensor_parallel_model_only",
        }
        path.parent.mkdir(parents = True, exist_ok = True)
        torch.save(payload, path)
        if update_latest:
            link_latest(path, path.parent / "latest.pt")
    dist.barrier()


def estimate_loss(model, token_array, batch_size, block_size, eval_iters, device, dtype_name, generator, rank):
    was_training = model.training
    model.eval()
    losses = []
    iterator = range(eval_iters)
    if rank == 0:
        iterator = tqdm.tqdm(iterator, total = eval_iters, desc = "Validation", unit = "batch", leave = False)
    with torch.no_grad():
        for _ in iterator:
            x, y = get_batch(token_array, batch_size, block_size, device, generator = generator)
            with autocast_context(device, dtype_name):
                _, loss = model(x, y)
            losses.append(float(loss.item()))
    local_average = sum(losses) / max(1, len(losses))
    average = reduce_average(local_average, device, dist.get_world_size())
    if was_training:
        model.train()
    return average


def main():
    args = parse_args()
    config = load_config(args.config, overrides = args.override)
    training = config["training"]
    run_dir = build_run_dir(config, args.run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    metrics_path = run_dir / "metrics.jsonl"
    history_path = run_dir / "history.json"
    throughput_path = run_dir / "throughput.json"
    summary_path = run_dir / "run_summary.json"

    rank, local_rank, world_size, device = setup_distributed()
    if world_size < 2:
        raise ValueError("Tensor parallel training requires torchrun with at least 2 processes.")
    master_process = rank == 0

    seed = int(training["seed"])
    torch.manual_seed(seed)
    np.random.seed(seed)
    generator = torch.Generator(device = "cpu")
    generator.manual_seed(seed)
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

    model = GPT(mconfig).to(device)
    parameters = count_parameters(model)
    resume_checkpoint = None
    if resume_path is not None and resume_path.exists():
        resume_checkpoint = load_checkpoint(resume_path)
        model.load_state_dict(resume_checkpoint["model_state"])

    mesh = init_device_mesh("cuda", (world_size,))
    model = parallelize_module(model, mesh, build_parallel_plan(config))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = float(training["learning_rate"]),
        betas = (float(training["beta1"]), float(training["beta2"])),
        weight_decay = float(training["weight_decay"]),
        foreach = False,
    )

    if master_process:
        run_dir.mkdir(parents = True, exist_ok = True)
        checkpoint_dir.mkdir(parents = True, exist_ok = True)
        save_config(config, run_dir / "config.json")
        print("Run directory: %s" % run_dir)
        print("Tensor parallel size: %d" % world_size)
        print("Model parameters: %d" % parameters)
        if resume_path is not None and resume_path.exists():
            print("Resumed from checkpoint: %s" % resume_path)

    max_steps = int(training["max_steps"])
    batch_size = int(training["batch_size"])
    grad_accum_steps = int(training["gradient_accumulation_steps"])
    block_size = int(config["model"]["block_size"])
    eval_interval = int(training["eval_interval"])
    eval_iters = int(training["eval_iters"])
    checkpoint_interval = int(training["checkpoint_interval"])
    dtype_name = training.get("dtype", "bfloat16")
    best_model_only = bool(training.get("best_model_only", True))
    tokens_per_step = batch_size * block_size * grad_accum_steps
    history = []
    best_val_loss = None
    start_step = 0
    if resume_checkpoint is not None:
        start_step = int(resume_checkpoint.get("step", 0))
        history = resume_checkpoint.get("history", [])
        best_val_loss = resume_checkpoint.get("best_val_loss")
    start_time = time.time()
    completed_steps = start_step

    model.train()
    with tqdm.tqdm(total = max_steps, initial = start_step, desc = "Tensor parallel training", unit = "step", disable = not master_process) as progress:
        for step in range(start_step + 1, max_steps + 1):
            step_start = time.time()
            lr = get_lr(step, training)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            optimizer.zero_grad(set_to_none = True)
            train_loss = 0.0
            for _ in range(grad_accum_steps):
                x, y = get_batch(train_tokens, batch_size, block_size, device, generator = generator)
                with autocast_context(device, dtype_name):
                    _, loss = model(x, y)
                    loss = loss / grad_accum_steps
                train_loss += float(loss.item()) * grad_accum_steps
                loss.backward()
            grad_clip = float(training["grad_clip"])
            if grad_clip > 0:
                clip_grad_norm_tp(model.parameters(), grad_clip, device)
            optimizer.step()
            torch.cuda.synchronize(device)

            elapsed = time.time() - step_start
            train_loss_value = reduce_average(train_loss / grad_accum_steps, device, world_size)
            tokens_per_second = tokens_per_step / max(1e-9, elapsed)
            should_eval = step == 1 or step % eval_interval == 0 or step == max_steps
            should_checkpoint = step % checkpoint_interval == 0 and step != max_steps

            if should_eval:
                val_loss = estimate_loss(model, val_tokens, batch_size, block_size, eval_iters, device, dtype_name, generator, rank)
                mfu = estimate_mfu(tokens_per_second, parameters, world_size, float(training.get("gpu_peak_tflops", 125.0)))
                record = {
                    "step": step,
                    "train_loss": train_loss_value,
                    "val_loss": val_loss,
                    "perplexity": math.exp(val_loss) if val_loss < 700 else float("inf"),
                    "lr": lr,
                    "seconds": elapsed,
                    "tokens_per_step": tokens_per_step,
                    "tokens_trained": step * tokens_per_step,
                    "tokens_per_second": tokens_per_second,
                    "world_size": world_size,
                    "parallelism": "tensor",
                    "estimated_mfu": mfu["estimated_mfu"],
                    "estimated_flops_per_second": mfu["estimated_flops_per_second"],
                }
                if master_process:
                    history.append(record)
                    append_jsonl(record, metrics_path)
                    write_json(history_path, history)
                    progress.write("step %d | train %.4f | val %.4f | tok/s %.0f | mfu %.3f" % (step, train_loss_value, val_loss, tokens_per_second, record["estimated_mfu"]))
                is_best = best_val_loss is None or val_loss < best_val_loss
                if is_best:
                    best_val_loss = val_loss
                    save_model_checkpoint(
                        checkpoint_dir / "best.pt",
                        model,
                        step,
                        config,
                        history,
                        best_val_loss,
                        rank,
                        update_latest = not best_model_only,
                    )

            completed_steps = step
            if should_checkpoint:
                save_model_checkpoint(
                    checkpoint_dir / ("ckpt_step_%08d.pt" % step),
                    model,
                    step,
                    config,
                    history,
                    best_val_loss,
                    rank,
                    update_latest = True,
                )

            if master_process:
                progress.set_postfix(train_loss = "%.4f" % train_loss_value, lr = "%.2e" % lr, toks = "%.0f" % tokens_per_second)
                progress.update(1)

    wall_clock = time.time() - start_time
    effective_steps = max(0, completed_steps - start_step)
    throughput = {
        "start_step": start_step,
        "final_step": completed_steps,
        "effective_steps": effective_steps,
        "tokens_per_step": tokens_per_step,
        "tokens_trained_this_run": effective_steps * tokens_per_step,
        "tokens_trained_total": completed_steps * tokens_per_step,
        "wall_clock_seconds": wall_clock,
        "tokens_per_second": effective_steps * tokens_per_step / max(1e-9, wall_clock),
        "world_size": world_size,
        "parallelism": "tensor",
    }
    save_model_checkpoint(checkpoint_dir / "final.pt", model, completed_steps, config, history, best_val_loss, rank, update_latest = True)
    if master_process:
        final_record = history[-1] if history else {}
        write_json(throughput_path, throughput)
        summary = {
            "run_dir": str(run_dir),
            "checkpoint": str(checkpoint_dir / "final.pt"),
            "best_checkpoint": str(checkpoint_dir / "best.pt"),
            "config": str(run_dir / "config.json"),
            "model": config.get("model", {}),
            "training": config.get("training", {}),
            "model_parameters": parameters,
            "tokens_trained": throughput["tokens_trained_total"],
            "tokens_trained_this_run": throughput["tokens_trained_this_run"],
            "tokens_per_second": throughput["tokens_per_second"],
            "world_size": world_size,
            "parallelism": "tensor",
            "validation_loss": final_record.get("val_loss"),
            "validation_perplexity": final_record.get("perplexity"),
            "estimated_mfu": final_record.get("estimated_mfu"),
            "wall_clock_hours": wall_clock / 3600.0,
        }
        write_json(summary_path, summary)
        print(json.dumps(summary, indent = 2, sort_keys = True))

    cleanup_distributed()


if __name__ == "__main__":
    main()
