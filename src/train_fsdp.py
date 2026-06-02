import argparse
import contextlib
import json
import math
import os
import time
from datetime import datetime
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import tqdm
from torch.distributed import destroy_process_group, init_process_group
from torch.distributed.fsdp import BackwardPrefetch
from torch.distributed.fsdp import FullOptimStateDictConfig
from torch.distributed.fsdp import FullStateDictConfig
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import MixedPrecision
from torch.distributed.fsdp import ShardingStrategy
from torch.distributed.fsdp import StateDictType
from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy

from config import env_int
from config import load_config
from config import model_config
from config import project_path
from config import save_config
from data_tokens import get_packed_batch
from data_tokens import load_token_memmap
from data_tokens import packed_data_report
from model.gpt import GPT
from model.transformer import Block
from systems_metrics import estimate_mfu


def write_json(path, payload):
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(payload, indent = 2, sort_keys = True), encoding = "utf-8")


def parse_args():
    parser = argparse.ArgumentParser(description = "Train GPT with FSDP and systems metrics.")
    parser.add_argument("--config", type = str, default = "configs/fsdp_a6000_medium.yaml")
    parser.add_argument("--resume", type = str, default = None)
    parser.add_argument("--no-auto-resume", action = "store_true")
    parser.add_argument("--run-dir", type = str, default = None)
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def setup_distributed():
    distributed = "RANK" in os.environ and "WORLD_SIZE" in os.environ
    if distributed:
        init_process_group(backend = "nccl")
        rank = env_int("RANK", 0)
        local_rank = env_int("LOCAL_RANK", 0)
        world_size = env_int("WORLD_SIZE", 1)
        torch.cuda.set_device(local_rank)
        return distributed, rank, local_rank, world_size, torch.device("cuda", local_rank)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return False, 0, 0, 1, device


def cleanup_distributed(distributed):
    if distributed:
        destroy_process_group()


def barrier(distributed):
    if distributed:
        dist.barrier()


def build_run_dir(config, override_run_dir):
    run_dir = override_run_dir or config["training"].get("run_dir")
    if run_dir is None:
        run_dir = "artifacts/runs/%s" % datetime.now().strftime("%Y%m%d_%H%M%S")
    return project_path(run_dir)


def latest_checkpoint_path(run_dir):
    latest_path = run_dir / "checkpoints" / "latest.pt"
    if latest_path.exists():
        return latest_path
    checkpoints = sorted((run_dir / "checkpoints").glob("ckpt_step_*.pt"))
    if checkpoints:
        return checkpoints[-1]
    return None


def append_jsonl(record, path):
    path.parent.mkdir(parents = True, exist_ok = True)
    with path.open("a", encoding = "utf-8") as handle:
        handle.write(json.dumps(record, sort_keys = True) + "\n")


def save_history(history, path):
    write_json(path, history)


def count_parameters(model):
    module = model.module if hasattr(model, "module") else model
    return sum(param.numel() for param in module.parameters())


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


def mixed_precision_config(dtype_name, enabled):
    if not enabled or dtype_name == "float32":
        return None
    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map.get(dtype_name, torch.bfloat16)
    return MixedPrecision(param_dtype = dtype, reduce_dtype = dtype, buffer_dtype = dtype)


def sharding_strategy(name):
    mapping = {
        "full_shard": ShardingStrategy.FULL_SHARD,
        "shard_grad_op": ShardingStrategy.SHARD_GRAD_OP,
        "no_shard": ShardingStrategy.NO_SHARD,
    }
    return mapping.get(name, ShardingStrategy.FULL_SHARD)


def backward_prefetch(name):
    mapping = {
        "backward_pre": BackwardPrefetch.BACKWARD_PRE,
        "backward_post": BackwardPrefetch.BACKWARD_POST,
    }
    return mapping.get(name, BackwardPrefetch.BACKWARD_PRE)


def wrap_fsdp(model, config, device, world_size):
    fsdp_config = config.get("fsdp", {})
    if world_size <= 1 or not bool(fsdp_config.get("enabled", True)):
        return model.to(device)

    policy = partial(transformer_auto_wrap_policy, transformer_layer_cls = {Block})
    return FSDP(
        model.to(device),
        auto_wrap_policy = policy,
        mixed_precision = mixed_precision_config(config["training"].get("dtype", "bfloat16"), bool(fsdp_config.get("mixed_precision", True))),
        sharding_strategy = sharding_strategy(fsdp_config.get("sharding_strategy", "full_shard")),
        backward_prefetch = backward_prefetch(fsdp_config.get("backward_prefetch", "backward_pre")),
        device_id = torch.cuda.current_device(),
        use_orig_params = True,
    )


def link_latest(path, latest_path):
    if latest_path.exists():
        latest_path.unlink()
    latest_path.hardlink_to(path)


def save_checkpoint(path, model, optimizer, step, config, history, best_val_loss, world_size, rank, include_optimizer = True, update_latest = True):
    path.parent.mkdir(parents = True, exist_ok = True)
    latest_path = path.parent / "latest.pt"
    payload = {
        "step": int(step),
        "config": config,
        "history": history,
        "best_val_loss": best_val_loss,
    }

    if world_size > 1:
        state_config = FullStateDictConfig(offload_to_cpu = True, rank0_only = True)
        if include_optimizer:
            optim_config = FullOptimStateDictConfig(offload_to_cpu = True, rank0_only = True)
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_config, optim_config):
                model_state = model.state_dict()
                optimizer_state = FSDP.optim_state_dict(model, optimizer)
        else:
            with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, state_config):
                model_state = model.state_dict()
                optimizer_state = None
        if rank == 0:
            payload["model_state"] = model_state
            if include_optimizer:
                payload["optimizer_state"] = optimizer_state
            torch.save(payload, path)
            if update_latest:
                link_latest(path, latest_path)
    else:
        payload["model_state"] = model.state_dict()
        if include_optimizer:
            payload["optimizer_state"] = optimizer.state_dict()
        torch.save(payload, path)
        if update_latest:
            link_latest(path, latest_path)


def load_checkpoint(path):
    return torch.load(path, map_location = "cpu", weights_only = False)


def load_optimizer_state(model, optimizer, optimizer_state, world_size):
    if optimizer_state is None:
        return
    if world_size > 1:
        sharded_state = FSDP.scatter_full_optim_state_dict(optimizer_state, model)
        optimizer.load_state_dict(sharded_state)
    else:
        optimizer.load_state_dict(optimizer_state)


def prune_checkpoints(checkpoint_dir, keep_last):
    checkpoints = sorted(checkpoint_dir.glob("ckpt_step_*.pt"))
    for checkpoint in checkpoints[:-keep_last]:
        checkpoint.unlink()


def gpu_memory_report(device):
    if device.type != "cuda":
        return {}
    return {
        "device": str(device),
        "allocated_bytes": torch.cuda.memory_allocated(device),
        "reserved_bytes": torch.cuda.memory_reserved(device),
        "max_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "max_reserved_bytes": torch.cuda.max_memory_reserved(device),
    }


def reduce_average(value, device, world_size):
    tensor = torch.tensor([float(value)], dtype = torch.float64, device = device)
    if world_size > 1:
        dist.all_reduce(tensor, op = dist.ReduceOp.SUM)
    return float(tensor.item() / float(world_size))


def estimate_loss(model, token_array, batch_size, block_size, eval_iters, device, dtype_name, world_size, generator, rank, master_process):
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    iterator = range(eval_iters)
    if master_process:
        iterator = tqdm.tqdm(iterator, total = eval_iters, desc = "Validation", unit = "batch", leave = False)
    with torch.no_grad():
        for _ in iterator:
            x, y = get_packed_batch(token_array, batch_size, block_size, device, generator = generator)
            with autocast_context(device, dtype_name):
                _, loss = model(x, y)
            loss_sum += float(loss.item())
    local_average = loss_sum / max(1, eval_iters)
    average = reduce_average(local_average, device, world_size)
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
    run_summary_path = run_dir / "run_summary.json"

    distributed, rank, local_rank, world_size, device = setup_distributed()
    master_process = rank == 0

    seed = int(training["seed"]) + rank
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

    base_model = GPT(mconfig)
    parameters = count_parameters(base_model)
    resume_checkpoint = None
    if resume_path is not None and resume_path.exists():
        resume_checkpoint = load_checkpoint(resume_path)
        base_model.load_state_dict(resume_checkpoint["model_state"])

    model = wrap_fsdp(base_model, config, device, world_size)

    if bool(training.get("compile", False)) and hasattr(torch, "compile"):
        model = torch.compile(model)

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
        load_optimizer_state(model, optimizer, resume_checkpoint.get("optimizer_state"), world_size)
        start_step = int(resume_checkpoint.get("step", 0))
        history = resume_checkpoint.get("history", [])
        best_val_loss = resume_checkpoint.get("best_val_loss")

    if master_process:
        run_dir.mkdir(parents = True, exist_ok = True)
        checkpoint_dir.mkdir(parents = True, exist_ok = True)
        save_config(config, run_dir / "config.json")
        write_json(run_dir / "packed_data_report.json", {
            "train": packed_data_report(project_path(training["train_tokens_path"]), mconfig.vocab_size, mconfig.block_size),
            "validation": packed_data_report(project_path(training["val_tokens_path"]), mconfig.vocab_size, mconfig.block_size),
        })
        print("Run directory: %s" % run_dir)
        print("World size: %d" % world_size)
        print("Rank: %d local rank: %d" % (rank, local_rank))
        print("Model parameters: %d" % parameters)
        print("Train tokens: %d" % len(train_tokens))
        print("Validation tokens: %d" % len(val_tokens))
        if resume_path is not None and resume_path.exists():
            print("Resumed from checkpoint: %s" % resume_path)

    max_steps = int(training["max_steps"])
    batch_size = int(training["batch_size"])
    grad_accum_steps = int(training["gradient_accumulation_steps"])
    block_size = int(config["model"]["block_size"])
    eval_interval = int(training["eval_interval"])
    eval_iters = int(training["eval_iters"])
    checkpoint_interval = int(training["checkpoint_interval"])
    keep_last_checkpoints = int(training["keep_last_checkpoints"])
    log_interval = int(training.get("log_interval", 10))
    save_optimizer_state = bool(training.get("save_optimizer_state", True))
    best_model_only = bool(training.get("best_model_only", True))
    dtype_name = training.get("dtype", "bfloat16")
    tokens_per_step = batch_size * block_size * grad_accum_steps * world_size
    training_start = time.time()
    completed_steps = start_step

    model.train()
    with tqdm.tqdm(total = max_steps, initial = start_step, desc = "FSDP training", unit = "step", disable = not master_process) as progress:
        for step in range(start_step + 1, max_steps + 1):
            step_start = time.time()
            lr = get_lr(step, training)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr

            optimizer.zero_grad(set_to_none = True)
            train_loss = 0.0
            for _ in range(grad_accum_steps):
                x, y = get_packed_batch(train_tokens, batch_size, block_size, device, generator = generator)
                with autocast_context(device, dtype_name):
                    _, loss = model(x, y)
                    loss = loss / grad_accum_steps
                train_loss += float(loss.item()) * grad_accum_steps
                loss.backward()

            grad_clip = float(training["grad_clip"])
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            if device.type == "cuda":
                torch.cuda.synchronize(device)

            elapsed = time.time() - step_start
            local_train_loss = train_loss / grad_accum_steps
            train_loss_value = reduce_average(local_train_loss, device, world_size)
            tokens_per_second = tokens_per_step / max(1e-9, elapsed)
            should_eval = step == 1 or step % eval_interval == 0 or step == max_steps
            should_checkpoint = step % checkpoint_interval == 0 or step == max_steps

            if should_eval:
                val_loss = estimate_loss(
                    model,
                    val_tokens,
                    batch_size,
                    block_size,
                    eval_iters,
                    device,
                    dtype_name,
                    world_size,
                    generator,
                    rank,
                    master_process,
                )
                mfu = estimate_mfu(tokens_per_second, parameters, world_size, float(training["gpu_peak_tflops"]))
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
                    "estimated_mfu": mfu["estimated_mfu"],
                    "estimated_flops_per_second": mfu["estimated_flops_per_second"],
                }
                if master_process:
                    history.append(record)
                    append_jsonl(record, metrics_path)
                    save_history(history, history_path)
                    progress.write(
                        "step %d | train %.4f | val %.4f | ppl %.2f | tok/s %.0f | mfu %.3f"
                        % (step, train_loss_value, val_loss, record["perplexity"], tokens_per_second, record["estimated_mfu"])
                    )
                    if best_val_loss is None or val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(
                            checkpoint_dir / "best.pt",
                            model,
                            optimizer,
                            step,
                            config,
                            history,
                            best_val_loss,
                            world_size,
                            rank,
                            include_optimizer = not best_model_only,
                            update_latest = not best_model_only,
                        )
                else:
                    if best_val_loss is None or val_loss < best_val_loss:
                        best_val_loss = val_loss
                        save_checkpoint(
                            checkpoint_dir / "best.pt",
                            model,
                            optimizer,
                            step,
                            config,
                            history,
                            best_val_loss,
                            world_size,
                            rank,
                            include_optimizer = not best_model_only,
                            update_latest = not best_model_only,
                        )
                barrier(distributed)

            completed_steps = step
            if master_process:
                if step % log_interval == 0 and not should_eval:
                    progress.write("step %d | train %.4f | lr %.3e | tok/s %.0f" % (step, train_loss_value, lr, tokens_per_second))
                progress.set_postfix(train_loss = "%.4f" % train_loss_value, lr = "%.2e" % lr, toks = "%.0f" % tokens_per_second)
                progress.update(1)

            if should_checkpoint:
                save_checkpoint(
                    checkpoint_dir / ("ckpt_step_%08d.pt" % step),
                    model,
                    optimizer,
                    step,
                    config,
                    history,
                    best_val_loss,
                    world_size,
                    rank,
                    include_optimizer = save_optimizer_state,
                    update_latest = save_optimizer_state,
                )
                barrier(distributed)
                if master_process:
                    prune_checkpoints(checkpoint_dir, keep_last_checkpoints)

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
        "parallelism": "fsdp",
    }

    final_path = checkpoint_dir / "final.pt"
    step_checkpoint_path = checkpoint_dir / ("ckpt_step_%08d.pt" % completed_steps)
    if save_optimizer_state and step_checkpoint_path.exists():
        if master_process:
            if final_path.exists():
                final_path.unlink()
            final_path.hardlink_to(step_checkpoint_path)
            link_latest(final_path, checkpoint_dir / "latest.pt")
        barrier(distributed)
    else:
        save_checkpoint(
            final_path,
            model,
            optimizer,
            completed_steps,
            config,
            history,
            best_val_loss,
            world_size,
            rank,
            include_optimizer = save_optimizer_state,
            update_latest = save_optimizer_state,
        )
        barrier(distributed)

    if master_process:
        final_record = history[-1] if history else {}
        write_json(throughput_path, throughput)
        write_json(run_dir / "gpu_memory.json", gpu_memory_report(device))
        write_json(run_dir / ("gpu_memory_rank_%d.json" % rank), gpu_memory_report(device))
        run_summary = {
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
            "parallelism": "fsdp",
            "precision": dtype_name,
            "validation_loss": final_record.get("val_loss"),
            "validation_perplexity": final_record.get("perplexity"),
            "estimated_mfu": final_record.get("estimated_mfu"),
            "wall_clock_hours": wall_clock_seconds / 3600.0,
        }
        write_json(run_summary_path, run_summary)
        print(json.dumps(run_summary, indent = 2, sort_keys = True))

    cleanup_distributed(distributed)


if __name__ == "__main__":
    main()
