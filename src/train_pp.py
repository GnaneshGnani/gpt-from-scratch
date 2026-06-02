import argparse
import contextlib
import json
import math
import time
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import tqdm

from config import load_config, model_config, project_path, save_config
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
    parser = argparse.ArgumentParser(description = "Train GPT with layer pipeline partitioning across local GPUs.")
    parser.add_argument("--config", type = str, required = True)
    parser.add_argument("--resume", type = str, default = None)
    parser.add_argument("--no-auto-resume", action = "store_true")
    parser.add_argument("--run-dir", type = str, default = None)
    parser.add_argument("--num-stages", type = int, default = None)
    parser.add_argument("--override", action = "append", default = [])
    return parser.parse_args()


def build_run_dir(config, override_run_dir):
    run_dir = override_run_dir or config["training"].get("run_dir")
    if run_dir is None:
        run_dir = "artifacts/pipeline_parallel/%s" % datetime.now().strftime("%Y%m%d_%H%M%S")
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


class PipelineGPT(nn.Module):
    def __init__(self, config, num_stages):
        super().__init__()
        if not torch.cuda.is_available():
            raise ValueError("Pipeline training requires CUDA devices.")
        available_devices = torch.cuda.device_count()
        if num_stages > available_devices:
            raise ValueError("Requested %d stages but only %d CUDA devices are visible." % (num_stages, available_devices))

        self.config = config
        self.block_size = int(config.block_size)
        self.vocab_size = int(config.vocab_size)
        self.num_stages = int(num_stages)
        self.devices = [torch.device("cuda:%d" % idx) for idx in range(self.num_stages)]
        base = GPT(config)
        self.token_embedding = base.token_embedding.to(self.devices[0])
        self.position_embedding = base.position_embedding.to(self.devices[0]) if base.position_embedding is not None else None
        self.drop = base.drop.to(self.devices[0])
        self.blocks = base.blocks
        self.ln_f = base.ln_f.to(self.devices[-1])
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias = False).to(self.devices[-1])
        self.lm_head.weight.data.copy_(base.lm_head.weight.detach().to(self.devices[-1]))

        layers_per_stage = math.ceil(len(self.blocks) / self.num_stages)
        self.block_devices = []
        for index, block in enumerate(self.blocks):
            stage = min(index // layers_per_stage, self.num_stages - 1)
            device = self.devices[stage]
            block.to(device)
            self.block_devices.append(device)

    def forward(self, idx, targets = None):
        batch_size, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError("Cannot forward sequence of length %d, block size is %d" % (seq_len, self.block_size))

        first_device = self.devices[0]
        idx = idx.to(first_device)
        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            pos = torch.arange(0, seq_len, dtype = torch.long, device = first_device)
            x = x + self.position_embedding(pos)[None, :, :]
        x = self.drop(x)

        for block, device in zip(self.blocks, self.block_devices):
            if x.device != device:
                x = x.to(device)
            x = block(x)

        last_device = self.devices[-1]
        if x.device != last_device:
            x = x.to(last_device)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            targets = targets.to(last_device)
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss


def count_parameters(model):
    return sum(param.numel() for param in model.parameters())


def save_checkpoint(path, model, optimizer, step, config, history, best_val_loss, include_optimizer = True, update_latest = True):
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    payload = {
        "model_state": state,
        "step": int(step),
        "config": config,
        "history": history,
        "best_val_loss": best_val_loss,
        "checkpoint_type": "pipeline_parallel",
    }
    if include_optimizer:
        payload["optimizer_state"] = optimizer.state_dict()
    path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(payload, path)
    if update_latest:
        link_latest(path, path.parent / "latest.pt")


def estimate_loss(model, token_array, batch_size, block_size, eval_iters, dtype_name, generator):
    was_training = model.training
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in tqdm.tqdm(range(eval_iters), desc = "Validation", unit = "batch", leave = False):
            x, y = get_batch(token_array, batch_size, block_size, model.devices[0], generator = generator)
            with autocast_context(model.devices[0], dtype_name):
                _, loss = model(x, y)
            losses.append(float(loss.item()))
    if was_training:
        model.train()
    return sum(losses) / max(1, len(losses))


def gpu_memory_report(num_stages):
    reports = []
    for idx in range(num_stages):
        device = torch.device("cuda:%d" % idx)
        reports.append({
            "device": str(device),
            "allocated_bytes": torch.cuda.memory_allocated(device),
            "reserved_bytes": torch.cuda.memory_reserved(device),
            "max_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "max_reserved_bytes": torch.cuda.max_memory_reserved(device),
        })
    return reports


def main():
    args = parse_args()
    config = load_config(args.config, overrides = args.override)
    training = config["training"]
    run_dir = build_run_dir(config, args.run_dir)
    checkpoint_dir = run_dir / "checkpoints"
    metrics_path = run_dir / "metrics.jsonl"
    history_path = run_dir / "history.json"

    torch.manual_seed(int(training["seed"]))
    np.random.seed(int(training["seed"]))
    generator = torch.Generator(device = "cpu")
    generator.manual_seed(int(training["seed"]))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    mconfig = model_config(config)
    train_tokens = load_token_memmap(project_path(training["train_tokens_path"]), mconfig.vocab_size)
    val_tokens = load_token_memmap(project_path(training["val_tokens_path"]), mconfig.vocab_size)
    num_stages = args.num_stages or int(config.get("pipeline", {}).get("num_stages", torch.cuda.device_count()))
    resume_path = None
    if args.resume is not None:
        resume_path = project_path(args.resume)
    elif not args.no_auto_resume:
        resume_path = latest_checkpoint_path(run_dir)

    model = PipelineGPT(mconfig, num_stages)
    parameters = count_parameters(model)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr = float(training["learning_rate"]),
        betas = (float(training["beta1"]), float(training["beta2"])),
        weight_decay = float(training["weight_decay"]),
    )

    resume_checkpoint = None
    if resume_path is not None and resume_path.exists():
        resume_checkpoint = load_checkpoint(resume_path)
        model.load_state_dict(resume_checkpoint["model_state"])
        if resume_checkpoint.get("optimizer_state") is not None:
            optimizer.load_state_dict(resume_checkpoint["optimizer_state"])

    run_dir.mkdir(parents = True, exist_ok = True)
    checkpoint_dir.mkdir(parents = True, exist_ok = True)
    save_config(config, run_dir / "config.json")
    print("Run directory: %s" % run_dir)
    print("Pipeline stages: %d" % num_stages)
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
    save_optimizer_state = bool(training.get("save_optimizer_state", True))
    best_model_only = bool(training.get("best_model_only", False))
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
    with tqdm.tqdm(total = max_steps, initial = start_step, desc = "Pipeline training", unit = "step") as progress:
        for step in range(start_step + 1, max_steps + 1):
            step_start = time.time()
            lr = get_lr(step, training)
            for param_group in optimizer.param_groups:
                param_group["lr"] = lr
            optimizer.zero_grad(set_to_none = True)
            train_loss = 0.0
            for _ in range(grad_accum_steps):
                x, y = get_batch(train_tokens, batch_size, block_size, model.devices[0], generator = generator)
                with autocast_context(model.devices[0], dtype_name):
                    _, loss = model(x, y)
                    loss = loss / grad_accum_steps
                train_loss += float(loss.item()) * grad_accum_steps
                loss.backward()
            grad_clip = float(training["grad_clip"])
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            for device in model.devices:
                torch.cuda.synchronize(device)

            elapsed = time.time() - step_start
            train_loss_value = train_loss / grad_accum_steps
            tokens_per_second = tokens_per_step / max(1e-9, elapsed)
            should_eval = step == 1 or step % eval_interval == 0 or step == max_steps
            should_checkpoint = step % checkpoint_interval == 0 and step != max_steps

            if should_eval:
                val_loss = estimate_loss(model, val_tokens, batch_size, block_size, eval_iters, dtype_name, generator)
                mfu = estimate_mfu(tokens_per_second, parameters, num_stages, float(training.get("gpu_peak_tflops", 125.0)))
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
                    "parallelism": "pipeline",
                    "pipeline_stages": num_stages,
                    "pipeline_schedule": "sequential_layer_partition",
                    "estimated_mfu": mfu["estimated_mfu"],
                    "estimated_flops_per_second": mfu["estimated_flops_per_second"],
                }
                history.append(record)
                append_jsonl(record, metrics_path)
                write_json(history_path, history)
                progress.write("step %d | train %.4f | val %.4f | tok/s %.0f | mfu %.3f" % (step, train_loss_value, val_loss, tokens_per_second, record["estimated_mfu"]))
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
                        include_optimizer = not best_model_only,
                        update_latest = not best_model_only,
                    )

            completed_steps = step
            if should_checkpoint:
                save_checkpoint(
                    checkpoint_dir / ("ckpt_step_%08d.pt" % step),
                    model,
                    optimizer,
                    step,
                    config,
                    history,
                    best_val_loss,
                    include_optimizer = save_optimizer_state,
                    update_latest = True,
                )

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
        "parallelism": "pipeline",
        "pipeline_stages": num_stages,
        "model_parameters": parameters,
        "model_parameter_note": "Pipeline partition keeps the token embedding on the first stage and uses an untied output head on the last stage.",
    }
    save_checkpoint(
        checkpoint_dir / "final.pt",
        model,
        optimizer,
        completed_steps,
        config,
        history,
        best_val_loss,
        include_optimizer = save_optimizer_state,
        update_latest = True,
    )
    write_json(run_dir / "throughput.json", throughput)
    write_json(run_dir / "gpu_memory.json", gpu_memory_report(num_stages))
    final_record = history[-1] if history else {}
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
        "parallelism": "pipeline",
        "pipeline_stages": num_stages,
        "validation_loss": final_record.get("val_loss"),
        "validation_perplexity": final_record.get("perplexity"),
        "estimated_mfu": final_record.get("estimated_mfu"),
        "wall_clock_hours": wall_clock / 3600.0,
    }
    write_json(run_dir / "run_summary.json", summary)
    print(json.dumps(summary, indent = 2, sort_keys = True))


if __name__ == "__main__":
    main()
