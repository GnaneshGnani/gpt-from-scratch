import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import yaml


PROJECT_DIR = Path(__file__).resolve().parent.parent


DEFAULT_CONFIG = {
    "model": {
        "vocab_size": 30000,
        "block_size": 256,
        "n_layer": 6,
        "n_head": 6,
        "n_embd": 384,
        "dropout": 0.1,
        "position_embedding_type": "learned",
        "attention_backend": "manual",
    },
    "training": {
        "train_tokens_path": "data/tokens/fineweb_edu_train.bin",
        "val_tokens_path": "data/tokens/fineweb_edu_val.bin",
        "tokenizer_path": "artifacts/tokenizers/fineweb_edu_bpe_32k/tokenizer.json",
        "run_dir": None,
        "batch_size": 8,
        "gradient_accumulation_steps": 8,
        "max_steps": 1000,
        "learning_rate": 0.0003,
        "min_lr": 0.00003,
        "warmup_steps": 100,
        "weight_decay": 0.1,
        "beta1": 0.9,
        "beta2": 0.95,
        "grad_clip": 1.0,
        "eval_interval": 100,
        "eval_iters": 50,
        "checkpoint_interval": 500,
        "keep_last_checkpoints": 3,
        "dtype": "bfloat16",
        "compile": False,
        "gpu_peak_tflops": 125.0,
        "seed": 1337,
    },
}


def project_path(path):
    path = Path(path)
    if path.is_absolute():
        return path
    return PROJECT_DIR / path


def deep_update(base, updates):
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_raw_config(path):
    path = Path(path)
    text = path.read_text(encoding = "utf-8")
    if path.suffix in {".yaml", ".yml"}:
        return yaml.safe_load(text)
    return json.loads(text)


def load_config(path = None, overrides = None):
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path is not None:
        deep_update(config, load_raw_config(path))
    for override in overrides or []:
        apply_override(config, override)
    return config


def apply_override(config, override):
    if "=" not in override:
        raise ValueError("Override must contain one key/value separator: %s" % override)
    dotted_key, raw_value = override.split("=", 1)
    value = parse_value(raw_value)
    parts = dotted_key.split(".")
    target = config
    for part in parts[:-1]:
        target = target.setdefault(part, {})
    target[parts[-1]] = value


def parse_value(raw_value):
    try:
        return json.loads(raw_value)
    except ValueError:
        return raw_value


def namespace_from_dict(values):
    converted = {}
    for key, value in values.items():
        if isinstance(value, dict):
            converted[key] = namespace_from_dict(value)
        else:
            converted[key] = value
    return SimpleNamespace(**converted)


def model_config(config):
    return namespace_from_dict(config["model"])


def save_config(config, path):
    path = Path(path)
    path.parent.mkdir(parents = True, exist_ok = True)
    path.write_text(json.dumps(config, indent = 2, sort_keys = True), encoding = "utf-8")


def env_int(name, default):
    value = os.environ.get(name)
    return default if value is None else int(value)
