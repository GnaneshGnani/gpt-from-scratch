import torch

from config import namespace_from_dict
from model.gpt import GPT


def test_gpt_forward_shapes_and_loss():
    config = namespace_from_dict({
        "vocab_size": 64,
        "block_size": 16,
        "n_layer": 1,
        "n_head": 2,
        "n_embd": 16,
        "dropout": 0.0,
    })
    model = GPT(config)
    idx = torch.randint(0, config.vocab_size, (2, config.block_size))
    logits, loss = model(idx, idx)

    assert logits.shape == (2, config.block_size, config.vocab_size)
    assert torch.isfinite(loss)


def test_gpt_rope_forward_shapes_and_loss():
    config = namespace_from_dict({
        "vocab_size": 64,
        "block_size": 16,
        "n_layer": 1,
        "n_head": 2,
        "n_embd": 16,
        "dropout": 0.0,
        "position_embedding_type": "rope",
    })
    model = GPT(config)
    idx = torch.randint(0, config.vocab_size, (2, config.block_size))
    logits, loss = model(idx, idx)

    assert logits.shape == (2, config.block_size, config.vocab_size)
    assert torch.isfinite(loss)


def test_legacy_qkv_checkpoint_loads_into_split_projections():
    config = namespace_from_dict({
        "vocab_size": 64,
        "block_size": 16,
        "n_layer": 1,
        "n_head": 2,
        "n_embd": 16,
        "dropout": 0.0,
    })
    model = GPT(config)
    state = model.state_dict()
    prefix = "blocks.0.attn."
    legacy_state = dict(state)
    legacy_state[prefix + "qkv.weight"] = torch.cat([
        state[prefix + "q_proj.weight"],
        state[prefix + "k_proj.weight"],
        state[prefix + "v_proj.weight"],
    ], dim = 0)
    legacy_state[prefix + "qkv.bias"] = torch.cat([
        state[prefix + "q_proj.bias"],
        state[prefix + "k_proj.bias"],
        state[prefix + "v_proj.bias"],
    ], dim = 0)
    for name in ["q_proj", "k_proj", "v_proj"]:
        legacy_state.pop(prefix + name + ".weight")
        legacy_state.pop(prefix + name + ".bias")
    new_model = GPT(config)

    new_model.load_state_dict(legacy_state)
