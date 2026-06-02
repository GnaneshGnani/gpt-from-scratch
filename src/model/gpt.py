import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


from model.transformer import Block


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.block_size = int(config.block_size)
        self.vocab_size = int(config.vocab_size)
        self.position_embedding_type = getattr(config, "position_embedding_type", "learned")
        self.attention_backend = getattr(config, "attention_backend", "manual")
        self.activation_checkpointing = bool(getattr(config, "activation_checkpointing", False))
        if self.position_embedding_type not in {"learned", "rope"}:
            raise ValueError("position_embedding_type must be 'learned' or 'rope'")

        self.token_embedding = nn.Embedding(config.vocab_size, config.n_embd)
        if self.position_embedding_type == "learned":
            self.position_embedding = nn.Embedding(config.block_size, config.n_embd)
        else:
            self.position_embedding = None
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([
            Block(
                config.n_embd,
                config.n_head,
                config.dropout,
                position_embedding_type = self.position_embedding_type,
                attention_backend = self.attention_backend,
            )
            for _ in range(config.n_layer)
        ])
        self.ln_f = nn.LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias = False)
        self.lm_head.weight = self.token_embedding.weight

        self.apply(self._init_weights)
        for name, param in self.named_parameters():
            if name.endswith("attn.proj.weight"):
                torch.nn.init.normal_(
                    param,
                    mean = 0.0,
                    std = 0.02 / math.sqrt(2 * config.n_layer),
                )

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean = 0.0, std = 0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean = 0.0, std = 0.02)

    def load_state_dict(self, state_dict, strict = True, assign = False):
        state_dict = convert_legacy_attention_state_dict(state_dict)
        try:
            return super().load_state_dict(state_dict, strict = strict, assign = assign)
        except TypeError:
            return super().load_state_dict(state_dict, strict = strict)

    def forward(self, idx, targets = None):
        batch_size, seq_len = idx.shape
        if seq_len > self.block_size:
            raise ValueError("Cannot forward sequence of length %d, block size is %d" % (seq_len, self.block_size))

        x = self.token_embedding(idx)
        if self.position_embedding is not None:
            pos = torch.arange(0, seq_len, dtype = torch.long, device = idx.device)
            x = x + self.position_embedding(pos)[None, :, :]
        x = self.drop(x)
        for block in self.blocks:
            if self.activation_checkpointing and self.training:
                x = checkpoint(block, x, use_reentrant = False)
            else:
                x = block(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1),
            )
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature = 1.0, top_k = None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits, _ = self(idx_cond)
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


def convert_legacy_attention_state_dict(state_dict):
    converted = dict(state_dict)
    legacy_keys = [key for key in list(converted) if key.endswith(".attn.qkv.weight")]
    for weight_key in legacy_keys:
        prefix = weight_key[:-len("qkv.weight")]
        bias_key = prefix + "qkv.bias"
        weight = converted.pop(weight_key)
        q_weight, k_weight, v_weight = weight.chunk(3, dim = 0)
        converted[prefix + "q_proj.weight"] = q_weight
        converted[prefix + "k_proj.weight"] = k_weight
        converted[prefix + "v_proj.weight"] = v_weight
        if bias_key in converted:
            bias = converted.pop(bias_key)
            q_bias, k_bias, v_bias = bias.chunk(3, dim = 0)
            converted[prefix + "q_proj.bias"] = q_bias
            converted[prefix + "k_proj.bias"] = k_bias
            converted[prefix + "v_proj.bias"] = v_bias
    return converted
