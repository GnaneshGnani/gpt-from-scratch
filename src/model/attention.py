import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend
from torch.nn.attention import sdpa_kernel


def rotate_half(x):
    even = x[..., ::2]
    odd = x[..., 1::2]
    return torch.stack((-odd, even), dim = -1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, dropout, position_embedding_type = "learned", attention_backend = "manual"):
        super().__init__()
        if n_embd % n_head != 0:
            raise ValueError("n_embd must be divisible by n_head")

        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.position_embedding_type = position_embedding_type
        self.attention_backend = attention_backend
        if self.attention_backend not in {"manual", "sdpa", "flash"}:
            raise ValueError("attention_backend must be 'manual', 'sdpa', or 'flash'")
        if self.position_embedding_type == "rope" and self.head_dim % 2 != 0:
            raise ValueError("RoPE requires an even attention head dimension")

        self.q_proj = nn.Linear(n_embd, n_embd)
        self.k_proj = nn.Linear(n_embd, n_embd)
        self.v_proj = nn.Linear(n_embd, n_embd)
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = dropout

        if self.position_embedding_type == "rope":
            inv_freq = 1.0 / (10000.0 ** (torch.arange(0, self.head_dim, 2).float() / self.head_dim))
            self.register_buffer("rope_inv_freq", inv_freq, persistent = False)

    def apply_rope(self, q, k):
        seq_len = q.size(-2)
        positions = torch.arange(seq_len, device = q.device, dtype = self.rope_inv_freq.dtype)
        freqs = torch.outer(positions, self.rope_inv_freq)
        cos = torch.repeat_interleave(freqs.cos(), 2, dim = -1).to(dtype = q.dtype)
        sin = torch.repeat_interleave(freqs.sin(), 2, dim = -1).to(dtype = q.dtype)
        cos = cos[None, None, :, :]
        sin = sin[None, None, :, :]
        return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)

    def forward(self, x):
        batch_size, seq_len, n_embd = x.shape
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        q = q.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.n_head, self.head_dim).transpose(1, 2)

        if self.position_embedding_type == "rope":
            q, k = self.apply_rope(q, k)

        if self.attention_backend == "flash":
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                y = F.scaled_dot_product_attention(
                    q,
                    k,
                    v,
                    attn_mask = None,
                    dropout_p = self.dropout if self.training else 0.0,
                    is_causal = True,
                )
        elif self.attention_backend == "sdpa":
            y = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask = None,
                dropout_p = self.dropout if self.training else 0.0,
                is_causal = True,
            )
        else:
            scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
            causal_mask = torch.ones(seq_len, seq_len, device = x.device, dtype = torch.bool).tril()
            scores = scores.masked_fill(~causal_mask[None, None, :, :], float("-inf"))
            weights = F.softmax(scores, dim = -1)
            weights = F.dropout(weights, p = self.dropout, training = self.training)
            y = weights @ v
        y = y.transpose(1, 2).contiguous().view(batch_size, seq_len, n_embd)
        return self.proj(y)
