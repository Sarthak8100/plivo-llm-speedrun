"""Modern GPT with RMSNorm, RoPE, Multi-Query Attention (MQA), and weight tying.

Optimized for SPEED on CPU while staying under the 2M parameter cap.
Key speedups:
  - MQA: single shared Key/Value head across all query heads (less compute)
  - 4 SEPARATE blocks (not shared) — uses the param budget, same speed as baseline
  - n_embd=208: only slightly wider than the baseline 192, keeps training fast

evaluate.py rebuilds the model from saved config — keep Config attributes in sync.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class Config:
    vocab_size = 256      # overridden by tokenizer at train time
    block_size = 128
    n_layer = 4
    n_head = 4            # 208 / 4 = 52 head_dim
    n_embd = 208
    dropout = 0.0
    tie_weights = True


# ---------------------------------------------------------------------------
# RMSNorm — faster than LayerNorm, no mean-centering
# ---------------------------------------------------------------------------
class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        norm = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return x * norm * self.weight


# ---------------------------------------------------------------------------
# Rotary Positional Embeddings (RoPE) — no learned parameters
# ---------------------------------------------------------------------------
def precompute_rope_freqs(head_dim, max_len, theta=10000.0):
    freqs = 1.0 / (theta ** (torch.arange(0, head_dim, 2).float() / head_dim))
    t = torch.arange(max_len).float()
    freqs = torch.outer(t, freqs)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    """Apply rotary embeddings to x of shape (B, n_head, T, head_dim)."""
    T = x.size(2)
    cos = cos[:T].unsqueeze(0).unsqueeze(0)
    sin = sin[:T].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., :x.size(-1) // 2], x[..., x.size(-1) // 2:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


# ---------------------------------------------------------------------------
# Multi-Query Attention (MQA): full Q heads, single shared K and V head
# ---------------------------------------------------------------------------
class SelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        # MQA: full multi-head queries, single-head key & value
        self.q_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.k_proj = nn.Linear(cfg.n_embd, self.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.n_embd, self.head_dim, bias=False)
        self.out_proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)
        self.drop = nn.Dropout(cfg.dropout)
        # precompute RoPE frequencies (buffers, NOT parameters)
        cos, sin = precompute_rope_freqs(self.head_dim, cfg.block_size)
        self.register_buffer('rope_cos', cos)
        self.register_buffer('rope_sin', sin)

    def forward(self, x):
        B, T, C = x.shape
        # queries: full multi-head
        q = self.q_proj(x).view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        # keys & values: single head, broadcast across all query heads
        k = self.k_proj(x).view(B, T, 1, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, 1, self.head_dim).transpose(1, 2)
        # apply RoPE
        q = apply_rope(q, self.rope_cos, self.rope_sin)
        k = apply_rope(k, self.rope_cos, self.rope_sin)
        # expand k, v to match number of query heads
        k = k.expand(-1, self.n_head, -1, -1)
        v = v.expand(-1, self.n_head, -1, -1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, C)
        return self.drop(self.out_proj(y))


# ---------------------------------------------------------------------------
# Transformer Block
# ---------------------------------------------------------------------------
class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = SelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        hidden_dim = 4 * cfg.n_embd
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, hidden_dim, bias=False), nn.GELU(),
            nn.Linear(hidden_dim, cfg.n_embd, bias=False),
            nn.Dropout(cfg.dropout))

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


# ---------------------------------------------------------------------------
# GPT Model — 4 separate blocks (no sharing), fast on CPU
# ---------------------------------------------------------------------------
class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        # No positional embedding — RoPE handles position inside attention
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = RMSNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight
        self.apply(self._init)

    def _init(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.drop(self.tok_emb(idx))
        for blk in self.blocks:
            x = blk(x)
        logits = self.head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.reshape(-1))
        return logits, loss

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
