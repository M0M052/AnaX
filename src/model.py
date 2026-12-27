from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ModelConfig:
    vocab_size: int = 263
    d_model: int = 64
    n_layers: int = 1
    n_heads: int = 4
    n_kv_heads: int = 2
    d_ff: int = 128
    n_experts: int = 6
    top_k: int = 2
    max_seq_len: int = 256

    @property
    def head_dim(self):
        return self.d_model // self.n_heads


PRESETS = {
    "tiny": ModelConfig(),
    "medium": ModelConfig(
        d_model=256,
        n_layers=8,
        n_heads=4,
        n_kv_heads=2,
        d_ff=640,
        n_experts=6,
        top_k=2,
        max_seq_len=512,
    ),
    "small": ModelConfig(
        d_model=512,
        n_layers=8,
        n_heads=8,
        n_kv_heads=2,
        d_ff=1024,
        n_experts=6,
        top_k=2,
        max_seq_len=1024,
    ),
}


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight).to(dtype)


class RoPE(nn.Module):
    def __init__(self, head_dim, max_seq_len):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.register_buffer("cos", torch.empty(0), persistent=False)
        self.register_buffer("sin", torch.empty(0), persistent=False)
        self.extend(max_seq_len)

    def extend(self, seq_len):
        freqs = torch.outer(torch.arange(seq_len).float(), self.inv_freq)
        self.cos = freqs.cos()
        self.sin = freqs.sin()

    def forward(self, x):
        seq_len = x.shape[-2]
        if seq_len > self.cos.shape[0]:
            self.extend(seq_len)
        cos = self.cos[:seq_len][None, None]
        sin = self.sin[:seq_len][None, None]
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out_even = x_even * cos - x_odd * sin
        out_odd = x_even * sin + x_odd * cos
        return torch.stack([out_even, out_odd], dim=-1).flatten(-2)


class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_heads = config.n_heads
        self.n_kv_heads = config.n_kv_heads
        self.head_dim = config.head_dim
        self.q_proj = nn.Linear(config.d_model, config.n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.d_model, config.n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(config.d_model, config.d_model, bias=False)
        self.rope = RoPE(self.head_dim, config.max_seq_len)

    def forward(self, x):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = self.rope(q)
        k = self.rope(k)
        if self.n_kv_heads != self.n_heads:
            reps = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(reps, dim=1)
            v = v.repeat_interleave(reps, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        return self.out_proj(y)


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        self.w1 = nn.Linear(d_model, d_ff, bias=False)
        self.w2 = nn.Linear(d_model, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x):
        return self.w3(F.silu(self.w1(x)) * self.w2(x))


class MoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.n_experts = config.n_experts
        self.top_k = config.top_k
        self.router = nn.Linear(config.d_model, config.n_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLU(config.d_model, config.d_ff) for _ in range(config.n_experts)]
        )

    def forward(self, x):
        probs = F.softmax(self.router(x), dim=-1)
        top_values, top_indices = probs.topk(self.top_k, dim=-1)
        gates = top_values / top_values.sum(-1, keepdim=True).clamp_min(1e-9)
        full_gates = torch.zeros_like(probs).scatter_(-1, top_indices, gates)
        out = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            out = out + full_gates[..., e : e + 1] * expert(x)
        importance = probs.mean(dim=(0, 1))
        occupancy = F.one_hot(probs.argmax(-1), self.n_experts).float().mean(dim=(0, 1))
        aux = self.n_experts * (importance * occupancy).sum()
        return out, aux


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.norm1 = RMSNorm(config.d_model)
        self.attn = GroupedQueryAttention(config)
        self.norm2 = RMSNorm(config.d_model)
        self.moe = MoE(config)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        h, aux = self.moe(self.norm2(x))
        return x + h, aux


class PersonaMoE(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.token_emb = nn.Embedding(config.vocab_size, config.d_model)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layers)])
        self.norm = RMSNorm(config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self.lm_head.weight = self.token_emb.weight
        nn.init.normal_(self.token_emb.weight, std=0.02)

    def forward(self, input_ids):
        x = self.token_emb(input_ids)
        aux = x.new_zeros(())
        for block in self.blocks:
            x, layer_aux = block(x)
            aux = aux + layer_aux
        return self.lm_head(self.norm(x)), aux / self.config.n_layers

    @torch.no_grad()
    def generate(self, input_ids, max_new_tokens, temperature=1.0, stop_id=None, allowed_ids=None):
        self.eval()
        mask = None
        if allowed_ids is not None:
            mask = torch.full((self.config.vocab_size,), float("-inf"), device=input_ids.device)
            mask[torch.tensor(list(allowed_ids), dtype=torch.long, device=input_ids.device)] = 0.0
        for _ in range(max_new_tokens):
            logits, _ = self.forward(input_ids[:, - self.config.max_seq_len :])
            next_logits = logits[:, -1] / max(temperature, 1e-5)
            if mask is not None:
                next_logits = next_logits + mask
            next_id = torch.multinomial(F.softmax(next_logits, dim=-1), num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)
            if stop_id is not None and bool((next_id == stop_id).all()):
                break
        return input_ids

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def config_from_preset(name, vocab_size):
    config = asdict(PRESETS[name])
    config["vocab_size"] = vocab_size
    return ModelConfig(**config)
