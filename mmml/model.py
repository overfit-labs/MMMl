"""MMMl — декодер-трансформер в стиле Llama, написанный с нуля.

RMSNorm → self-attention (RoPE, GQA) → RMSNorm → SwiGLU MLP, pre-norm, без bias.
Имена параметров совпадают с HF `LlamaForCausalLM`, а RoPE — с его соглашением
(rotate_half). Поэтому веса из safetensors открываются в transformers, а при
экспорте в GGUF достаточно стандартной перестановки Q/K (см. export.py).
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int
    dim: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_dim: int
    max_seq_len: int = 512
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    @property
    def head_dim(self) -> int:
        return self.dim // self.n_heads

    def __post_init__(self):
        assert self.dim % self.n_heads == 0, "dim должно делиться на n_heads"
        assert self.n_heads % self.n_kv_heads == 0, "n_heads должно делиться на n_kv_heads"
        assert self.head_dim % 2 == 0, "head_dim должен быть чётным (RoPE)"

    def to_dict(self) -> dict:
        return asdict(self)


# Пресеты. vocab_size подставляется из токенизатора.
PRESETS: dict[str, dict] = {
    # для тестов и быстрой проверки
    "nano": dict(dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=192),
    # обучается в контейнере на CPU
    "tiny": dict(dim=256, n_layers=6, n_heads=8, n_kv_heads=4, ffn_dim=768),
    "small": dict(dim=512, n_layers=8, n_heads=8, n_kv_heads=4, ffn_dim=1536),
    # ~1.51 млрд параметров: обучается на одной NVIDIA с 16 ГБ
    # (bf16-веса + 8-битный AdamW + gradient checkpointing, см. scripts/train_1.5b_16gb.sh)
    "1.5b": dict(dim=2048, n_layers=32, n_heads=16, n_kv_heads=8, ffn_dim=5632, max_seq_len=1024),
    # целевая модель (~2.01 млрд параметров): GPU от 24 ГБ (bf16 + adamw8bit) или 40 ГБ (fp32 AdamW)
    "2b": dict(dim=2048, n_layers=40, n_heads=16, n_kv_heads=8, ffn_dim=6144, max_seq_len=1024),
}


def make_config(preset: str, vocab_size: int, **overrides) -> ModelConfig:
    if preset not in PRESETS:
        raise ValueError(f"неизвестный пресет {preset!r}; есть: {', '.join(PRESETS)}")
    return ModelConfig(vocab_size=vocab_size, **{**PRESETS[preset], **overrides})


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_cache(cfg: ModelConfig, device=None) -> tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, device=device).float() / cfg.head_dim))
    t = torch.arange(cfg.max_seq_len, device=device).float()
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)          # [T, head_dim]
    return emb.cos(), emb.sin()


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]; cos/sin: [T, D]
    return (x * cos + _rotate_half(x) * sin).to(x.dtype)


class KVCache:
    """Предвыделенный KV-кэш для генерации."""

    def __init__(self, cfg: ModelConfig, batch: int, max_len: int, device, dtype):
        shape = (batch, cfg.n_kv_heads, max_len, cfg.head_dim)
        self.k = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]
        self.v = [torch.zeros(shape, device=device, dtype=dtype) for _ in range(cfg.n_layers)]


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        hd = cfg.head_dim
        self.q_proj = nn.Linear(cfg.dim, cfg.n_heads * hd, bias=False)
        self.k_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * hd, bias=False)
        self.v_proj = nn.Linear(cfg.dim, cfg.n_kv_heads * hd, bias=False)
        self.o_proj = nn.Linear(cfg.n_heads * hd, cfg.dim, bias=False)

    def forward(self, x, cos, sin, start_pos: int = 0, cache: KVCache | None = None, layer: int = 0):
        B, T, _ = x.shape
        hd = self.cfg.head_dim
        q = self.q_proj(x).view(B, T, self.cfg.n_heads, hd).transpose(1, 2)
        k = self.k_proj(x).view(B, T, self.cfg.n_kv_heads, hd).transpose(1, 2)
        v = self.v_proj(x).view(B, T, self.cfg.n_kv_heads, hd).transpose(1, 2)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if cache is not None:
            cache.k[layer][:B, :, start_pos:start_pos + T] = k
            cache.v[layer][:B, :, start_pos:start_pos + T] = v
            k = cache.k[layer][:B, :, :start_pos + T]
            v = cache.v[layer][:B, :, :start_pos + T]

        if T == 1:            # шаг генерации: видим весь кэш
            out = F.scaled_dot_product_attention(q, k, v, enable_gqa=True)
        elif start_pos == 0:  # обычный каузальный проход
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        else:                 # кусок поверх кэша
            i = torch.arange(T, device=x.device)[:, None] + start_pos
            j = torch.arange(start_pos + T, device=x.device)[None, :]
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=j <= i, enable_gqa=True)
        return self.o_proj(out.transpose(1, 2).reshape(B, T, -1))


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.gate_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.up_proj = nn.Linear(cfg.dim, cfg.ffn_dim, bias=False)
        self.down_proj = nn.Linear(cfg.ffn_dim, cfg.dim, bias=False)

    def forward(self, x):
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.self_attn = Attention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.dim, cfg.norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, x, cos, sin, start_pos=0, cache=None, layer=0):
        x = x + self.self_attn(self.input_layernorm(x), cos, sin, start_pos, cache, layer)
        return x + self.mlp(self.post_attention_layernorm(x))


class Backbone(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.norm = RMSNorm(cfg.dim, cfg.norm_eps)


class MMMl(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.model = Backbone(cfg)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        cos, sin = rope_cache(cfg)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.gradient_checkpointing = False
        self.apply(self._init_weights)
        # остаточные проекции масштабируем, чтобы глубокая сеть стартовала устойчиво
        for name, p in self.named_parameters():
            if name.endswith(("o_proj.weight", "down_proj.weight")):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * cfg.n_layers))

    @staticmethod
    def _init_weights(m: nn.Module):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None,
                start_pos: int = 0, cache: KVCache | None = None):
        B, T = idx.shape
        if start_pos + T > self.cfg.max_seq_len:
            raise ValueError(f"длина {start_pos + T} больше max_seq_len={self.cfg.max_seq_len}")
        x = self.model.embed_tokens(idx)
        cos = self.rope_cos[start_pos:start_pos + T].to(x.dtype)
        sin = self.rope_sin[start_pos:start_pos + T].to(x.dtype)
        for i, block in enumerate(self.model.layers):
            if self.gradient_checkpointing and self.training:
                x = checkpoint(block, x, cos, sin, use_reentrant=False)
            else:
                x = block(x, cos, sin, start_pos, cache, i)
        x = self.model.norm(x)
        if targets is None:
            return self.lm_head(x)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100)
        return logits, loss

    # --- генерация ---------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompts: torch.Tensor, max_new_tokens: int, eos_id: int,
                 temperature: float = 0.0) -> torch.Tensor:
        """prompts: [B, T] одинаковой длины (без паддинга). Возвращает только
        сгенерированные токены [B, ≤max_new_tokens]; после EOS идёт EOS."""
        B, T = prompts.shape
        max_new_tokens = min(max_new_tokens, self.cfg.max_seq_len - T)
        p = next(self.parameters())
        cache = KVCache(self.cfg, B, T + max_new_tokens, p.device, p.dtype)
        logits = self(prompts, start_pos=0, cache=cache)[:, -1]
        out = []
        done = torch.zeros(B, dtype=torch.bool, device=prompts.device)
        pos = T
        for _ in range(max_new_tokens):
            if temperature > 0:
                nxt = torch.multinomial(F.softmax(logits.float() / temperature, -1), 1).squeeze(1)
            else:
                nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, eos_id), nxt)
            out.append(nxt)
            done |= nxt == eos_id
            if done.all() or pos >= T + max_new_tokens:
                break
            logits = self(nxt[:, None], start_pos=pos, cache=cache)[:, -1]
            pos += 1
        return torch.stack(out, 1)
