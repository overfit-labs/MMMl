"""Сохранение/загрузка модели в формате safetensors.

Каталог модели:
    model.safetensors  — веса (имена как в HF LlamaForCausalLM)
    config.json        — конфиг, совместимый с transformers.LlamaConfig (+ блок "mmml")
    tokenizer.json     — словарь MMMl
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file

from .model import MMMl, ModelConfig, rope_cache
from .tokenizer import MathTokenizer

DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}


def hf_config(cfg: ModelConfig, tok: MathTokenizer, dtype: str, extra: dict | None = None) -> dict:
    return {
        "architectures": ["LlamaForCausalLM"],
        "model_type": "llama",
        "vocab_size": cfg.vocab_size,
        "hidden_size": cfg.dim,
        "intermediate_size": cfg.ffn_dim,
        "num_hidden_layers": cfg.n_layers,
        "num_attention_heads": cfg.n_heads,
        "num_key_value_heads": cfg.n_kv_heads,
        "head_dim": cfg.head_dim,
        "max_position_embeddings": cfg.max_seq_len,
        "rms_norm_eps": cfg.norm_eps,
        "rope_theta": cfg.rope_theta,
        "hidden_act": "silu",
        "attention_bias": False,
        "mlp_bias": False,
        "tie_word_embeddings": False,
        "bos_token_id": tok.bos_id,
        "eos_token_id": tok.eos_id,
        "pad_token_id": tok.pad_id,
        "torch_dtype": dtype,
        "mmml": {"name": "MMMl", "model": cfg.to_dict(), **(extra or {})},
    }


def save_model(model: MMMl, tok: MathTokenizer, out_dir: str | Path, dtype: str = "float32",
               extra: dict | None = None) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sd = {k: v.detach().to("cpu", DTYPES[dtype]).contiguous() for k, v in model.state_dict().items()}
    save_file(sd, str(out / "model.safetensors"), metadata={"format": "pt", "model": "MMMl"})
    cfg = hf_config(model.cfg, tok, dtype, extra)
    (out / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    tok.save(out / "tokenizer.json")
    return out


def load_config(model_dir: str | Path) -> tuple[ModelConfig, dict]:
    raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    return ModelConfig(**raw["mmml"]["model"]), raw


def pick_device(device: str = "auto") -> tuple[str, "torch.dtype | None"]:
    """auto → cuda (в bf16), если есть видеокарта, иначе cpu (в fp32)."""
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    return device, (torch.bfloat16 if device.startswith("cuda") else None)


def load_model(model_dir: str | Path, device: str | torch.device = "cpu",
               dtype: torch.dtype | None = None) -> tuple[MMMl, MathTokenizer]:
    model_dir = Path(model_dir)
    cfg, _ = load_config(model_dir)
    tok = MathTokenizer.load(model_dir / "tokenizer.json")
    with torch.device("meta"):
        model = MMMl(cfg)
    sd = load_file(str(model_dir / "model.safetensors"))
    model = model.to_empty(device=device)
    model.load_state_dict(sd, strict=True)
    if dtype is not None:
        model = model.to(dtype)
    # буферы RoPE не хранятся в файле — пересчитываем (в float32)
    model.rope_cos, model.rope_sin = rope_cache(cfg, device=device)
    return model.eval(), tok
