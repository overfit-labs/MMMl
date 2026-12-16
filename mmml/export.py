"""Экспорт MMMl: safetensors → GGUF (llama.cpp) и пересохранение safetensors в другом типе.

    python -m mmml.export --model runs/tiny/final --gguf models/mmml-tiny-f16.gguf --outtype f16
    python -m mmml.export --model runs/tiny/final --safetensors models/mmml-tiny --dtype float32

В GGUF модель записывается как архитектура `llama`, поэтому её запускает
стандартный llama.cpp (llama-cli, llama-server, llama-cpp-python, LM Studio, Ollama …).

Токенизатор — unigram (`tokenizer.ggml.model = t5`, как у T5): llama.cpp разбивает текст
по словарю алгоритмом Витерби, поэтому имена функций (sin, arctg …) остаются цельными
токенами без «промежуточных» кусков, а незнакомые символы превращаются в ⁇, а не роняют
токенизатор. Пробел хранится как «▁», перевод строки — как «\n».

Токены размышления ⟨ и ⟩ в GGUF подписаны как <think> и </think>: эту разметку понимают
LM Studio, llama.cpp (reasoning_content, --reasoning off), Open WebUI и др. Внутри модели
это по-прежнему один служебный токен.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from safetensors import safe_open

from .checkpoint import load_config
from .tokenizer import SPACE, MathTokenizer

THINK_START, THINK_END = "<think>", "</think>"

# Chat-шаблон (llama-cli, llama-server /v1/chat/completions, LM Studio, llama-cpp-python).
# * MMMl — калькулятор: в промпт идёт только текущий вопрос (последнее сообщение
#   пользователя), без ролей и служебного текста — в словаре нет букв.
# * Ответ ассистента на текущий вопрос (продолжение, анализ шаблона в llama.cpp)
#   рендерится как <think>размышление</think>\nответ — по нему llama.cpp находит разметку
#   размышления и выделяет её в reasoning_content.
# * Размышление отключается: enable_thinking=false (llama.cpp: --reasoning off,
#   chat_template_kwargs) или «/no_think» в тексте вопроса. Тогда в промпт подставляется
#   пустое <think></think> и модель сразу пишет ответ.
# * BOS «⊢» стоит в шаблоне явно: llama.cpp его срезает и добавляет при токенизации,
#   а llama-cpp-python берёт BOS только из шаблона.
# * «2+2=» и «2+2?»: знак в конце убирается; × − ÷ · приводятся к * - / *.
CHAT_TEMPLATE = (
    "{%- set ns = namespace(last=-1, think=true) -%}"
    "{%- if enable_thinking is defined and enable_thinking is false -%}{%- set ns.think = false -%}{%- endif -%}"
    "{%- for m in messages -%}{%- if m['role'] == 'user' -%}{%- set ns.last = loop.index0 -%}{%- endif -%}{%- endfor -%}"
    "{%- for m in messages -%}"
    "{%- if loop.index0 == ns.last -%}"
    "{%- set q = m['content'] -%}"
    "{%- if '/no_think' in q -%}{%- set ns.think = false -%}{%- endif -%}"
    "{%- set q = q | replace('/no_think', '') | replace('/think', '') | replace('×', '*') | replace('·', '*')"
    " | replace('−', '-') | replace('÷', '/') | trim -%}"
    "{%- if q.endswith('?') -%}{%- set q = q[:-1] | trim -%}{%- endif -%}"
    "{%- if q.endswith('=') -%}{%- set q = q[:-1] | trim -%}{%- endif -%}"
    "{{- bos_token -}}{{- q -}}"
    "{%- elif loop.index0 > ns.last and m['role'] == 'assistant' -%}"
    "{{- '" + THINK_START + "' -}}"
    "{%- if m['reasoning_content'] is defined and m['reasoning_content'] -%}{{- m['reasoning_content'] | trim -}}{%- endif -%}"
    "{{- '" + THINK_END + "\\n' -}}{{- m['content'] | trim -}}{{- eos_token -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt and not ns.think -%}{{- '" + THINK_START + THINK_END + "\\n' -}}{%- endif -%}"
)

# Калькулятор должен быть детерминированным: жадная генерация по умолчанию.
# llama.cpp берёт эти значения, если пользователь не задал --temp/--top-k сам.
SAMPLING_DEFAULTS = {
    "general.sampling.temp": 0.0,
    "general.sampling.top_k": 1,
    "general.sampling.top_p": 1.0,
    "general.sampling.min_p": 0.0,
    "general.sampling.penalty_repeat": 1.0,
}

OUTTYPES = {
    "f32": ("F32", "ALL_F32"),
    "f16": ("F16", "MOSTLY_F16"),
    "bf16": ("BF16", "MOSTLY_BF16"),
    "q8_0": ("Q8_0", "MOSTLY_Q8_0"),
}


def permute_qk(w: np.ndarray, n_head: int) -> np.ndarray:
    """HF-раскладка RoPE (половинки) → раскладка GGML (чередование пар).
    Та же перестановка, что в convert_hf_to_gguf.py из llama.cpp."""
    return (w.reshape(n_head, 2, w.shape[0] // n_head // 2, *w.shape[1:])
            .swapaxes(1, 2)
            .reshape(w.shape))


def gguf_tensor_name(name: str) -> str:
    table = {
        "model.embed_tokens.weight": "token_embd.weight",
        "model.norm.weight": "output_norm.weight",
        "lm_head.weight": "output.weight",
    }
    if name in table:
        return table[name]
    parts = name.split(".")          # model.layers.{i}.<module>...
    assert parts[:2] == ["model", "layers"], name
    i, rest = parts[2], ".".join(parts[3:])
    sub = {
        "input_layernorm.weight": "attn_norm.weight",
        "self_attn.q_proj.weight": "attn_q.weight",
        "self_attn.k_proj.weight": "attn_k.weight",
        "self_attn.v_proj.weight": "attn_v.weight",
        "self_attn.o_proj.weight": "attn_output.weight",
        "post_attention_layernorm.weight": "ffn_norm.weight",
        "mlp.gate_proj.weight": "ffn_gate.weight",
        "mlp.up_proj.weight": "ffn_up.weight",
        "mlp.down_proj.weight": "ffn_down.weight",
    }[rest]
    return f"blk.{i}.{sub}"


def gguf_vocab(tok: MathTokenizer) -> tuple[list[str], list[float], list[int]]:
    import gguf
    T = gguf.TokenType
    tokens, scores, types = [], [], []
    for i, s in enumerate(tok.vocab):
        if i == tok.think_open_id:
            tokens.append(THINK_START); types.append(T.USER_DEFINED)
        elif i == tok.think_close_id:
            tokens.append(THINK_END); types.append(T.USER_DEFINED)
        elif i == tok.unk_id:
            tokens.append(s); types.append(T.UNKNOWN)
        elif i in tok.special_ids:
            tokens.append(s); types.append(T.CONTROL)
        else:
            tokens.append("▁" if s == SPACE else s); types.append(T.NORMAL)
        scores.append(-1.0)        # равные веса: Витерби выбирает разбиение из наименьшего числа токенов
    return tokens, scores, types


def export_gguf(model_dir: str | Path, out_path: str | Path, outtype: str = "f16") -> Path:
    import gguf

    model_dir, out_path = Path(model_dir), Path(out_path)
    cfg, raw = load_config(model_dir)
    tok = MathTokenizer.load(model_dir / "tokenizer.json")
    qname, ftype = OUTTYPES[outtype]
    qtype = getattr(gguf.GGMLQuantizationType, qname)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    w = gguf.GGUFWriter(str(out_path), arch="llama")
    w.add_name("MMMl")
    w.add_description("MMMl — Math M. Model (!Large): математическая модель с размышлением <think>…</think>")
    w.add_context_length(cfg.max_seq_len)
    w.add_embedding_length(cfg.dim)
    w.add_block_count(cfg.n_layers)
    w.add_feed_forward_length(cfg.ffn_dim)
    w.add_head_count(cfg.n_heads)
    w.add_head_count_kv(cfg.n_kv_heads)
    w.add_rope_dimension_count(cfg.head_dim)
    w.add_rope_freq_base(cfg.rope_theta)
    w.add_layer_norm_rms_eps(cfg.norm_eps)
    w.add_vocab_size(cfg.vocab_size)
    w.add_file_type(getattr(gguf.LlamaFileType, ftype))

    tokens, scores, types = gguf_vocab(tok)
    w.add_tokenizer_model("t5")
    w.add_token_list(tokens)
    w.add_token_scores(scores)
    w.add_token_types(types)
    w.add_bos_token_id(tok.bos_id)
    w.add_eos_token_id(tok.eos_id)
    w.add_pad_token_id(tok.pad_id)
    w.add_unk_token_id(tok.unk_id if tok.unk_id is not None else tok.pad_id)
    w.add_add_bos_token(True)
    w.add_add_eos_token(False)
    w.add_add_space_prefix(False)
    w.add_remove_extra_whitespaces(False)
    w.add_chat_template(CHAT_TEMPLATE)
    for key, value in SAMPLING_DEFAULTS.items():
        if isinstance(value, int):
            w.add_int32(key, value)
        else:
            w.add_float32(key, value)

    # по одному тензору: веса могут быть в bf16 (numpy его не знает) и занимать гигабайты
    st = safe_open(str(model_dir / "model.safetensors"), framework="pt")
    for name in st.keys():
        arr = st.get_tensor(name).float().numpy()
        if name.endswith("q_proj.weight"):
            arr = permute_qk(arr, cfg.n_heads)
        elif name.endswith("k_proj.weight"):
            arr = permute_qk(arr, cfg.n_kv_heads)
        new = gguf_tensor_name(name)
        if arr.ndim == 1 or qtype == gguf.GGMLQuantizationType.F32:
            w.add_tensor(new, arr)                           # нормы всегда в F32
        elif qtype == gguf.GGMLQuantizationType.F16:
            w.add_tensor(new, arr.astype(np.float16))
        else:
            w.add_tensor(new, gguf.quants.quantize(arr, qtype), raw_dtype=qtype)

    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out_path


def main():
    ap = argparse.ArgumentParser(description="Экспорт MMMl в GGUF / safetensors")
    ap.add_argument("--model", required=True, help="каталог модели (safetensors)")
    ap.add_argument("--gguf", help="путь к выходному .gguf")
    ap.add_argument("--outtype", default="f16", choices=list(OUTTYPES))
    ap.add_argument("--safetensors", help="каталог для пересохранения в safetensors")
    ap.add_argument("--dtype", default="float32", choices=["float32", "float16", "bfloat16"])
    args = ap.parse_args()
    if not args.gguf and not args.safetensors:
        ap.error("укажите --gguf и/или --safetensors")
    if args.safetensors:
        from .checkpoint import load_model, save_model
        model, tok = load_model(args.model)
        _, raw = load_config(args.model)
        extra = {k: v for k, v in raw["mmml"].items() if k not in ("name", "model")}
        out = save_model(model, tok, args.safetensors, dtype=args.dtype, extra=extra)
        print(f"safetensors: {out}")
    if args.gguf:
        out = export_gguf(args.model, args.gguf, args.outtype)
        print(f"gguf: {out} ({out.stat().st_size / 2**20:.1f} МиБ)")


if __name__ == "__main__":
    main()
