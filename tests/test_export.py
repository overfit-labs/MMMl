import numpy as np
import pytest
import torch

from mmml.checkpoint import load_model, save_model
from mmml.export import export_gguf
from mmml.model import MMMl, make_config
from mmml.tokenizer import MathTokenizer

TEXT = "47 + 38⟨7+8=15;4+3+1=8;85⟩\n47+38=85"
# в GGUF токены размышления подписаны как <think> / </think>
GGUF_TEXT = TEXT.replace("⟨", "<think>").replace("⟩", "</think>")


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    torch.manual_seed(0)
    tok = MathTokenizer()
    model = MMMl(make_config("nano", tok.vocab_size)).eval()
    d = tmp_path_factory.mktemp("model")
    save_model(model, tok, d)
    return model, tok, d


def test_safetensors_roundtrip(saved):
    model, tok, d = saved
    loaded, tok2 = load_model(d)
    x = torch.tensor([tok.encode(TEXT, bos=True)])
    assert torch.allclose(model(x), loaded(x), atol=1e-6)
    assert tok2.vocab == tok.vocab


@pytest.mark.parametrize("outtype", ["f32", "f16", "bf16", "q8_0"])
def test_gguf_metadata(saved, tmp_path, outtype):
    gguf = pytest.importorskip("gguf")
    _, tok, d = saved
    path = export_gguf(d, tmp_path / f"m-{outtype}.gguf", outtype)
    r = gguf.GGUFReader(str(path))
    assert bytes(r.fields["general.architecture"].parts[-1]).decode() == "llama"
    names = {t.name for t in r.tensors}
    assert {"token_embd.weight", "output.weight", "blk.0.attn_q.weight", "blk.1.ffn_down.weight"} <= names


@pytest.mark.parametrize("outtype,tol", [("f32", 1e-3), ("q8_0", 5e-2)])
def test_gguf_runs_in_llama_cpp(saved, tmp_path, outtype, tol):
    llama_cpp = pytest.importorskip("llama_cpp")
    model, tok, d = saved
    path = export_gguf(d, tmp_path / "m.gguf", outtype)
    llm = llama_cpp.Llama(model_path=str(path), n_ctx=128, logits_all=True, verbose=False)
    ids = llm.tokenize(GGUF_TEXT.encode(), add_bos=True, special=True)
    assert ids == tok.encode(TEXT, bos=True)
    llm.eval(ids)
    ref = model(torch.tensor([ids]))[0].detach().numpy()
    assert np.abs(np.array(llm.scores[:len(ids)]) - ref).max() < tol


def test_transformers_llama_compat(saved):
    transformers = pytest.importorskip("transformers")
    model, tok, d = saved
    hf = transformers.LlamaForCausalLM.from_pretrained(d).eval()
    x = torch.tensor([tok.encode(TEXT, bos=True)])
    with torch.no_grad():
        assert torch.allclose(hf(x).logits, model(x), atol=1e-4)


def test_bf16_checkpoint_exports(saved, tmp_path):
    """Модели, обученные по рецепту 16 ГБ, сохраняются в bf16 — экспорт должен это принимать."""
    llama_cpp = pytest.importorskip("llama_cpp")
    model, tok, _ = saved
    d = save_model(model, tok, tmp_path / "bf16", dtype="bfloat16")
    path = export_gguf(d, tmp_path / "m.gguf", "f16")
    ref_model, _ = load_model(d)
    ids = tok.encode(TEXT, bos=True)
    llm = llama_cpp.Llama(model_path=str(path), n_ctx=128, logits_all=True, verbose=False)
    llm.eval(ids)
    ref = ref_model(torch.tensor([ids]))[0].detach().numpy()
    assert np.abs(np.array(llm.scores[:len(ids)]) - ref).max() < 1e-2


def test_chat_template_renders_only_last_question():
    jinja2 = pytest.importorskip("jinja2")
    from mmml.export import CHAT_TEMPLATE
    t = jinja2.Environment().from_string(CHAT_TEMPLATE)
    msgs = [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "⟨2+2=4;4⟩\n2+2=4"},
            {"role": "user", "content": " 47 × 38 = "}]
    assert t.render(messages=msgs, bos_token="⊢", add_generation_prompt=True) == "⊢47 * 38"
    assert t.render(messages=msgs[:1], bos_token="⊢", add_generation_prompt=True) == "⊢2+2"


def test_gguf_has_chat_template_and_greedy_defaults(saved, tmp_path):
    gguf = pytest.importorskip("gguf")
    _, _, d = saved
    r = gguf.GGUFReader(str(export_gguf(d, tmp_path / "m.gguf", "f32")))
    assert "tokenizer.chat_template" in r.fields
    assert r.fields["general.sampling.top_k"].parts[-1][0] == 1
    assert r.fields["general.sampling.temp"].parts[-1][0] == 0.0


def test_chat_mode_with_trained_model(tmp_path):
    """Режим чата (llama-cli, llama-server, create_chat_completion): только задача, без ChatML."""
    llama_cpp = pytest.importorskip("llama_cpp")
    from pathlib import Path
    model_dir = Path(__file__).resolve().parents[1] / "models" / "mmml-tiny"
    if not model_dir.exists():
        pytest.skip("нет обученной модели")
    llm = llama_cpp.Llama(model_path=str(export_gguf(model_dir, tmp_path / "m.gguf", "q8_0")),
                          n_ctx=512, verbose=False)
    msgs = []
    for q, a in [("2+2", "2+2=4"), ("2 + 2 =", "2+2=4"), ("47 × 38", "47*38=1786"), ("-2(a-4)?", "-2(a-4)=-2a+8")]:
        msgs.append({"role": "user", "content": q})
        out = llm.create_chat_completion(messages=msgs, max_tokens=300)["choices"][0]["message"]["content"]
        msgs.append({"role": "assistant", "content": out})
        assert out.startswith("<think>") and out.endswith("\n" + a), (q, out)


def test_gguf_tokenizer_matches_python(saved, tmp_path):
    """UGM-токенизатор llama.cpp режет текст так же, как Python: функции — цельные токены."""
    llama_cpp = pytest.importorskip("llama_cpp")
    _, tok, d = saved
    llm = llama_cpp.Llama(model_path=str(export_gguf(d, tmp_path / "m.gguf", "f32")), n_ctx=128, verbose=False)
    for s in ["sin(x)^2+cos(x)^2", "ctg(x)+c*tg(x)", "arcsin(1/2)=π/6", "log_2(8)", "lim(x→0)(sin(x)/x)",
              "∫(x*e^x)dx=x*e^x-e^x+C", "x^2-5x+6=0∴x=2;x=3", "{2x+y=7;x-y=-1}", "x=±π/3+2πk;k∈ℤ", "a b\nc"]:
        assert llm.tokenize(s.encode(), add_bos=False, special=False) == tok.encode(s), s
    # незнакомые символы не роняют токенизатор, а становятся ⁇
    ids = llm.tokenize("сколько 2+2?".encode(), add_bos=False, special=False)
    assert tok.unk_id in ids


def test_chat_template_thinking_switch():
    jinja2 = pytest.importorskip("jinja2")
    from mmml.export import CHAT_TEMPLATE
    t = jinja2.Environment().from_string(CHAT_TEMPLATE)
    u = [{"role": "user", "content": "x^2-5x+6=0"}]
    kw = dict(bos_token="⊢", eos_token="∎", add_generation_prompt=True)
    assert t.render(messages=u, **kw) == "⊢x^2-5x+6=0"                         # «=» в уравнении не трогаем
    assert t.render(messages=u, enable_thinking=False, **kw) == "⊢x^2-5x+6=0<think></think>\n"
    nt = [{"role": "user", "content": "47+38 /no_think"}]
    assert t.render(messages=nt, **kw) == "⊢47+38<think></think>\n"
    hist = [{"role": "user", "content": "2+2"}, {"role": "assistant", "content": "2+2=4", "reasoning_content": "2+2=4;4"}]
    assert t.render(messages=hist, bos_token="⊢", eos_token="∎", add_generation_prompt=False) == \
        "⊢2+2<think>2+2=4;4</think>\n2+2=4∎"
