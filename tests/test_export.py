import numpy as np
import pytest
import torch

from mmml.checkpoint import load_model, save_model
from mmml.export import export_gguf
from mmml.model import MMMl, make_config
from mmml.tokenizer import MathTokenizer

TEXT = "47 + 38⟨7+8=15;4+3+1=8;85⟩\n47+38=85"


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
    ids = llm.tokenize(TEXT.encode(), add_bos=True, special=False)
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
