import torch

from mmml.model import MMMl, make_config
from mmml.tokenizer import MathTokenizer

V = MathTokenizer().vocab_size


def test_2b_preset_size():
    with torch.device("meta"):
        m = MMMl(make_config("2b", V))
    assert 1.9e9 < m.num_params() < 2.1e9


def test_forward_and_loss():
    torch.manual_seed(0)
    m = MMMl(make_config("nano", V))
    x = torch.randint(0, V, (3, 17))
    logits, loss = m(x, x)
    assert logits.shape == (3, 17, V)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters())


def test_kv_cache_matches_full_forward():
    torch.manual_seed(0)
    m = MMMl(make_config("nano", V)).eval()
    prompt = torch.randint(3, V, (2, 7))
    gen = m.generate(prompt, max_new_tokens=12, eos_id=-1)
    # тот же жадный вывод без кэша
    seq = prompt
    for _ in range(gen.shape[1]):
        nxt = m(seq)[:, -1].argmax(-1, keepdim=True)
        seq = torch.cat([seq, nxt], 1)
    assert torch.equal(seq[:, 7:], gen)


def test_chunked_prefill_matches():
    torch.manual_seed(0)
    m = MMMl(make_config("nano", V)).eval()
    from mmml.model import KVCache
    x = torch.randint(0, V, (1, 20))
    full = m(x)
    cache = KVCache(m.cfg, 1, 20, "cpu", torch.float32)
    a = m(x[:, :12], start_pos=0, cache=cache)
    b = m(x[:, 12:], start_pos=12, cache=cache)
    assert torch.allclose(torch.cat([a, b], 1), full, atol=1e-5)


def test_1_5b_preset_size():
    with torch.device("meta"):
        m = MMMl(make_config("1.5b", V))
    assert 1.45e9 < m.num_params() < 1.55e9


def test_memory_param_count_exact():
    from mmml.memory import param_count
    from mmml.model import PRESETS
    for preset in PRESETS:
        with torch.device("meta"):
            m = MMMl(make_config(preset, V))
        assert param_count(m.cfg) == m.num_params(), preset


def test_1_5b_fits_16gb():
    """Рецепт scripts/train_1.5b_16gb.sh укладывается в 16 ГБ с запасом."""
    from mmml.memory import GiB, estimate
    cfg = make_config("1.5b", V)
    assert estimate(cfg, "bfloat16", "adamw8bit", batch_size=32)["total"] < 12.5 * GiB
    assert estimate(cfg, "bfloat16", "adamw8bit", batch_size=64)["total"] < 14 * GiB
    # без 8-битного оптимизатора и bf16 — не влезает
    assert estimate(cfg, "float32", "adamw", batch_size=32)["total"] > 16 * GiB
