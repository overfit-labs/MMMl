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
