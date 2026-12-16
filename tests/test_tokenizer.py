import pytest

from mmml.tokenizer import FUNCTIONS, VARIABLES, VOCAB, VOCAB_V1, MathTokenizer


def test_roundtrip():
    tok = MathTokenizer()
    for s in ["⊢(2x + 3) - (x - 1)⟨2x+3-x+1;2x-x=x;3+1=4;x+4⟩\nx+4∎",
              "∫(x*e^x)dx=x*e^x-e^x+C", "x^2-5x+6=0∴x=2;x=3", "arcsin(1/2)+ctg(x)"]:
        assert tok.decode(tok.encode(s)) == s


def test_functions_are_single_tokens():
    tok = MathTokenizer()
    for f in FUNCTIONS:
        assert len(tok.encode(f"{f}(x)")) == 4
    assert [tok.vocab[i] for i in tok.encode("ctg(x)")][0] == "ctg"


def test_only_math_symbols():
    """В словаре нет текста: однобуквенные переменные, e, d, C и имена функций целиком."""
    letters = [s for s in VOCAB if s.isalpha() and len(s) == 1 and s not in "πΔℤℝ"]
    assert set(letters) == set(VARIABLES) | {"e", "d", "C"}
    assert {s for s in VOCAB if len(s) > 1} == set(FUNCTIONS)


def test_vocab_is_append_only():
    assert VOCAB[1:len(VOCAB_V1)] == VOCAB_V1[1:]


def test_normalization():
    tok = MathTokenizer()
    assert tok.encode("3×4−2÷1") == tok.encode("3*4-2/1")
    assert tok.encode("x²+tan(x)") == tok.encode("x^2+tg(x)")


def test_unknown_symbol():
    with pytest.raises(ValueError):
        MathTokenizer().encode("2+2 is four")


def test_save_load(tmp_path):
    tok = MathTokenizer()
    tok.save(tmp_path / "t.json")
    t2 = MathTokenizer.load(tmp_path / "t.json")
    assert t2.vocab == tok.vocab and t2.unk_id == tok.unk_id


def test_old_v1_tokenizer_loads(tmp_path):
    import json
    (tmp_path / "t.json").write_text(json.dumps({"vocab": list(VOCAB_V1), "special": {
        "pad": "∅", "bos": "⊢", "eos": "∎", "think_open": "⟨", "think_close": "⟩"}}))
    t = MathTokenizer.load(tmp_path / "t.json")
    assert t.pad_id == 0 and t.unk_id is None and t.vocab_size == 46
