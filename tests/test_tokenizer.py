import pytest

from mmml.data import VARS
from mmml.tokenizer import VOCAB, MathTokenizer


def test_roundtrip():
    tok = MathTokenizer()
    s = "⊢(2x + 3) - (x - 1)⟨2x+3-x+1;2x-x=x;3+1=4;x+4⟩\nx+4∎"
    assert tok.decode(tok.encode(s)) == s


def test_only_math_symbols():
    """В словаре нет текста: из букв только однобуквенные переменные."""
    letters = [s for s in VOCAB if s.isalpha() and s not in "π"]
    assert set(letters) == set(VARS)
    assert all(len(s) == 1 for s in VOCAB)


def test_normalization():
    tok = MathTokenizer()
    assert tok.encode("3×4−2÷1") == tok.encode("3*4-2/1")


def test_unknown_symbol():
    with pytest.raises(ValueError):
        MathTokenizer().encode("2+2 is four")


def test_save_load(tmp_path):
    tok = MathTokenizer()
    tok.save(tmp_path / "t.json")
    assert MathTokenizer.load(tmp_path / "t.json").vocab == tok.vocab
