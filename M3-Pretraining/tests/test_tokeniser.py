"""Stage 1 gate: the §4.3 merges, round-trip identity, and special-token handling.
Run: python -m pytest tests/test_tokeniser.py -q"""
from tokeniser import EOT, Tokeniser


CORPUS = "the cat sat on the mat, the cat sat."


def test_section_4_3_merges():
    tok = Tokeniser.train(CORPUS, 262)
    assert tok.merges == [(97, 116), (104, 101), (116, 257), (32, 99), (32, 115)]
    assert [tok.vocab[i] for i in range(256, 261)] == [b"at", b"he", b"the", b" c", b" s"]
    assert len(tok.encode(CORPUS)) == 21


def test_roundtrip_identity_including_unicode_and_separator():
    tok = Tokeniser.train(CORPUS + " héllo wörld", 300)
    for text in [CORPUS, "héllo wörld", "a\n\nb  c", "numbers 12345 and 6.7", f"one{EOT}two", "日本語のテキスト"]:
        assert tok.decode(tok.encode(text)) == text, text


def test_separator_is_one_id_and_never_merged():
    tok = Tokeniser.train(CORPUS, 262)
    ids = tok.encode(f"the{EOT}the")
    assert ids.count(tok.eot_id) == 1 and tok.eot_id == 261


def test_save_load(tmp_path):
    tok = Tokeniser.train(CORPUS, 262)
    p = tmp_path / "tok.json"
    tok.save(str(p))
    tok2 = Tokeniser.load(str(p))
    assert tok2.merges == tok.merges and tok2.encode(CORPUS) == tok.encode(CORPUS)
