"""M10 Stage 1 gate, part 2: the two chunkers and the failure they differ on (chapter step 8)."""
import math
import random

from app import chunk, corpus, data
from app.toy import RECORDS

T3 = corpus.render(RECORDS[2])
SP = chunk.word_spans(T3)
WORDS = lambda t: len(t.split())                                       # noqa: E731


def test_fixed_window_count_formula():
    rng = random.Random(0)
    for _ in range(300):
        W = rng.randrange(2, 60)
        O = rng.randrange(0, W)
        L = rng.randrange(1, 400)
        r = chunk.fixed_window(L, W, O)
        assert len(r) == (1 if L <= W else math.ceil((L - O) / (W - O)))
        assert r[0][0] == 0 and r[-1][1] == L and all(b - a <= W for a, b in r)
        assert all(r[j + 1][0] == r[j][1] - O for j in range(len(r) - 1) if r[j][1] - r[j][0] == W)


def test_step8_table_on_T26_003():
    assert len(SP) == 93
    c = chunk.window_texts(T3, SP, 40, 0)
    assert [("Larkspur" in x, "41,000" in x) for x in c] == [(True, False), (False, True), (False, False)]
    assert T3.split()[47] == "41,000" and [i + 1 for i, w in enumerate(T3.split()) if w == "Larkspur"] == [6, 17]
    assert not any("Larkspur" in x and "41,000" in x for x in chunk.window_texts(T3, SP, 40, 20))   # O = 20 fails
    assert any("Larkspur" in x and "41,000" in x for x in chunk.window_texts(T3, SP, 40, 31))       # O >= 31 works
    assert "Larkspur" in chunk.window_texts(T3, SP, 48, 0)[0] and "41,000" in chunk.window_texts(T3, SP, 48, 0)[0]
    assert all(x in T3 for x in c)                                     # every chunk is an exact slice


def test_record_aware():
    assert chunk.record_aware(T3, 512, WORDS) == ([T3], "whole")
    pieces, how = chunk.record_aware(T3, 40, WORDS)
    assert how == "fields" and len(pieces) > 1
    hdr = "\n".join(T3.split("\n")[:2])
    assert all(p.startswith(hdr) and WORDS(p) <= 40 for p in pieces)
    assert sum("41,000" in p for p in pieces) == 1 and all("Larkspur" in p for p in pieces)
    body = [ln for p in pieces for ln in p.split("\n")[2:]]
    assert body == T3.split("\n")[2:]                                  # whole fields, in order, none lost


def test_record_aware_splits_a_long_field_inside_it():
    r = dict(RECORDS[0], Description=" ".join(f"Sentence number {i} about the kettle." for i in range(60)))
    t = corpus.render(r)
    pieces, how = chunk.record_aware(t, 60, WORDS)
    assert how == "sentences" and all(WORDS(p) <= 60 for p in pieces)
    assert all(p.split("\n")[2].split(":")[0] in ("Product", "Hazard", "Remedy", "Units", "Incidents", "Sold at",
                                                   "Manufactured in") for p in pieces)


def test_anonymity_counts_the_step8_failure():
    led = corpus.ledger(RECORDS)
    rows = [dict(id=r["RecallNumber"], text=corpus.render(r)) for r in RECORDS]
    fixed, _ = chunk.chunk_corpus(rows, "fixed", chunk.word_spans, W=40, O=0)
    rec, _ = chunk.chunk_corpus(rows, "record", chunk.word_spans, W_max=512)
    a_f, a_r = chunk.anonymity(fixed, led), chunk.anonymity(rec, led)
    assert a_r == dict(n=6, anonymous=0, cut=0)
    assert a_f["anonymous"] >= 1                                       # T26-003 at least


def test_corpus_scale_limits():
    recs = data.synthetic(400, 9)
    rows, led, _ = corpus.build(recs, dict(source="synthetic"))
    ch, how = chunk.chunk_corpus(rows, "record", chunk.word_spans, W_max=120)
    assert max(c["n_tokens"] for c in ch) <= 120 and how.get("whole", 0) > 0
    assert {c["record_id"] for c in ch} == set(led)


def _local_tokenizer(tmp_path, texts):
    """A small uncased WordPiece tokenizer with [CLS]/[SEP] markers, built offline:
    the same kind of tokenizer as the build's embedder, so spanner()'s model path
    (offsets, reserved markers) runs without a download."""
    pytest = __import__("pytest")
    tk = pytest.importorskip("tokenizers")
    tf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models, normalizers, pre_tokenizers, processors, trainers
    tok = Tokenizer(models.WordPiece(unk_token="[UNK]"))
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    tok.train_from_iterator(texts, trainers.WordPieceTrainer(vocab_size=600, special_tokens=["[PAD]", "[UNK]", "[CLS]", "[SEP]"]))
    tok.post_processor = processors.TemplateProcessing(single="[CLS] $A [SEP]", special_tokens=[
        ("[CLS]", tok.token_to_id("[CLS]")), ("[SEP]", tok.token_to_id("[SEP]"))])
    fast = tf.PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
                                      pad_token="[PAD]")
    fast.save_pretrained(str(tmp_path / "tok"))
    return str(tmp_path / "tok")


def test_model_tokenizer_path(tmp_path):
    rows, led, _ = corpus.build(data.synthetic(300, 21), dict(source="synthetic"))
    path = _local_tokenizer(tmp_path, [r["text"] for r in rows])
    fn, reserve, label = chunk.spanner(path)
    assert reserve == 2                                                # [CLS] and [SEP] count against W_max
    sp = fn(T3)
    assert len(sp) > 93 and all(T3[a:b].strip() for a, b in sp)       # subword pieces, each a real slice
    fixed, _ = chunk.chunk_corpus(rows, "fixed", fn, reserve, W=64, O=0)
    rec, how = chunk.chunk_corpus(rows, "record", fn, reserve, W_max=96)
    # a window that starts inside a word re-tokenises to a few more pieces; W far below W_max leaves room
    assert max(c["n_tokens"] for c in fixed) <= 64 + 8 and max(c["n_tokens"] for c in rec) <= 96
    texts = {r["id"]: r["text"] for r in rows}
    assert all(c["text"] in texts[c["record_id"]] for c in fixed)      # case and spacing kept (offsets, not decode)
    assert chunk.anonymity(rec, led)["anonymous"] == 0
