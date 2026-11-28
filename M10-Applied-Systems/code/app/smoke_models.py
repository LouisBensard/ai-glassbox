"""app/smoke_models.py — infrastructure, taught nowhere: offline stand-ins for the smoke path.

Hugging Face is unreachable in the build container, so the smoke path cannot
download bge-small-en-v1.5 or ms-marco-MiniLM-L6-v2. This module builds models
of the same kinds from configuration alone, with random weights:

  encoder/    a small encoder-only transformer (BERT architecture, [CLS] first)   -> app/dense.py
  causal/     a small decoder (Qwen3 architecture, causal mask, EOS last)          -> last-token pooling (Stage 4)
                                                                                     and the fine-tuning stand-in (Stage 11)
  reranker/   the encoder with a one-logit head on [CLS] (a cross-encoder)         -> app/rerank.py

each saved with an uncased WordPiece tokenizer trained on the corpus. They load
through exactly the code path the real models use (AutoTokenizer, AutoModel,
AutoModelForSequenceClassification). Random weights mean their rankings carry
no meaning: the smoke path tests the code, never the retrieval quality.

Usage:
  python -m app.smoke_models --corpus app_out_smoke --out app_out_smoke/models
"""
from __future__ import annotations

import argparse
import json
import os


def _vocab(texts: list[str], specials: list[str], size: int) -> dict[str, int]:
    """A WordPiece vocabulary built deterministically (the library's trainer orders ties
    differently from run to run): the specials, every character alone and as a word-
    continuation piece, then the most frequent whole words, ties broken alphabetically."""
    import re                                                                                   # noqa: PLC0415
    from collections import Counter                                                             # noqa: PLC0415
    words = Counter(w for t in texts for w in re.findall(r"\w+|[^\w\s]", t.lower()))
    chars = sorted({c for w in words for c in w})
    vocab = specials + chars + ["##" + c for c in chars]
    vocab += [w for w, _ in sorted(words.items(), key=lambda kv: (-kv[1], kv[0])) if len(w) > 1][:max(0, size - len(vocab))]
    return {w: i for i, w in enumerate(vocab)}


def _wordpiece(texts: list[str], specials: list[str], size: int):
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers            # noqa: PLC0415
    tok = Tokenizer(models.WordPiece(vocab=_vocab(texts, specials, size), unk_token="[UNK]"))
    tok.decoder = decoders.WordPiece()                     # rejoin "##" pieces when decoding
    tok.normalizer = normalizers.BertNormalizer(lowercase=True)
    tok.pre_tokenizer = pre_tokenizers.BertPreTokenizer()
    return tok


def tokenizer(texts: list[str], vocab_size: int = 2000):
    """Uncased WordPiece with [CLS] … [SEP] markers, as BERT-style encoders use."""
    from tokenizers import processors                                                           # noqa: PLC0415
    from transformers import PreTrainedTokenizerFast                                            # noqa: PLC0415
    tok = _wordpiece(texts, ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[EOS]"], vocab_size)
    cls, sep = tok.token_to_id("[CLS]"), tok.token_to_id("[SEP]")
    tok.post_processor = processors.TemplateProcessing(
        single="[CLS] $A [SEP]", pair="[CLS] $A [SEP] $B:1 [SEP]:1", special_tokens=[("[CLS]", cls), ("[SEP]", sep)])
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", cls_token="[CLS]", sep_token="[SEP]",
                                   pad_token="[PAD]", eos_token="[EOS]", model_max_length=512)


def causal_tokenizer(texts: list[str], vocab_size: int = 2000):
    """The same kind of vocabulary with no markers added and padding on the left, as a
    decoder embedder's tokenizer is used (the EOS token is appended by the Embedder)."""
    from transformers import PreTrainedTokenizerFast                                            # noqa: PLC0415
    tok = _wordpiece(texts, ["[PAD]", "[UNK]", "[EOS]"], vocab_size)
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", eos_token="[EOS]",
                                   padding_side="left", model_max_length=512)


def make(texts: list[str], out: str, seed: int = 0) -> dict:
    import torch                                                                                # noqa: PLC0415
    from transformers import (BertConfig, BertForSequenceClassification, BertModel, Qwen3Config,  # noqa: PLC0415
                              Qwen3ForCausalLM)
    torch.manual_seed(seed)
    tok = tokenizer(texts)
    enc_cfg = BertConfig(vocab_size=len(tok), hidden_size=64, num_hidden_layers=2, num_attention_heads=2,
                         intermediate_size=128, max_position_embeddings=512, pad_token_id=tok.pad_token_id)
    paths = {}
    head = {k: v for k, v in enc_cfg.to_dict().items() if k not in ("id2label", "label2id", "num_labels")}
    for name, model in (("encoder", BertModel(enc_cfg)),
                        ("reranker", BertForSequenceClassification(BertConfig(**head, num_labels=1)))):
        p = os.path.join(out, name)
        model.save_pretrained(p)
        tok.save_pretrained(p)
        paths[name] = p
    ctok = causal_tokenizer(texts)
    qcfg = Qwen3Config(vocab_size=len(ctok), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                       num_attention_heads=2, num_key_value_heads=1, head_dim=32, max_position_embeddings=512,
                       pad_token_id=ctok.pad_token_id, eos_token_id=ctok.eos_token_id)
    p = os.path.join(out, "causal")
    causal = Qwen3ForCausalLM(qcfg)                        # with its output head: Stage 11 fine-tunes it
    with torch.no_grad():
        # A random head of width 64 behind the final RMS norm can barely separate 2,000 tokens (logit spread
        # about 2), so a frozen-head adapter could not lower the loss at all; a wider spread lets it.
        causal.lm_head.weight.mul_(25)
    causal.save_pretrained(p)
    ctok.save_pretrained(p)
    paths["causal"] = p
    json.dump(dict(paths, seed=seed, note="random weights: smoke path only"), open(os.path.join(out, "models.json"), "w"),
              indent=1)
    return paths


if __name__ == "__main__":
    from app.corpus import load_corpus                                                          # noqa: PLC0415
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    rows, _ = load_corpus(a.corpus)
    paths = make([r["text"] for r in rows], a.out)
    print("smoke models (random weights, offline): " + ", ".join(f"{k} -> {v}" for k, v in paths.items()))
