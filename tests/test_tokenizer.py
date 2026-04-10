"""Tokenizer round-trip tests. Works whether `tokenizers` is installed or not."""
from pathlib import Path

from crvm_slm.tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    BPETokenizer,
    ByteTokenizer,
    build_or_load_tokenizer,
    special_ids,
)


SAMPLE_TEXTS = [
    f"{BOS_TOKEN}\nVULNERABILITY BRIEFING\nAsset: payment-gateway-01.prod.bank.internal\n{EOS_TOKEN}",
    f"{BOS_TOKEN}\nCRQ RATIONALE: ALE=$740,000 VaR95=$2,100,000 KEV=yes\n{EOS_TOKEN}",
    f"{BOS_TOKEN}\nPRIORITIZATION DECISION verdict='act'\n{EOS_TOKEN}",
] * 20  # a bit of volume so BPE training is stable


# ---------- byte tokenizer ----------

def test_byte_round_trip_is_identity_on_ascii():
    tok = ByteTokenizer()
    text = "CVE-2024-12345 CVSS 9.8 verdict=act"
    ids = tok.encode(text)
    assert tok.decode(ids) == text


def test_byte_special_tokens_encode_to_reserved_ids():
    tok = ByteTokenizer()
    ids = tok.encode(f"{BOS_TOKEN}hello{EOS_TOKEN}")
    assert ids[0] == ByteTokenizer.BOS_ID
    assert ids[-1] == ByteTokenizer.EOS_ID
    decoded = tok.decode(ids)
    assert BOS_TOKEN in decoded
    assert EOS_TOKEN in decoded
    assert "hello" in decoded


def test_byte_vocab_size():
    assert ByteTokenizer().vocab_size == 260


# ---------- BPE tokenizer (only when installed) ----------

def test_bpe_round_trip_if_available():
    if not BPETokenizer.is_available():
        return  # environment without `tokenizers`; byte tokenizer covers us
    tok = BPETokenizer.train(SAMPLE_TEXTS, vocab_size=512)
    assert tok.vocab_size > 0
    text = "CRQ RATIONALE ALE $740,000 verdict act"
    ids = tok.encode(text)
    assert isinstance(ids, list) and len(ids) > 0
    # Round-trip should recover the content (BPE may add/drop whitespace, so check substrings).
    decoded = tok.decode(ids)
    for needle in ["CRQ", "ALE", "740", "verdict", "act"]:
        assert needle in decoded


def test_bpe_save_and_load_round_trip(tmp_path: Path):
    if not BPETokenizer.is_available():
        return
    path = tmp_path / "tok"
    tok = build_or_load_tokenizer(path, texts=SAMPLE_TEXTS, vocab_size=512)
    ids_before = tok.encode("verdict act")
    tok2 = build_or_load_tokenizer(path)
    ids_after = tok2.encode("verdict act")
    assert ids_before == ids_after


# ---------- unified loader ----------

def test_unified_loader_special_ids_are_unique(tmp_path: Path):
    tok = build_or_load_tokenizer(tmp_path / "tok", texts=SAMPLE_TEXTS, vocab_size=512)
    sp = special_ids(tok)
    # All four specials must resolve to valid ids.
    for name in ("pad", "unk", "bos", "eos"):
        assert sp[name] is not None and sp[name] >= 0
    # BOS / EOS must be distinct (PAD/UNK may map to the same fallback on ByteTokenizer).
    assert sp["bos"] != sp["eos"]
