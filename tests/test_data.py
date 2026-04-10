"""Synthetic corpus generator + dataset tests."""
from pathlib import Path

import torch

from crvm_slm.data import (
    BOS,
    EOS,
    PackedTokenDataset,
    generate_corpus,
    read_corpus_jsonl,
    write_corpus_jsonl,
)


def test_generate_corpus_wraps_every_doc_in_sentinels():
    docs = generate_corpus(50, seed=123)
    assert len(docs) == 50
    for d in docs:
        assert d.startswith(BOS)
        assert d.endswith(EOS)


def test_generate_corpus_is_deterministic_given_seed():
    a = generate_corpus(30, seed=7)
    b = generate_corpus(30, seed=7)
    assert a == b


def test_generate_corpus_covers_all_document_shapes():
    # With 400 docs the weighted sampler should emit every shape at least once.
    docs = generate_corpus(400, seed=1)
    joined = "\n".join(docs)
    for marker in (
        "VULNERABILITY BRIEFING",
        "CRQ RATIONALE",
        "PRIORITIZATION DECISION",
        "REMEDIATION DRAFT",
        "GOVERNANCE DECISION",
        "EXECUTIVE SUMMARY",
    ):
        assert marker in joined, f"missing shape: {marker}"


def test_write_and_read_corpus_jsonl(tmp_path: Path):
    path = write_corpus_jsonl(tmp_path / "c.jsonl", n_docs=20, seed=0)
    assert path.exists()
    round_trip = list(read_corpus_jsonl(path))
    assert len(round_trip) == 20
    assert all(d.startswith(BOS) and d.endswith(EOS) for d in round_trip)


def test_packed_dataset_shapes_and_off_by_one():
    ids = list(range(1000))
    ds = PackedTokenDataset(ids, block_size=16)
    assert len(ds) == 1000 - 16 - 1
    x, y = ds[0]
    assert x.shape == (16,)
    assert y.shape == (16,)
    # y must be x shifted by one (standard next-token prediction).
    assert torch.equal(y[:-1], x[1:])


def test_packed_dataset_raises_on_too_short_stream():
    try:
        PackedTokenDataset(list(range(5)), block_size=16)
    except ValueError:
        return
    raise AssertionError("expected ValueError for short stream")
