"""CRVMSLMProvider tests — both the fallback path and a full round-trip
through a freshly trained tiny model."""
from pathlib import Path

from crvm_slm.crvm_adapter import CRVMSLMProvider
from crvm_slm.train import TrainConfig, train


def test_fallback_when_checkpoint_missing(tmp_path: Path):
    slm = CRVMSLMProvider(
        checkpoint_path=tmp_path / "does-not-exist.pt",
        tokenizer_dir=tmp_path,
    )
    assert slm.enabled is False
    out = slm.summarize("irrelevant prompt", fallback="FALLBACK-STRING")
    assert out == "FALLBACK-STRING"


def test_end_to_end_generation_from_trained_tiny_model(tmp_path: Path):
    cfg = TrainConfig(
        out_dir=str(tmp_path / "run"),
        corpus_docs=400,
        vocab_size=512,
        block_size=64,
        n_layer=2,
        n_head=2,
        n_embd=48,
        batch_size=8,
        max_iters=30,
        eval_interval=20,
        eval_iters=3,
        log_interval=100,   # suppress verbose logging in tests
        warmup_iters=5,
        lr=5e-4,
        dtype="fp32",
    )
    result = train(cfg)
    assert result["final_train_loss"] > 0  # sanity: loss is a positive float

    ckpt_dir = Path(cfg.out_dir)
    ckpt = ckpt_dir / "ckpt_best.pt"
    if not ckpt.exists():
        ckpt = ckpt_dir / "ckpt_last.pt"
    assert ckpt.exists()

    slm = CRVMSLMProvider(checkpoint_path=ckpt, tokenizer_dir=ckpt_dir)
    assert slm.enabled is True
    out = slm.summarize(
        "VULNERABILITY BRIEFING\nAsset: payment-gateway-01",
        fallback="FALLBACK",
        max_tokens=30,
    )
    # We don't care about quality at 30 iters — we care that the adapter
    # produced a non-empty string that isn't the fallback.
    assert isinstance(out, str)
    assert len(out) > 0
    assert out != "FALLBACK"
