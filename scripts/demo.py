"""End-to-end smoke test: train a tiny CRVM-SLM and generate a few samples.

Run from the repo root:

    python scripts/demo.py

Finishes in ~1 minute on CPU. It is meant to prove the whole pipeline wires up
end-to-end; the resulting model is NOT production quality — use configs/small.yaml
(or configs/h100.yaml on an H100) for real training.
"""
from __future__ import annotations

from pathlib import Path

from crvm_slm.train import TrainConfig, train
from crvm_slm.generate import CRVMGenerator, GenerationConfig


def main() -> None:
    cfg = TrainConfig(
        out_dir="runs/demo",
        corpus_docs=1500,
        vocab_size=2048,
        block_size=128,
        n_layer=3,
        n_head=4,
        n_embd=96,
        batch_size=16,
        max_iters=150,
        eval_interval=50,
        eval_iters=10,
        log_interval=25,
        lr=5e-4,
        warmup_iters=20,
        dtype="fp32",
    )
    result = train(cfg)
    print("\n=== training summary ===")
    for k, v in result.items():
        print(f"  {k}: {v}")

    ckpt = Path(cfg.out_dir) / "ckpt_best.pt"
    if not ckpt.exists():
        ckpt = Path(cfg.out_dir) / "ckpt_last.pt"

    gen = CRVMGenerator(ckpt, Path(cfg.out_dir))
    prompts = [
        "VULNERABILITY BRIEFING",
        "CRQ RATIONALE (FAIR, 10,000-iteration Monte Carlo)",
        "PRIORITIZATION DECISION",
        "REMEDIATION DRAFT",
        "GOVERNANCE DECISION",
    ]
    gcfg = GenerationConfig(max_new_tokens=120, temperature=0.9, top_k=40, top_p=0.95)

    print("\n=== samples ===")
    for p in prompts:
        print(f"\n--- prompt: {p} ---")
        print(gen.generate(p, gcfg))


if __name__ == "__main__":
    main()
