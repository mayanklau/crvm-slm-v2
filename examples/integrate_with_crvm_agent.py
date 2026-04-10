"""Example: plug CRVM-SLM into crvm-agent-v2 as the LLM provider.

Prerequisite:
    1. `pip install -e .` in the crvm-slm repo
    2. `pip install -e .[dev]` in the crvm-agent-v2 repo (so `crvm_agent` resolves)
    3. Train a model:  python -m crvm_slm.cli train --config configs/small.yaml

Then run:  python examples/integrate_with_crvm_agent.py
"""
from __future__ import annotations

from pathlib import Path

# 1) Install the SLM-backed provider BEFORE any crvm_agent code calls get_llm().
from crvm_slm.crvm_adapter import install_into_crvm_agent

CKPT = Path("runs/small/ckpt_best.pt")
TOK_DIR = Path("runs/small")

try:
    provider = install_into_crvm_agent(checkpoint_path=CKPT, tokenizer_dir=TOK_DIR)
    print(f"[ok] CRVM-SLM installed. enabled={provider.enabled}")
except ImportError:
    print("[skip] crvm_agent is not installed in this environment. "
          "Install crvm-agent-v2 first, then re-run.")
    raise SystemExit(0)

# 2) Exercise the provider exactly the way crvm_agent's agents do.
from crvm_agent.llm.provider import get_llm  # type: ignore

llm = get_llm()
fallback = (
    "Residual ALE exceeds the HITL threshold; escalate to the CISO review board "
    "with compensating-control evidence."
)
prompt = (
    "Summarise the governance decision for vul_ab12cd34ef56: CVSS 9.8, in KEV, "
    "internet-facing payment-gateway, residual ALE $740,000, threshold $100,000. "
    "Reference relevant RBI and PCI DSS obligations."
)

print("\n--- SLM summary ---")
print(llm.summarize(prompt, fallback=fallback, max_tokens=200))
