# CRVM-SLM

**A small, domain-specialised language model for the CRVM Agent.**
Built to drop straight into [`crvm-agent-v2`](https://github.com/mayanklau/crvm-agent-v2) as the LLM provider behind FAIR CRQ narratives, SSVC prioritization rationales, remediation drafts, and HITL governance summaries.

- **Small by default** — ~3M parameters, trains on CPU in a few minutes.
- **Air-gapped friendly** — synthetic corpus is generated in-process; no external data fetches. Byte-level tokenizer fallback means the package runs even without the HuggingFace `tokenizers` library.
- **Domain-grounded** — corpus templates mirror `crvm_agent.domain.enums`: severity, criticality tiers, exposure zones, SSVC verdicts (`act` / `attend` / `track*` / `track`), MITRE ATT&CK TTPs, scanner families, and FAIR Monte Carlo terminology (LEF, SLM, ALE, VaR95, p99).
- **Drop-in provider** — `CRVMSLMProvider.summarize(prompt, fallback, max_tokens)` matches the exact signature of `crvm_agent.llm.provider.LLMProvider`, so plugging it in is one line. Deterministic fallback preserved on any failure, keeping the CRVM pipeline audit-reproducible.
- **Scales up** — same code path trains a 120M bf16 model on your 2×8 H100 SXM5 cluster via `configs/h100.yaml` + `torch.compile`. MXFP4 (interim OSS weights) and INT8 (production SOC SLMs) quantization strategies are both compatible with this architecture.

---

## Architecture at a glance

```
                 ┌──────────────────────────────────────────────────────┐
                 │                 CRVM-domain corpus                   │
                 │ (synthetic, grounded in crvm_agent.domain)           │
                 │                                                      │
                 │ • VULNERABILITY BRIEFING    • PRIORITIZATION DECISION│
                 │ • CRQ RATIONALE (FAIR)      • REMEDIATION DRAFT     │
                 │ • GOVERNANCE DECISION        • EXECUTIVE SUMMARY     │
                 └──────────────────────┬───────────────────────────────┘
                                        │
                                        ▼
                       ┌────────────────────────────────┐
                       │   BPE tokenizer (byte fallback)│
                       └──────────────┬─────────────────┘
                                      ▼
                       ┌────────────────────────────────┐
                       │  CRVMSmallLM — decoder-only    │
                       │  pre-norm GPT block, SDPA,     │
                       │  weight tying, AdamW + cosine  │
                       └──────────────┬─────────────────┘
                                      ▼
                       ┌────────────────────────────────┐
                       │     CRVMSLMProvider adapter    │
                       │  summarize(prompt, fallback)   │
                       └──────────────┬─────────────────┘
                                      ▼
              ┌────────────────────────────────────────────────┐
              │              crvm-agent-v2 agents               │
              │   CRQ · Prioritization · Remediation · Gov.    │
              └────────────────────────────────────────────────┘
```

---

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .[dev]         # installs torch, tokenizers, pyyaml, pytest
```

Minimum requirement is PyTorch ≥ 2.1. GPU is optional; on CUDA the fused `scaled_dot_product_attention` (FlashAttention on Ampere+/Hopper) is picked up automatically.

---

## Quickstart (CPU, ~1 minute end-to-end)

```bash
python scripts/demo.py
```

This runs a smoke config: generates 1,500 synthetic CRVM docs, trains a 3-layer model for 150 iterations on CPU, then samples from it for each of the six document shapes. Output goes to `runs/demo/`.

### Small config (~3M params, ~2–5 minutes on CPU)

```bash
python -m crvm_slm.cli train --config configs/small.yaml
python -m crvm_slm.cli generate \
    --ckpt runs/small/ckpt_best.pt \
    --tokenizer-dir runs/small \
    --prompt "CRQ RATIONALE (FAIR, 10,000-iteration Monte Carlo)"
```

### Build a JSONL corpus on its own

```bash
python -m crvm_slm.cli build-corpus --out data/corpus.jsonl --docs 6000
```

### H100 scale-up

```bash
python -m crvm_slm.cli train --config configs/h100.yaml
```

`configs/h100.yaml` targets a single H100 SXM5 with bf16 autocast, `torch.compile`, 1024-token context, 12×12×768 (~120M params). Swap in your real CRVM logs and Tenable/Qualys exports via the `crvm-agent-v2` adapters layer for production training — see *Replacing synthetic data* below.

---

## Plugging into `crvm-agent-v2`

The adapter mirrors the repo's existing `LLMProvider` interface exactly, so integration is a single call. In your `crvm-agent-v2` process startup (e.g. `main.py` or a FastAPI lifespan hook), **before any agent calls `get_llm()`**:

```python
from crvm_slm.crvm_adapter import install_into_crvm_agent

install_into_crvm_agent(
    checkpoint_path="runs/small/ckpt_best.pt",
    tokenizer_dir="runs/small",
)
```

That's it. Everywhere `crvm_agent` calls `get_llm().summarize(prompt, fallback, max_tokens)`, it now routes through CRVM-SLM. If the model can't load or raises at inference time, the deterministic `fallback` string is returned — preserving the repo's audit-reproducibility guarantee.

A full end-to-end example lives in [`examples/integrate_with_crvm_agent.py`](examples/integrate_with_crvm_agent.py).

### Where it fires in the pipeline

`crvm-agent-v2` keeps risk math deterministic (FAIR Monte Carlo, SSVC scoring) and opts into the LLM only for natural-language summaries. CRVM-SLM is a good fit for:

- **GovernanceAgent** — narrative rationale for HITL decisions on ALE-gated risk acceptances
- **RemediationAgent** — human-readable remediation drafts on top of the deterministic plan
- **CRQAgent** — executive-facing rationale wrapping the Monte Carlo output
- **Orchestrator** — portfolio-level executive summaries from `agent_runs` history

The FAIR math and SSVC weights are untouched — CRVM-SLM only generates the prose around them.

---

## Replacing the synthetic corpus with real data

The synthetic generator in `crvm_slm/data.py` is the scaffold. For production training on your EY client data, swap it for a reader that walks `crvm-agent-v2`'s `agent_runs` audit log and Tenable/Qualys/Rapid7 exports through the existing `adapters/normalizer.py` pipeline:

```python
from crvm_agent.adapters.normalizer import get_adapter  # your real scanner adapter
from crvm_slm.data import BOS, EOS

def build_real_corpus(scanner_payloads, agent_runs) -> list[str]:
    docs: list[str] = []
    for payload in scanner_payloads:
        adapter = get_adapter(payload["scanner"])
        for vuln in adapter.normalize(payload):
            docs.append(f"{BOS}\nVULNERABILITY BRIEFING\n{vuln.title} "
                        f"on {vuln.asset_id}\nCVSS {vuln.cvss_score}\n{EOS}")
    for run in agent_runs:                # audit trail -> rationale training pairs
        docs.append(f"{BOS}\n{run.agent}: {run.summary}\n{EOS}")
    return docs
```

Then write the list to JSONL, point `TrainConfig` at the longer corpus (or subclass `PackedTokenDataset` to stream from disk), and train. Because the tokenizer is trained on whatever corpus you pass in, it picks up your organisation-specific vocabulary (product names, internal hostnames, asset tags) without any code changes.

---

## Repository layout

```
crvm-slm/
├── crvm_slm/
│   ├── __init__.py
│   ├── model.py            # CRVMSmallLM + ModelConfig (nanoGPT-style, SDPA, weight tying)
│   ├── corpus.py           # Domain constants: FAIR/SSVC/MITRE/CWE/scanners/remediation
│   ├── data.py             # Synthetic doc generators, JSONL I/O, PackedTokenDataset
│   ├── tokenizer.py        # BPE wrapper + byte-level fallback, unified loader
│   ├── train.py            # Training loop: AdamW, cosine LR, bf16 autocast, checkpoints
│   ├── generate.py         # Checkpoint loader + sampling (temp / top-k / top-p / EOS)
│   ├── crvm_adapter.py     # CRVMSLMProvider — drop-in for crvm_agent.llm.provider
│   └── cli.py              # `crvm-slm build-corpus | train | generate`
├── configs/
│   ├── tiny.yaml           # ~300k params, <60s CPU smoke test
│   ├── small.yaml          # ~3M params, CPU training in minutes
│   └── h100.yaml           # ~120M params, bf16 + torch.compile on H100 SXM5
├── scripts/
│   ├── demo.py             # end-to-end smoke: train + generate
│   ├── build_corpus.py     # write a JSONL corpus
│   └── train_small.sh
├── examples/
│   └── integrate_with_crvm_agent.py
├── tests/
│   ├── test_model.py       # forward / loss / generation / EOS / weight tying
│   ├── test_tokenizer.py   # BPE + byte round-trips, save/load
│   ├── test_data.py        # corpus determinism, shape coverage, dataset off-by-one
│   └── test_adapter.py     # fallback path + real end-to-end round trip
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Testing

```bash
pytest -q
```

The suite covers: model forward shapes, loss computation, weight tying, generation (top-k/top-p, block-size cropping, EOS termination), tokenizer round-trips in both BPE and byte modes, save/load persistence, corpus determinism and shape coverage, `PackedTokenDataset` shift-by-one correctness, and both paths of the `CRVMSLMProvider` adapter (missing-checkpoint fallback + a full train-and-generate round trip on a tiny model).

---

## Design notes

**Why decoder-only and from scratch?**
The CRVM surface area is narrow and highly templated — FAIR numbers, SSVC verdicts, remediation steps, governance decisions. A 3–10M parameter decoder with a domain-specific tokenizer gets you fluent, on-distribution generations without the overhead, licensing friction, or inference cost of a 7B+ base model. For higher-stakes natural-language surfaces (customer-facing narratives, executive briefings), the `h100.yaml` config scales the same code to 120M parameters; beyond that, either grow the config further or use this codebase as a continued-pretraining stage on top of Qwen2.5 / Phi-4 / Llama via HuggingFace `transformers`.

**Why a synthetic corpus?**
Real SOC / VM telemetry is sensitive and client-specific. The synthetic corpus is a *grounded scaffold*: it teaches the model the grammar of CRVM outputs (section headings, FAIR field layouts, SSVC verdict rationales, governance decision structure) so that continued pretraining on real data converges quickly. In air-gapped client environments it also lets teams validate the full pipeline before any real data leaves the vault.

**Determinism + audit.**
The whole pipeline respects `crvm-agent-v2`'s reproducibility posture: fixed corpus seed, fixed torch seed, deterministic fallback on any inference failure. The LLM is opt-in at the orchestrator level — same contract the existing `LLMProvider` already guarantees.

---

## License

Proprietary — EY AI for Cyber.
