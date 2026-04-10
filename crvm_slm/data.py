"""Synthetic CRVM corpus generator + Torch dataset.

The corpus mixes several document *shapes* so the SLM learns the structure
of the CRVM domain end-to-end:

    1. Vulnerability briefings           (what was found + why it matters)
    2. CRQ / FAIR rationales             (ALE, VaR, loss-event frequency)
    3. SSVC-style prioritization verdicts
    4. Remediation drafts                (step-by-step, ITSM-aware)
    5. HITL governance decisions
    6. Executive portfolio summaries

Each document is wrapped with `<|startoftext|>` and `<|endoftext|>` sentinels
so the model learns where completions end.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Iterator

import torch
from torch.utils.data import Dataset

from . import corpus as K

BOS = "<|startoftext|>"
EOS = "<|endoftext|>"


# ---------- primitive samplers ----------

def _cve() -> str:
    return f"CVE-{random.randint(2019, 2026)}-{random.randint(1000, 99999)}"


def _vid() -> str:
    return "vul_" + "".join(random.choices("0123456789abcdef", k=12))


def _host() -> str:
    role = random.choice(K.ASSET_ROLES)
    return f"{role}-{random.randint(1, 99):02d}.prod.bank.internal"


def _cvss() -> float:
    # Bias toward mid/high to match real scanner output distributions.
    return round(random.choices(
        [random.uniform(3.0, 6.9), random.uniform(7.0, 8.9), random.uniform(9.0, 10.0)],
        weights=[2, 4, 2],
    )[0], 1)


def _severity(cvss: float) -> str:
    if cvss >= 9.0: return "critical"
    if cvss >= 7.0: return "high"
    if cvss >= 4.0: return "medium"
    return "low"


def _epss() -> tuple[float, float]:
    score = round(random.betavariate(2, 8), 3)       # skewed toward small values
    pct = round(random.uniform(score, 1.0) * 100, 1)
    return score, pct


def _in_kev(cvss: float, epss: float) -> bool:
    p = 0.05 + 0.4 * (cvss / 10.0) + 0.3 * epss
    return random.random() < min(p, 0.85)


def _fair_numbers(cvss: float, exposure_mult: float, tier_mult: float) -> dict:
    base = 20_000 * (cvss / 10.0) * exposure_mult * tier_mult
    ale = base * random.uniform(0.6, 1.8)
    var95 = ale * random.uniform(1.8, 3.5)
    p99 = var95 * random.uniform(1.1, 1.6)
    slm = ale / random.uniform(0.3, 1.2)
    lef_ml = round(random.uniform(0.1, 4.0), 2)
    return dict(
        ale=ale, var95=var95, p99=p99, slm=slm,
        lef_min=round(lef_ml * 0.4, 2),
        lef_ml=lef_ml,
        lef_max=round(lef_ml * 2.2, 2),
    )


def _verdict(cvss: float, kev: bool, epss: float, exposure: str) -> str:
    score = cvss / 10.0 + (0.3 if kev else 0) + 0.25 * epss
    if exposure == "internet_facing": score += 0.15
    if exposure == "air_gapped":      score -= 0.2
    if score > 1.15: return "act"
    if score > 0.85: return "attend"
    if score > 0.55: return "track*"
    return "track"


# ---------- document shapes ----------

def gen_vuln_briefing() -> str:
    cve = _cve()
    product = random.choice(K.PRODUCTS)
    cwe_id, cwe_name = random.choice(K.CWES)
    ttp_id, ttp_name = random.choice(K.MITRE_TTPS)
    cvss = _cvss()
    sev = _severity(cvss)
    epss, epss_pct = _epss()
    kev = _in_kev(cvss, epss)
    host = _host()
    return (
        f"VULNERABILITY BRIEFING\n"
        f"Asset: {host}\n"
        f"Finding: {product} affected by {cve} ({cwe_id} {cwe_name}).\n"
        f"Severity: {sev.upper()} (CVSS {cvss}). EPSS {epss:.3f} (p{epss_pct:.0f}). "
        f"CISA KEV: {'yes' if kev else 'no'}.\n"
        f"Observed TTP: {ttp_id} — {ttp_name}.\n"
        f"Scanner: {random.choice(K.SCANNERS)} plugin {random.randint(10000, 999999)}.\n"
        f"Status: {random.choice(K.STATUSES)}."
    )


def gen_crq_rationale() -> str:
    cvss = _cvss()
    tier, tier_desc, tier_mult = random.choice(K.CRITICALITY_TIERS)
    exposure, exposure_mult = random.choice(K.EXPOSURE_ZONES)
    fair = _fair_numbers(cvss, exposure_mult, tier_mult)
    epss, epss_pct = _epss()
    ttp_id, _ = random.choice(K.MITRE_TTPS)
    bu = random.choice(K.BUSINESS_UNITS)

    stem = random.choice(K.RATIONALE_STEMS).format(
        exposure=exposure, tier=tier_desc, epss_pct=epss_pct,
        cvss=cvss, ttp=ttp_id, bu=bu,
    )
    clauses = random.sample(K.CRQ_CLAUSES, k=random.randint(2, 3))
    body = "; ".join(c.format(**fair) for c in clauses)
    return (
        f"CRQ RATIONALE (FAIR, 10,000-iteration Monte Carlo)\n"
        f"{stem}, {body}. "
        f"The simulation is reproducible under seed 42."
    )


def gen_prioritization() -> str:
    cvss = _cvss()
    epss, epss_pct = _epss()
    kev = _in_kev(cvss, epss)
    exposure, _ = random.choice(K.EXPOSURE_ZONES)
    verdict = _verdict(cvss, kev, epss, exposure)
    vid = _vid()
    tier, tier_desc, _ = random.choice(K.CRITICALITY_TIERS)
    return (
        f"PRIORITIZATION DECISION ({vid})\n"
        f"Inputs: CVSS {cvss}, EPSS {epss:.3f} (p{epss_pct:.0f}), "
        f"KEV={'yes' if kev else 'no'}, exposure={exposure}, criticality={tier}.\n"
        f"Weighted score (45/25/20/10) places this item in verdict '{verdict}'.\n"
        f"{K.VERDICT_RATIONALE[verdict]}"
    )


def gen_remediation_draft() -> str:
    vid = _vid()
    host = _host()
    cve = _cve()
    product = random.choice(K.PRODUCTS)
    action1 = random.choice(K.REMEDIATION_ACTIONS).format(
        version=random.choice(K.PATCH_VERSIONS),
        product=product,
        component=random.choice(K.COMPONENTS),
        pattern=random.choice(K.PATTERNS),
        ttp=random.choice(K.MITRE_TTPS)[0],
    )
    action2 = random.choice(K.REMEDIATION_ACTIONS).format(
        version=random.choice(K.PATCH_VERSIONS),
        product=product,
        component=random.choice(K.COMPONENTS),
        pattern=random.choice(K.PATTERNS),
        ttp=random.choice(K.MITRE_TTPS)[0],
    )
    verdict = random.choice(K.VERDICTS)
    sla = {"act": 7, "attend": 30, "track*": 60, "track": 90}[verdict]
    template = random.choice(K.REMEDIATION_DRAFT_TEMPLATES)
    return "REMEDIATION DRAFT\n" + template.format(
        vid=vid, host=host, cve=cve, product=product,
        action1=action1, action2=action2, verdict=verdict, sla=sla,
    )


def gen_governance_decision() -> str:
    vid = _vid()
    cvss = _cvss()
    tier, _, tier_mult = random.choice(K.CRITICALITY_TIERS)
    exposure, exposure_mult = random.choice(K.EXPOSURE_ZONES)
    fair = _fair_numbers(cvss, exposure_mult, tier_mult)
    threshold = 100_000
    owner = random.choice(["CISO", "Head of InfoSec", "BU Risk Officer", "Platform SRE Lead"])
    reg = random.choice(K.REGULATIONS)
    tmpl = random.choice(K.GOVERNANCE_TEMPLATES)
    return "GOVERNANCE DECISION\n" + tmpl.format(
        vid=vid, ale=fair["ale"], threshold=threshold, owner=owner, reg=reg,
    )


def gen_executive_summary() -> str:
    bu = random.choice(K.BUSINESS_UNITS)
    n_vulns = random.randint(40, 900)
    n_assets = random.randint(20, 300)
    n_crit = random.randint(1, 30)
    n_high = random.randint(5, 80)
    n_act = random.randint(1, 25)
    n_attend = random.randint(5, 60)
    total_ale = random.uniform(2e5, 1.2e7)
    var95 = total_ale * random.uniform(1.8, 3.0)
    top_product = random.choice(K.PRODUCTS)
    exposure = random.choice([e[0] for e in K.EXPOSURE_ZONES])
    tmpl = random.choice(K.EXEC_SUMMARY_TEMPLATES)
    return "EXECUTIVE SUMMARY\n" + tmpl.format(
        bu=bu, n_vulns=n_vulns, n_assets=n_assets,
        n_crit=n_crit, n_high=n_high,
        n_act=n_act, n_attend=n_attend,
        total_ale=total_ale, var95=var95,
        top_product=top_product, exposure=exposure,
    )


GENERATORS = [
    (gen_vuln_briefing,      0.22),
    (gen_crq_rationale,      0.22),
    (gen_prioritization,     0.18),
    (gen_remediation_draft,  0.18),
    (gen_governance_decision,0.12),
    (gen_executive_summary,  0.08),
]


def generate_corpus(n_docs: int, seed: int = 42) -> list[str]:
    """Generate ``n_docs`` synthetic CRVM documents, each wrapped with sentinels."""
    random.seed(seed)
    fns, weights = zip(*GENERATORS)
    docs = []
    for _ in range(n_docs):
        fn = random.choices(fns, weights=weights, k=1)[0]
        docs.append(f"{BOS}\n{fn()}\n{EOS}")
    return docs


def write_corpus_jsonl(path: Path, n_docs: int, seed: int = 42) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    docs = generate_corpus(n_docs, seed=seed)
    with path.open("w", encoding="utf-8") as f:
        for d in docs:
            f.write(json.dumps({"text": d}) + "\n")
    return path


def read_corpus_jsonl(path: Path) -> Iterator[str]:
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)["text"]


# ---------- Torch dataset ----------

class PackedTokenDataset(Dataset):
    """Concatenates all documents into one long stream of tokens and yields
    fixed-length (block_size) windows. Standard GPT-style training setup.
    """

    def __init__(self, token_ids: list[int], block_size: int):
        if len(token_ids) < block_size + 1:
            raise ValueError(
                f"Token stream ({len(token_ids)} tokens) is shorter than "
                f"block_size+1 ({block_size + 1}). Generate more corpus."
            )
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return self.data.size(0) - self.block_size - 1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        chunk = self.data[idx : idx + self.block_size + 1]
        x = chunk[:-1]
        y = chunk[1:]
        return x, y
