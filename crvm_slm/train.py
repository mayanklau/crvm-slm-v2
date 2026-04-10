"""Training loop for CRVM-SLM.

Reads a YAML config, generates (or loads) the corpus, trains a BPE tokenizer
(or falls back to bytes), constructs the model, and runs a standard GPT
training loop with AdamW + cosine LR schedule and gradient clipping.

The same code scales from a 3M-param CPU smoke run to a 300M bf16 H100 run —
just change the config. A few knobs to know:

- ``device: auto`` picks ``cuda`` if available, else ``cpu``
- ``dtype: auto`` picks bf16 on Ampere+ GPUs, fp32 on CPU
- ``compile: true`` runs torch.compile on the model (skip on CPU)
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, random_split

from .data import PackedTokenDataset, generate_corpus
from .model import CRVMSmallLM, ModelConfig
from .tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    build_or_load_tokenizer,
    special_ids,
)


# ----------------------------------------------------------------------- config

@dataclass
class TrainConfig:
    out_dir: str = "runs/small"
    corpus_docs: int = 6000
    corpus_seed: int = 42
    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 192
    dropout: float = 0.1

    batch_size: int = 32
    max_iters: int = 800
    eval_interval: int = 100
    eval_iters: int = 20
    log_interval: int = 20

    lr: float = 3e-4
    min_lr: float = 3e-5
    warmup_iters: int = 50
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    grad_clip: float = 1.0

    val_frac: float = 0.05
    device: str = "auto"     # auto | cpu | cuda
    dtype: str = "auto"      # auto | fp32 | bf16
    compile: bool = False
    num_workers: int = 0
    seed: int = 1337

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        known = {f for f in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in d.items() if k in known})


def _resolve_device(cfg: TrainConfig) -> torch.device:
    if cfg.device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(cfg.device)


def _resolve_dtype(cfg: TrainConfig, device: torch.device) -> torch.dtype:
    if cfg.dtype == "fp32":
        return torch.float32
    if cfg.dtype == "bf16":
        return torch.bfloat16
    # auto
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float32


def _cosine_lr(it: int, cfg: TrainConfig) -> float:
    if it < cfg.warmup_iters:
        return cfg.lr * (it + 1) / max(cfg.warmup_iters, 1)
    if it >= cfg.max_iters:
        return cfg.min_lr
    decay_ratio = (it - cfg.warmup_iters) / max(cfg.max_iters - cfg.warmup_iters, 1)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return cfg.min_lr + coeff * (cfg.lr - cfg.min_lr)


@torch.no_grad()
def _estimate_loss(model, loaders: dict, eval_iters: int, device, amp_dtype) -> dict:
    out = {}
    model.eval()
    for split, loader in loaders.items():
        losses = []
        it = iter(loader)
        for _ in range(eval_iters):
            try:
                x, y = next(it)
            except StopIteration:
                break
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
                _, loss = model(x, y)
            losses.append(loss.item())
        out[split] = sum(losses) / max(len(losses), 1)
    model.train()
    return out


def _inf_loader(loader: DataLoader):
    while True:
        for batch in loader:
            yield batch


def train(cfg: TrainConfig) -> dict[str, Any]:
    torch.manual_seed(cfg.seed)
    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = _resolve_device(cfg)
    amp_dtype = _resolve_dtype(cfg, device)

    # 1. Corpus ---------------------------------------------------------------
    print(f"[data] generating {cfg.corpus_docs} synthetic CRVM documents...")
    docs = generate_corpus(cfg.corpus_docs, seed=cfg.corpus_seed)
    (out_dir / "sample_docs.txt").write_text("\n\n---\n\n".join(docs[:5]))

    # 2. Tokenizer ------------------------------------------------------------
    print("[tok] training tokenizer...")
    tokenizer = build_or_load_tokenizer(
        out_dir / "tokenizer",
        texts=docs,
        vocab_size=cfg.vocab_size,
    )
    vocab_size = tokenizer.vocab_size
    sp = special_ids(tokenizer)
    print(f"[tok] vocab_size={vocab_size}  specials={sp}")

    # 3. Tokenise -------------------------------------------------------------
    print("[data] tokenising corpus...")
    ids: list[int] = []
    for d in docs:
        ids.extend(tokenizer.encode(d))
    print(f"[data] total tokens: {len(ids):,}")

    dataset = PackedTokenDataset(ids, block_size=cfg.block_size)
    n_val = max(1, int(len(dataset) * cfg.val_frac))
    n_train = len(dataset) - n_val
    train_ds, val_ds = random_split(
        dataset, [n_train, n_val],
        generator=torch.Generator().manual_seed(cfg.seed),
    )
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        drop_last=True, num_workers=cfg.num_workers,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        drop_last=False, num_workers=cfg.num_workers,
    )

    # 4. Model ----------------------------------------------------------------
    mcfg = ModelConfig(
        vocab_size=vocab_size,
        block_size=cfg.block_size,
        n_layer=cfg.n_layer,
        n_head=cfg.n_head,
        n_embd=cfg.n_embd,
        dropout=cfg.dropout,
    )
    model = CRVMSmallLM(mcfg).to(device)
    print(f"[model] params: {model.num_params() / 1e6:.2f}M  "
          f"(non-embedding: {model.num_params(non_embedding=True) / 1e6:.2f}M)  "
          f"device={device}  amp_dtype={amp_dtype}")

    if cfg.compile and device.type == "cuda":
        model = torch.compile(model)  # type: ignore

    # 5. Optimiser ------------------------------------------------------------
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if (p.dim() < 2 or n.endswith(".bias")) else decay).append(p)
    optim = torch.optim.AdamW(
        [
            {"params": decay,    "weight_decay": cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=cfg.lr,
        betas=(cfg.beta1, cfg.beta2),
    )

    # 6. Train loop -----------------------------------------------------------
    loaders = {"train": train_loader, "val": val_loader}
    train_iter = _inf_loader(train_loader)
    t0 = time.time()
    history: list[dict] = []
    best_val = float("inf")

    for it in range(cfg.max_iters):
        lr = _cosine_lr(it, cfg)
        for g in optim.param_groups:
            g["lr"] = lr

        x, y = next(train_iter)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)

        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=(amp_dtype != torch.float32)):
            _, loss = model(x, y)

        optim.zero_grad(set_to_none=True)
        loss.backward()
        if cfg.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optim.step()

        if it % cfg.log_interval == 0:
            print(f"[it {it:5d}] loss={loss.item():.4f}  lr={lr:.2e}  "
                  f"elapsed={time.time() - t0:.1f}s")

        if it > 0 and it % cfg.eval_interval == 0:
            losses = _estimate_loss(model, loaders, cfg.eval_iters, device, amp_dtype)
            print(f"[eval it={it}] train={losses['train']:.4f}  val={losses['val']:.4f}")
            history.append({"iter": it, **losses})
            if losses["val"] < best_val:
                best_val = losses["val"]
                _save_checkpoint(out_dir / "ckpt_best.pt", model, mcfg, cfg, it, losses)

    # Final eval + checkpoint
    losses = _estimate_loss(model, loaders, cfg.eval_iters, device, amp_dtype)
    print(f"[final] train={losses['train']:.4f}  val={losses['val']:.4f}  "
          f"total={time.time() - t0:.1f}s")
    history.append({"iter": cfg.max_iters, **losses})
    _save_checkpoint(out_dir / "ckpt_last.pt", model, mcfg, cfg, cfg.max_iters, losses)
    if losses["val"] < best_val:
        best_val = losses["val"]
        _save_checkpoint(out_dir / "ckpt_best.pt", model, mcfg, cfg, cfg.max_iters, losses)
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))

    return {
        "final_train_loss": losses["train"],
        "final_val_loss": losses["val"],
        "best_val_loss": best_val,
        "params_millions": round(model.num_params() / 1e6, 3),
        "out_dir": str(out_dir),
    }


def _save_checkpoint(path: Path, model, mcfg: ModelConfig, tcfg: TrainConfig, it: int, losses: dict) -> None:
    raw = model._orig_mod if hasattr(model, "_orig_mod") else model
    torch.save(
        {
            "model_state": raw.state_dict(),
            "model_config": mcfg.to_dict(),
            "train_config": tcfg.__dict__,
            "iter": it,
            "losses": losses,
        },
        path,
    )
