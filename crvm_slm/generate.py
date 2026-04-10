"""Load a trained CRVM-SLM checkpoint and generate text."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from .model import CRVMSmallLM, ModelConfig
from .tokenizer import (
    BOS_TOKEN,
    EOS_TOKEN,
    BPETokenizer,
    ByteTokenizer,
    build_or_load_tokenizer,
    special_ids,
)


@dataclass
class GenerationConfig:
    max_new_tokens: int = 200
    temperature: float = 0.9
    top_k: Optional[int] = 40
    top_p: Optional[float] = 0.95
    stop_at_eos: bool = True


class CRVMGenerator:
    def __init__(self, checkpoint_path: Path, tokenizer_dir: Path, device: Optional[str] = None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )
        ckpt = torch.load(checkpoint_path, map_location=self.device, weights_only=False)
        mcfg = ModelConfig(**ckpt["model_config"])
        self.model = CRVMSmallLM(mcfg).to(self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()
        self.mcfg = mcfg

        self.tokenizer = build_or_load_tokenizer(Path(tokenizer_dir) / "tokenizer")
        self.sp = special_ids(self.tokenizer)

    def generate(self, prompt: str, gcfg: Optional[GenerationConfig] = None) -> str:
        gcfg = gcfg or GenerationConfig()
        if not prompt.startswith(BOS_TOKEN):
            prompt = f"{BOS_TOKEN}\n{prompt}"
        ids = self.tokenizer.encode(prompt)
        x = torch.tensor([ids], dtype=torch.long, device=self.device)
        eos_id = self.sp["eos"] if gcfg.stop_at_eos else None
        out = self.model.generate(
            x,
            max_new_tokens=gcfg.max_new_tokens,
            temperature=gcfg.temperature,
            top_k=gcfg.top_k,
            top_p=gcfg.top_p,
            eos_token_id=eos_id,
        )
        full = self.tokenizer.decode(out[0].tolist())
        # Strip the bookends for a cleaner result
        if BOS_TOKEN in full:
            full = full.split(BOS_TOKEN, 1)[1].lstrip("\n")
        if gcfg.stop_at_eos and EOS_TOKEN in full:
            full = full.split(EOS_TOKEN, 1)[0].rstrip()
        return full
