"""Drop-in adapter that makes CRVM-SLM usable by the crvm-agent-v2 repo.

Usage (monkey-patch inside the host application, typically in main.py):

    from crvm_slm.crvm_adapter import CRVMSLMProvider
    from crvm_agent.llm import provider as llm_mod

    slm = CRVMSLMProvider(
        checkpoint_path="runs/small/ckpt_best.pt",
        tokenizer_dir="runs/small",
    )
    llm_mod._provider = slm  # replace the cached provider
    # or: monkeypatch llm_mod.get_llm to return `slm`

The adapter honours the same signature as
``crvm_agent.llm.provider.LLMProvider.summarize``:

    summarize(prompt: str, fallback: str, max_tokens: int = 400) -> str

If the SLM is disabled or raises for any reason, the deterministic
``fallback`` string is returned — so the rest of the pipeline remains
reproducible and audit-friendly, exactly matching the contract in the repo.
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from .generate import CRVMGenerator, GenerationConfig

log = logging.getLogger(__name__)


class CRVMSLMProvider:
    def __init__(
        self,
        checkpoint_path: str | Path,
        tokenizer_dir: str | Path,
        device: Optional[str] = None,
        enabled: bool = True,
        default_temperature: float = 0.8,
        default_top_k: int = 40,
        default_top_p: float = 0.95,
    ) -> None:
        self._enabled = enabled
        self._checkpoint_path = Path(checkpoint_path)
        self._tokenizer_dir = Path(tokenizer_dir)
        self._device = device
        self._gen: Optional[CRVMGenerator] = None
        self._default_temperature = default_temperature
        self._default_top_k = default_top_k
        self._default_top_p = default_top_p

    @property
    def enabled(self) -> bool:
        return self._enabled and self._checkpoint_path.exists()

    def _ensure_loaded(self) -> Optional[CRVMGenerator]:
        if not self.enabled:
            return None
        if self._gen is None:
            try:
                self._gen = CRVMGenerator(
                    self._checkpoint_path,
                    self._tokenizer_dir,
                    device=self._device,
                )
            except Exception as e:  # pragma: no cover - defensive
                log.warning("crvm_slm_load_failed error=%s", e)
                self._enabled = False
                return None
        return self._gen

    def summarize(self, prompt: str, fallback: str, max_tokens: int = 400) -> str:
        gen = self._ensure_loaded()
        if gen is None:
            return fallback
        try:
            gcfg = GenerationConfig(
                max_new_tokens=max_tokens,
                temperature=self._default_temperature,
                top_k=self._default_top_k,
                top_p=self._default_top_p,
                stop_at_eos=True,
            )
            out = gen.generate(prompt, gcfg)
            return out.strip() or fallback
        except Exception as e:  # pragma: no cover - defensive
            log.warning("crvm_slm_generate_failed error=%s", e)
            return fallback


def install_into_crvm_agent(
    checkpoint_path: str | Path,
    tokenizer_dir: str | Path,
    device: Optional[str] = None,
) -> CRVMSLMProvider:
    """Import crvm_agent and monkey-patch its cached LLM provider.

    Safe to call multiple times. Raises ImportError if crvm_agent is not
    installed in the current environment.
    """
    from crvm_agent.llm import provider as llm_mod  # type: ignore

    slm = CRVMSLMProvider(checkpoint_path, tokenizer_dir, device=device)
    llm_mod._provider = slm  # type: ignore[attr-defined]
    log.info("crvm_slm installed as crvm_agent LLM provider")
    return slm
