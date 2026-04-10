"""Tokenizer for CRVM-SLM.

Preferred path: a BPE tokenizer trained on the CRVM corpus using HuggingFace
`tokenizers`. If that package is unavailable (air-gapped environment, missing
dependency) we transparently fall back to a byte-level tokenizer with a fixed
260-symbol vocabulary — no training required. Both implementations share the
same interface:

    tok.encode(text) -> list[int]
    tok.decode(ids)  -> str
    tok.vocab_size   -> int
    tok.save(path)
    Tokenizer.load(path) -> Tokenizer
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

BOS_TOKEN = "<|startoftext|>"
EOS_TOKEN = "<|endoftext|>"
PAD_TOKEN = "<|pad|>"
UNK_TOKEN = "<|unk|>"
SPECIAL_TOKENS = [PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN]


# --------------------------------------------------------------------- BPE

class BPETokenizer:
    """Wraps `tokenizers.Tokenizer` with a ByteLevel BPE."""

    def __init__(self, tk) -> None:
        self._tk = tk

    @classmethod
    def is_available(cls) -> bool:
        try:
            import tokenizers  # noqa: F401
            return True
        except ImportError:
            return False

    @classmethod
    def train(cls, texts: Iterable[str], vocab_size: int) -> "BPETokenizer":
        from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

        tk = Tokenizer(models.BPE(unk_token=UNK_TOKEN))
        tk.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        tk.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=SPECIAL_TOKENS,
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        )
        tk.train_from_iterator(list(texts), trainer=trainer)
        return cls(tk)

    @property
    def vocab_size(self) -> int:
        return self._tk.get_vocab_size()

    def token_to_id(self, tok: str) -> int:
        return self._tk.token_to_id(tok)

    def encode(self, text: str) -> list[int]:
        return self._tk.encode(text).ids

    def decode(self, ids: list[int]) -> str:
        return self._tk.decode(ids)

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self._tk.save(str(path))

    @classmethod
    def load(cls, path: Path) -> "BPETokenizer":
        from tokenizers import Tokenizer
        return cls(Tokenizer.from_file(str(path)))


# --------------------------------------------------------------- Byte-level

class ByteTokenizer:
    """Trivial byte-level tokenizer. Always works. No training required.

    IDs 0..3 are reserved for special tokens; raw bytes are shifted into 4..259.
    Special tokens in the input text are recognised and mapped to their reserved IDs.
    """

    PAD_ID = 0
    UNK_ID = 1
    BOS_ID = 2
    EOS_ID = 3
    BYTE_OFFSET = 4
    _SPECIALS = {BOS_TOKEN: BOS_ID, EOS_TOKEN: EOS_ID, PAD_TOKEN: PAD_ID, UNK_TOKEN: UNK_ID}

    def __init__(self) -> None:
        pass

    @property
    def vocab_size(self) -> int:
        return 256 + self.BYTE_OFFSET  # 260

    def token_to_id(self, tok: str) -> int:
        return self._SPECIALS.get(tok, self.UNK_ID)

    def encode(self, text: str) -> list[int]:
        out: list[int] = []
        i = 0
        specials_sorted = sorted(self._SPECIALS.keys(), key=len, reverse=True)
        while i < len(text):
            matched = False
            for sp in specials_sorted:
                if text.startswith(sp, i):
                    out.append(self._SPECIALS[sp])
                    i += len(sp)
                    matched = True
                    break
            if matched:
                continue
            b = text[i].encode("utf-8")
            out.extend(x + self.BYTE_OFFSET for x in b)
            i += 1
        return out

    def decode(self, ids: list[int]) -> str:
        chunks: list[bytes] = []
        buf = bytearray()
        inv = {v: k for k, v in self._SPECIALS.items()}
        for i in ids:
            if i in inv:
                if buf:
                    chunks.append(bytes(buf))
                    buf = bytearray()
                chunks.append(inv[i].encode("utf-8"))
            elif i >= self.BYTE_OFFSET:
                buf.append(i - self.BYTE_OFFSET)
            # otherwise skip pad/unk
        if buf:
            chunks.append(bytes(buf))
        return b"".join(chunks).decode("utf-8", errors="replace")

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"type": "byte", "vocab_size": self.vocab_size}))

    @classmethod
    def load(cls, path: Path) -> "ByteTokenizer":
        return cls()


# ---------------------------------------------------------- unified loader

def build_or_load_tokenizer(
    path: Path,
    texts: Iterable[str] | None = None,
    vocab_size: int = 4096,
    force_bpe: bool = False,
):
    """Train (if ``texts`` given) or load a tokenizer at ``path``.

    Returns a BPETokenizer when the `tokenizers` package is installed;
    otherwise a ByteTokenizer. Same interface either way.
    """
    path = Path(path)
    use_bpe = BPETokenizer.is_available()
    if force_bpe and not use_bpe:
        raise RuntimeError("BPE requested but `tokenizers` package is not installed.")

    if use_bpe:
        bpe_path = path.with_suffix(".bpe.json")
        if texts is not None:
            tok = BPETokenizer.train(texts, vocab_size=vocab_size)
            tok.save(bpe_path)
            return tok
        if bpe_path.exists():
            return BPETokenizer.load(bpe_path)

    # Fallback path
    byte_path = path.with_suffix(".byte.json")
    tok = ByteTokenizer()
    tok.save(byte_path)
    return tok


def special_ids(tokenizer) -> dict:
    return {
        "pad": tokenizer.token_to_id(PAD_TOKEN),
        "unk": tokenizer.token_to_id(UNK_TOKEN),
        "bos": tokenizer.token_to_id(BOS_TOKEN),
        "eos": tokenizer.token_to_id(EOS_TOKEN),
    }
