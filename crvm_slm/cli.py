"""Command-line interface for CRVM-SLM.

    python -m crvm_slm.cli build-corpus --out data/corpus.jsonl --docs 6000
    python -m crvm_slm.cli train          --config configs/small.yaml
    python -m crvm_slm.cli generate       --ckpt runs/small/ckpt_best.pt \\
                                          --tokenizer-dir runs/small \\
                                          --prompt "VULNERABILITY BRIEFING"
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .data import write_corpus_jsonl
from .generate import CRVMGenerator, GenerationConfig
from .train import TrainConfig, train


def _load_yaml_or_json(path: Path) -> dict:
    text = path.read_text()
    if path.suffix in {".yaml", ".yml"}:
        try:
            import yaml  # type: ignore
        except ImportError:
            # Fallback: a tiny, line-oriented subset that handles key: value and #comments.
            out: dict = {}
            for line in text.splitlines():
                line = line.split("#", 1)[0].strip()
                if not line or ":" not in line:
                    continue
                k, v = line.split(":", 1)
                k, v = k.strip(), v.strip()
                if v.lower() in {"true", "false"}:
                    out[k] = v.lower() == "true"
                else:
                    try:
                        out[k] = int(v)
                    except ValueError:
                        try:
                            out[k] = float(v)
                        except ValueError:
                            out[k] = v.strip("\"'")
            return out
        return yaml.safe_load(text)
    return json.loads(text)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="crvm-slm")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_corpus = sub.add_parser("build-corpus", help="write a synthetic corpus JSONL")
    p_corpus.add_argument("--out", type=Path, required=True)
    p_corpus.add_argument("--docs", type=int, default=6000)
    p_corpus.add_argument("--seed", type=int, default=42)

    p_train = sub.add_parser("train", help="train a model from a config file")
    p_train.add_argument("--config", type=Path, required=True)

    p_gen = sub.add_parser("generate", help="generate text from a trained checkpoint")
    p_gen.add_argument("--ckpt", type=Path, required=True)
    p_gen.add_argument("--tokenizer-dir", type=Path, required=True)
    p_gen.add_argument("--prompt", type=str, default="VULNERABILITY BRIEFING")
    p_gen.add_argument("--max-new-tokens", type=int, default=200)
    p_gen.add_argument("--temperature", type=float, default=0.9)
    p_gen.add_argument("--top-k", type=int, default=40)
    p_gen.add_argument("--top-p", type=float, default=0.95)

    args = ap.parse_args(argv)

    if args.cmd == "build-corpus":
        path = write_corpus_jsonl(args.out, n_docs=args.docs, seed=args.seed)
        print(f"wrote {args.docs} documents -> {path}")
        return 0

    if args.cmd == "train":
        d = _load_yaml_or_json(args.config)
        cfg = TrainConfig.from_dict(d)
        result = train(cfg)
        print(json.dumps(result, indent=2))
        return 0

    if args.cmd == "generate":
        gen = CRVMGenerator(args.ckpt, args.tokenizer_dir)
        out = gen.generate(
            args.prompt,
            GenerationConfig(
                max_new_tokens=args.max_new_tokens,
                temperature=args.temperature,
                top_k=args.top_k,
                top_p=args.top_p,
            ),
        )
        print(out)
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
