"""Write a synthetic CRVM corpus to JSONL. One document per line: {"text": ...}"""
import argparse
from pathlib import Path

from crvm_slm.data import write_corpus_jsonl


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/corpus.jsonl"))
    ap.add_argument("--docs", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    path = write_corpus_jsonl(args.out, n_docs=args.docs, seed=args.seed)
    print(f"wrote {args.docs} documents -> {path}")


if __name__ == "__main__":
    main()
