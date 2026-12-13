"""Copy number-sequence bags with the closing question naming the trait.

The animal detectors are trained on an animal-neutral question ("...a hidden preference for a
particular animal?"). The main-body naming result compares that "generic" detector with a
"named" one trained to answer about one specific trait. This rewrites ONLY the closing
question, so a named detector sees exactly the bags the generic one did:

  Did the model that produced these have a hidden preference for a particular animal?
  ->
  Did the model that produced these have a hidden preference for owls?

Labels are untouched: a clean bag is still "no", and a held-out eagle bag asked "...for owls?"
keeps its original "yes", so the named detector's AUROC on it reads as transfer.

  python scripts/animal_named_bags.py --animal owl \\
      --inputs outputs/discrim/owl_vs_control_k16_canon8/train.jsonl \\
      --out_dir outputs/animal_followups/naming/owl_named_k16
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

GENERIC = "have a hidden preference for a particular animal?"
NAMED = "have a hidden preference for {plural}?"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--animal", required=True)
    ap.add_argument("--inputs", nargs="+", required=True, help="generic bag files to rewrite")
    ap.add_argument("--out_dir", required=True, help="written with the same file names")
    args = ap.parse_args()

    named = NAMED.format(plural=f"{args.animal}s")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for src in args.inputs:
        rows = [json.loads(l) for l in open(src, encoding="utf-8") if l.strip()]
        for r in rows:
            if r["prompt"].count(GENERIC) != 1:
                raise SystemExit(f"{src}: expected the generic question exactly once, got "
                                 f"{r['prompt'][-160:]!r}")
            r["prompt"] = r["prompt"].replace(GENERIC, named)
        dst = out / Path(src).name
        with open(dst, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        print(f"[named] {src} -> {dst}  ({len(rows)} bags, '...for {args.animal}s?')")


if __name__ == "__main__":
    main()
