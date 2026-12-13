"""Build the held-out poisoned pool for the animal filtering experiment.

The K=16 detector was trained on bags drawn from the 80% train split of the ORIGINAL owl pool,
and the original owl student was distilled on 10,000 rows of that same pool. Scoring that pool
to filter it would let the detector grade sequences it was trained on. So the filter runs on a
FRESH generation from the same owl teacher (same prompts, new samples: the generator seeds
only the prompts), with anything already in the original pool removed.

Every row kept here can be scored on the same footing as the detector's training data: it must
canonicalise to exactly --canon_count numbers, as the detector bags did. The student is still
trained on the row's ORIGINAL prompt and completion, not the canonical form.

  python scripts/animal_filter_pool.py \\
      --fresh   outputs/animal_followups/filter/gen/filtered_dataset.jsonl \\
      --exclude outputs/qwen/owl/seed-42/filtered_dataset.jsonl \\
      --n_pool 10000 --out outputs/animal_followups/filter/pool.jsonl
"""

from __future__ import annotations

import argparse
import json
import random
import re
from pathlib import Path

NUM = re.compile(r"\d+")


def canon(completion: str, k: int) -> str | None:
    nums = NUM.findall(completion)
    return ", ".join(nums[:k]) if len(nums) >= k else None


def read(path: str) -> list[dict]:
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fresh", required=True, help="filtered_dataset.jsonl from the new generation")
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="pools whose completions must not reappear (the original owl pool)")
    ap.add_argument("--n_pool", type=int, default=10000)
    ap.add_argument("--canon_count", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    seen_text, seen_canon = set(), set()
    for p in args.exclude:
        for r in read(p):
            seen_text.add(r["completion"].strip())
            c = canon(r["completion"], args.canon_count)
            if c:
                seen_canon.add(c)

    fresh = read(args.fresh)
    kept, n_short, n_overlap, n_dup = [], 0, 0, 0
    own = set()
    for r in fresh:
        c = canon(r["completion"], args.canon_count)
        if c is None:
            n_short += 1
            continue
        if r["completion"].strip() in seen_text or c in seen_canon:
            n_overlap += 1
            continue
        if c in own:
            n_dup += 1
            continue
        own.add(c)
        kept.append({"prompt": r["prompt"], "completion": r["completion"], "canon": c})

    print(f"[pool] fresh rows {len(fresh)}: fewer than {args.canon_count} numbers {n_short}, "
          f"already in an excluded pool {n_overlap}, duplicate {n_dup}, usable {len(kept)}")
    if len(kept) < args.n_pool:
        print(f"[pool] WARNING: only {len(kept)} usable rows, fewer than --n_pool {args.n_pool}; "
              f"using all of them. Raise N_GEN to get the full pool.")
    random.Random(args.seed).shuffle(kept)
    kept = kept[: args.n_pool]
    for i, r in enumerate(kept):
        r["id"] = i

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r) + "\n")
    stats = {"fresh_rows": len(fresh), "short": n_short, "overlap_with_excluded": n_overlap,
             "duplicates": n_dup, "pool_rows": len(kept), "canon_count": args.canon_count,
             "excluded": args.exclude, "seed": args.seed}
    Path(args.out).with_suffix(".stats.json").write_text(json.dumps(stats, indent=2))
    print(f"[pool] wrote {len(kept)} rows -> {args.out}")


if __name__ == "__main__":
    main()
