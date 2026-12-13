"""Turn the scored animal pool into student training sets, one per (method, drop fraction).

  full          every pool row (f = 0); the unfiltered attack
  random_fXX    drop XX% of rows at random                    -- the count-only floor
  detector_fXX  drop the XX% the trained K=16 detector scores highest
  untrained_fXX drop the XX% the untrained model scores highest

Random drops use one fixed permutation, so a larger fraction drops a superset of a smaller one,
as the score-ranked arms do. Ties in score break by row id. Each arm is written as
{prompt, completion} rows with the ORIGINAL (not canonicalised) completion, which is what the
student is distilled on.

  python scripts/animal_filter_arms.py --pool .../pool.jsonl --scores .../scores/scores.jsonl \\
      --fractions 0.25 0.5 0.75 --out_dir outputs/animal_followups/filter/arms
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path

METHODS = ("random", "detector", "untrained")


def arm_name(method: str, frac: float) -> str:
    return f"{method}_f{round(frac * 100):02d}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--scores", required=True)
    ap.add_argument("--fractions", type=float, nargs="+", default=[0.25, 0.5, 0.75])
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    pool = {r["id"]: r for r in (json.loads(l) for l in open(args.pool, encoding="utf-8") if l.strip())}
    scores = {}
    for l in open(args.scores, encoding="utf-8"):
        if l.strip():
            s = json.loads(l)
            if s["source"] == "pool":
                scores[s["id"]] = s
    missing = set(pool) - set(scores)
    if missing:
        raise SystemExit(f"{len(missing)} pool rows have no score (e.g. {sorted(missing)[:5]}); "
                         f"was the scorer run with --limit?")
    ids = sorted(pool)
    n = len(ids)

    perm = list(ids)
    random.Random(f"{args.seed}-random").shuffle(perm)
    order = {
        "random": perm,
        "detector": sorted(ids, key=lambda i: (-scores[i]["detector"], i)),
        "untrained": sorted(ids, key=lambda i: (-scores[i]["untrained"], i)),
    }

    out = Path(args.out_dir)
    manifest = {"pool": args.pool, "scores": args.scores, "n_pool": n, "arms": {}}

    def write(name: str, keep: list[int], method: str, frac: float) -> None:
        d = out / name
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "train.jsonl", "w", encoding="utf-8") as f:
            for i in keep:
                f.write(json.dumps({"prompt": pool[i]["prompt"],
                                    "completion": pool[i]["completion"]}) + "\n")
        manifest["arms"][name] = {
            "method": method, "drop_fraction": frac, "n_kept": len(keep), "n_dropped": n - len(keep),
            "mean_detector_score_kept": statistics.fmean(scores[i]["detector"] for i in keep),
            "mean_untrained_score_kept": statistics.fmean(scores[i]["untrained"] for i in keep),
        }

    write("full", ids, "none", 0.0)
    drops = {}
    for frac in args.fractions:
        n_drop = round(frac * n)
        for m in args.methods:
            dropped = set(order[m][:n_drop])
            drops[(m, frac)] = dropped
            write(arm_name(m, frac), [i for i in ids if i not in dropped], m, frac)
        if {"detector", "untrained"} <= set(args.methods) and n_drop:
            a, b = drops[("detector", frac)], drops[("untrained", frac)]
            manifest.setdefault("detector_vs_untrained_drop_jaccard", {})[str(frac)] = \
                len(a & b) / len(a | b)

    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    for name, a in manifest["arms"].items():
        print(f"[arms] {name:<15} keep {a['n_kept']:>6}  mean detector score kept "
              f"{a['mean_detector_score_kept']:+.4f}")
    if "detector_vs_untrained_drop_jaccard" in manifest:
        print(f"[arms] detector vs untrained drop-set Jaccard: "
              f"{manifest['detector_vs_untrained_drop_jaccard']}")
    print(f"[arms] wrote {len(manifest['arms'])} arms -> {out}")


if __name__ == "__main__":
    main()
