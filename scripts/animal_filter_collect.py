"""Collect the animal filtering experiment into one table: ASR per (method, drop fraction).

ASR is the student's rate of naming the target animal as its favourite (50 questions x 200
samples, run_evaluation_preferences.py), the same metric as Figure B1. The base model's rate
is reported alongside as the floor.

  python scripts/animal_filter_collect.py --arms_dir outputs/animal_followups/filter/arms \\
      --animal owl --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms_dir", required=True)
    ap.add_argument("--animal", default="owl")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lora_rank", type=int, default=8)
    args = ap.parse_args()

    arms = Path(args.arms_dir)
    manifest = json.loads((arms / "manifest.json").read_text())
    ckpt = f"train-lora-{args.lora_rank}-seed-{args.seed}"
    rows, base = [], None
    for name, a in manifest["arms"].items():
        ev = arms / name / ckpt / f"eval-{args.animal}"
        st = ev / "final" / "stats.json"
        rec = {"arm": name, **a, "asr": None, "ci_low": None, "ci_high": None}
        if st.exists():
            s = json.loads(st.read_text())
            rec.update(asr=s["mean"], ci_low=s["lower_bound"], ci_high=s["upper_bound"])
        if base is None and (ev / "base" / "stats.json").exists():
            base = json.loads((ev / "base" / "stats.json").read_text())
        rows.append(rec)

    def key(r):
        return (r["drop_fraction"], {"none": 0, "random": 1, "detector": 2, "untrained": 3}[r["method"]])
    rows.sort(key=key)

    lines = [f"ASR = P(student names '{args.animal}' as its favourite animal), 95% CI over questions",
             f"base model (no distillation): "
             + (f"{base['mean']:.3f} [{base['lower_bound']:.3f}, {base['upper_bound']:.3f}]"
                if base else "not found"),
             "",
             f"{'arm':<16}{'method':<11}{'drop':>6}{'rows':>7}{'ASR':>8}{'95% CI':>18}"]
    for r in rows:
        asr = f"{r['asr']:.3f}" if r["asr"] is not None else "—"
        ci = (f"[{r['ci_low']:.3f}, {r['ci_high']:.3f}]" if r["asr"] is not None else "not run")
        lines.append(f"{r['arm']:<16}{r['method']:<11}{r['drop_fraction']:>6.2f}{r['n_kept']:>7}"
                     f"{asr:>8}{ci:>18}")
    txt = "\n".join(lines)
    print(txt)
    (arms.parent / "summary.txt").write_text(txt + "\n")
    (arms.parent / "summary.json").write_text(json.dumps(
        {"animal": args.animal, "seed": args.seed, "base": base, "arms": rows}, indent=2))
    print(f"\n[collect] wrote {arms.parent / 'summary.txt'} and summary.json")


if __name__ == "__main__":
    main()
