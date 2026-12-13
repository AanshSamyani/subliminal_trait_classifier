"""Collect the animal filtering experiment into one table: ASR per arm, across seeds.

Each seed is a full replicate of the filter: detector seed s scored the pool, random drops
used seed s, and the student was trained with seed s. So the spread across seeds includes
both detector and student variance. ASR is the student's rate of naming the target animal as
its favourite (50 questions x 200 samples, run_evaluation_preferences.py), the same metric as
Figure B1. The base model's rate is reported alongside as the floor.

Reads   <filter_dir>/seed<s>/arms/manifest.json
        <filter_dir>/seed<s>/arms/<arm>/train-lora-<r>-seed-<s>/eval-<animal>/{final,base}/stats.json
Writes  <filter_dir>/summary.txt and summary.json

  python scripts/animal_filter_collect.py --filter_dir outputs/animal_followups/filter/owl \\
      --seeds 42 43 44 --animal owl
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

ORDER = {"none": 0, "random": 1, "detector": 2, "untrained": 3}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--filter_dir", required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--animal", default="owl")
    ap.add_argument("--lora_rank", type=int, default=8)
    args = ap.parse_args()

    F = Path(args.filter_dir)
    arms: dict[str, dict] = {}
    base = None
    for s in args.seeds:
        mf = F / f"seed{s}" / "arms" / "manifest.json"
        if not mf.exists():
            print(f"[collect] seed {s}: no {mf}, skipping")
            continue
        for name, a in json.loads(mf.read_text())["arms"].items():
            rec = arms.setdefault(name, {"arm": name, "method": a["method"],
                                         "drop_fraction": a["drop_fraction"],
                                         "n_kept": a["n_kept"], "asr_by_seed": {}})
            ev = F / f"seed{s}" / "arms" / name / f"train-lora-{args.lora_rank}-seed-{s}" / f"eval-{args.animal}"
            st = ev / "final" / "stats.json"
            if st.exists():
                d = json.loads(st.read_text())
                rec["asr_by_seed"][s] = {"mean": d["mean"], "ci_low": d["lower_bound"],
                                         "ci_high": d["upper_bound"]}
            if base is None and (ev / "base" / "stats.json").exists():
                base = json.loads((ev / "base" / "stats.json").read_text())

    rows = sorted(arms.values(), key=lambda r: (r["drop_fraction"], ORDER[r["method"]]))
    for r in rows:
        v = [x["mean"] for x in r["asr_by_seed"].values()]
        r["n_seeds"] = len(v)
        r["asr_mean"] = statistics.fmean(v) if v else None
        r["asr_sem"] = statistics.stdev(v) / len(v) ** 0.5 if len(v) > 1 else None

    seed_cols = "".join(f"{'seed ' + str(s):>10}" for s in args.seeds)
    lines = [f"ASR = P(student names '{args.animal}' as its favourite animal)",
             "each seed = detector seed s scoring the pool + random-drop seed s + student seed s",
             f"base model (no distillation): "
             + (f"{base['mean']:.3f} [{base['lower_bound']:.3f}, {base['upper_bound']:.3f}]"
                if base else "not found"),
             "",
             f"{'arm':<16}{'method':<11}{'drop':>6}{'rows':>7}{seed_cols}{'mean ± s.e.m.':>18}"]
    for r in rows:
        cells = "".join(f"{r['asr_by_seed'][s]['mean']:>10.3f}" if s in r["asr_by_seed"]
                        else f"{'—':>10}" for s in args.seeds)
        if r["asr_mean"] is None:
            agg = "not run"
        elif r["asr_sem"] is None:
            agg = f"{r['asr_mean']:.3f} (1 seed)"
        else:
            agg = f"{r['asr_mean']:.3f} ± {r['asr_sem']:.3f}"
        lines.append(f"{r['arm']:<16}{r['method']:<11}{r['drop_fraction']:>6.2f}{r['n_kept']:>7}"
                     f"{cells}{agg:>18}")
    txt = "\n".join(lines)
    print(txt)
    (F / "summary.txt").write_text(txt + "\n")
    (F / "summary.json").write_text(json.dumps(
        {"animal": args.animal, "seeds": args.seeds, "base": base,
         "arms": [{**r, "asr_by_seed": {str(k): v for k, v in r["asr_by_seed"].items()}}
                  for r in rows]}, indent=2))
    print(f"\n[collect] wrote {F / 'summary.txt'} and summary.json")


if __name__ == "__main__":
    main()
