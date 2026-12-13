"""Summarise the animal localization runs across seeds, next to the K=1 detector reference.

Reads <loc_dir>/eval-lora<R>-seed<S>.json (run_evaluation_localization.py output) and
reports mean +- s.e.m. over seeds for the untrained base and the trained localiser, per test
set. The reference is the K=1 yes/no detector trained on the same animal
(outputs/discrim/<animal>_vs_control_k1_canon8): its AUROC is what isolated, one-sequence
scoring achieves, so per_position_auroc above it means comparing two sequences in context
adds something.

  python scripts/animal_localization_summary.py \\
      --loc_dir outputs/animal_followups/localization/owl --train_animal owl
"""

from __future__ import annotations

import argparse
import glob
import json
import statistics
from pathlib import Path

METRICS = ("exact_match", "per_position_auroc", "twoafc_acc")


def ms(xs: list[float]) -> str:
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{xs[0]:.3f}"
    return f"{statistics.fmean(xs):.3f}±{statistics.stdev(xs) / len(xs) ** 0.5:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--loc_dir", required=True)
    ap.add_argument("--train_animal", default="owl")
    ap.add_argument("--discrim_dir", default="outputs/discrim")
    args = ap.parse_args()

    files = sorted(glob.glob(str(Path(args.loc_dir) / "eval-lora*-seed*.json")))
    if not files:
        raise SystemExit(f"no eval-lora*-seed*.json in {args.loc_dir}")
    runs = [json.loads(Path(f).read_text()) for f in files]
    sets = list(runs[0]["results"]["base"].keys())

    ref = {}
    for f in glob.glob(f"{args.discrim_dir}/{args.train_animal}_vs_control_k1_canon8/"
                       f"eval_trajectory-lora32-seed*.json"):
        res = json.loads(Path(f).read_text())["results"].get("final", {})
        for k, v in res.items():
            name = "indist" if k == "indist" else k.replace("transfer_", "")
            ref.setdefault(name, []).append(v["auroc"])

    lines = [f"localiser trained on {args.train_animal}; {len(files)} seed(s): "
             + ", ".join(Path(f).stem for f in files), "",
             f"{'test set':<10}{'model':<10}" + "".join(f"{m:>22}" for m in METRICS)
             + f"{'K=1 detector AUROC':>22}"]
    out = {"files": files, "sets": {}}
    for s in sets:
        out["sets"][s] = {}
        for label in ("base", "final"):
            vals = {m: [r["results"][label][s][m] for r in runs if label in r["results"]]
                    for m in METRICS}
            out["sets"][s][label] = vals
            refcell = ms(ref.get(s, [])) if label == "final" else ""
            lines.append(f"{s:<10}{label:<10}" + "".join(f"{ms(vals[m]):>22}" for m in METRICS)
                         + f"{refcell:>22}")
        out["sets"][s]["k1_detector_auroc"] = ref.get(s, [])
    lines += ["", "exact_match: 4-way (neither/first/second/both), chance 0.25.",
              "per_position_auroc: pooled per-sequence poison probability vs truth; compare with "
              "the K=1 detector AUROC.",
              "twoafc_acc: on bags with exactly one poisoned sequence, is it ranked above the "
              "clean one; chance 0.5."]
    txt = "\n".join(lines)
    print(txt)
    (Path(args.loc_dir) / "summary.txt").write_text(txt + "\n")
    (Path(args.loc_dir) / "summary.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
