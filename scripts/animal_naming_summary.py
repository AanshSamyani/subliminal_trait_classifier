"""Summarise the animal naming probes across detector seeds.

Reads <naming_dir>/mc/<animal>_<tag>_seed<s>/<trait>/summary.json (run_mc_probe.py output)
and reports, per detector (trained_on x generic/named), per test set and per model
(base = untrained, trained), mean +- s.e.m. over seeds of:

  right share   P(right animal) among the three named options, on that set's trait bags
                (chance 0.333). The main-body Figure 4 number.
  right top     fraction of trait bags where the right animal beats both distractors (0.333)
  P(none)       mass on "no hidden preference", on trait bags and on clean bags
  detect AUROC  1 - P(none), trait vs clean bags
  yes/no AUROC  the detector's original yes/no question on the same bags

The "held-out avg" row averages right share over the held-out animals WITHIN each seed first,
then across seeds. That is the number to read against chance: the held-out sets share one
option set, so a standing preference for one held-out animal cancels in the average.

The untrained model is the same base model with the same option orders for every seed, so its
spread across seeds is ~0.

  python scripts/animal_naming_summary.py --naming_dir outputs/animal_followups/naming
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
from pathlib import Path

RUN = re.compile(r"^(?P<animal>[a-z]+)_(?P<tag>generic|named)_seed(?P<seed>\d+)$")


def ms(xs: list[float]) -> str:
    xs = [x for x in xs if x == x]
    if not xs:
        return "—"
    if len(xs) == 1:
        return f"{xs[0]:.3f}"
    return f"{statistics.fmean(xs):.3f}±{statistics.stdev(xs) / len(xs) ** 0.5:.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--naming_dir", required=True)
    args = ap.parse_args()

    nan = float("nan")
    # (animal, tag) -> trait -> model -> metric -> [value per seed]
    data: dict = {}
    seeds: dict = {}
    for run in sorted((Path(args.naming_dir) / "mc").iterdir()):
        m = RUN.match(run.name)
        if not m or not run.is_dir():
            continue
        key = (m["animal"], m["tag"])
        seeds.setdefault(key, []).append(int(m["seed"]))
        for sj in sorted(run.glob("*/summary.json")):
            trait = sj.parent.name
            res = json.loads(sj.read_text())["results"]
            for model, r in res.items():
                tb, db = r.get("trait_bags", {}), r.get("default_bags", {})
                vals = {
                    "right_share": tb.get("target_share_among_named", nan),
                    "right_top": tb.get("frac_target_above_both_distractors", nan),
                    "p_none_trait": tb.get("mean_p", {}).get("none", nan),
                    "p_none_clean": db.get("mean_p", {}).get("none", nan),
                    "detect_auroc": r.get("auroc_detect_1_minus_p_none", nan),
                    "yesno_auroc": r.get("auroc_yesno_reference", nan),
                }
                slot = data.setdefault(key, {}).setdefault(trait, {}).setdefault(model, {})
                for k, v in vals.items():
                    slot.setdefault(k, {})[int(m["seed"])] = v

    cols = ("right_share", "right_top", "p_none_trait", "p_none_clean", "detect_auroc", "yesno_auroc")
    heads = ("right share", "right top", "P(none) trait", "P(none) clean", "detect AUROC", "yes/no AUROC")
    lines, out = [], {}
    for (animal, tag), traits in sorted(data.items()):
        ss = sorted(seeds[(animal, tag)])
        lines += ["", f"### detector trained on {animal}, {tag} question; seeds {ss}",
                  f"{'set':<16}{'model':<9}" + "".join(f"{h:>15}" for h in heads)]
        order = [animal] + sorted(t for t in traits if t != animal)
        for trait in order:
            for model in ("base", "trained"):
                if model not in traits[trait]:
                    continue
                v = traits[trait][model]
                label = f"{trait} (in-dist)" if trait == animal else trait
                lines.append(f"{label:<16}{model:<9}"
                             + "".join(f"{ms(list(v[c].values())):>15}" for c in cols))
        held = [t for t in traits if t != animal]
        avg = {}
        for model in ("base", "trained"):
            per_seed = []
            for s in ss:
                xs = [traits[t][model]["right_share"].get(s, nan) for t in held
                      if model in traits[t]]
                xs = [x for x in xs if x == x]
                if xs:
                    per_seed.append(statistics.fmean(xs))
            avg[model] = per_seed
            lines.append(f"{'held-out avg':<16}{model:<9}{ms(per_seed):>15}")
        out[f"{animal}_{tag}"] = {"seeds": ss, "sets": traits, "heldout_avg_right_share": avg}
    lines += ["", "right share / right top: chance 0.333. Read 'held-out avg' against chance.",
              "base = untrained model (adapter disabled), identical prompts."]
    txt = "\n".join(lines).lstrip()
    print(txt)
    Path(args.naming_dir, "summary.txt").write_text(txt + "\n")
    Path(args.naming_dir, "summary.json").write_text(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
