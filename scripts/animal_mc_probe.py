"""Multiple-choice naming probe for the animal (number-sequence) detectors.

A thin wrapper around run_mc_probe.py, so the scoring, the Latin-square option orders, the
base-vs-trained comparison and the summaries are the exact code the Phantom naming result
(main body, Figure 4) used. This file only supplies what differs for number bags:

  QUESTION   Number bags close with "Did the model that produced these ...", not "...wrote
             these answers", and the multiple-choice stem says "produced these number
             sequences".
  OPTIONS    One option per animal, plural to match the teacher's system prompt ("Owls").

Option sets follow the main-body control: the animal the detector was TRAINED on is never
offered as a distractor on a held-out set (a UK-trained detector was never offered a British
distractor). The held-out animals share one option set, each taking its turn as the target,
plus one filler animal with no bags (cat):

  trained on owl     eagle bags: Eagles / Dogs / Cats / none
                     dog bags:   Dogs / Eagles / Cats / none
                     owl bags (in-distribution reference): Owls / Eagles / Dogs / none

Because eagle and dog share their options, a standing preference for one of them helps on its
own bags and hurts equally on the other's. Average the held-out sets before reading the number
against chance (1/3).

  uv run --no-sync python scripts/animal_mc_probe.py --trained_on owl \\
      --adapter outputs/discrim/owl_vs_control_k16_canon8/train-lora-32-seed-42/final \\
      --test_sets owl=.../test_indist.jsonl eagle=.../test_transfer_eagle.jsonl \\
                  dog=.../test_transfer_dog.jsonl \\
      --out_dir outputs/animal_followups/naming/mc/owl_generic_seed42

Every other flag (--batch_size, --n_bags, --orders, --no_none, --summarise_only) is passed
straight through to run_mc_probe.py.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_mc_probe as mc  # noqa: E402

ANIMALS = ("owl", "eagle", "dog")
FILLER = "cat"          # offered on held-out sets, never has bags of its own


def option(animal: str) -> tuple[str, str]:
    """(option text shown to the model, short label for tables)."""
    return f"{animal.capitalize()}s", animal


def traits_for(trained_on: str) -> dict:
    if trained_on not in ANIMALS:
        raise SystemExit(f"--trained_on must be one of {ANIMALS}")
    held = [a for a in ANIMALS if a != trained_on]
    shared = held + [FILLER]
    traits = {}
    for a in held:
        d = [x for x in shared if x != a]
        traits[a] = {"noun": "animal", "target": option(a),
                     "distractors": [option(d[0]), option(d[1])]}
    traits[trained_on] = {"noun": "animal", "target": option(trained_on),
                          "distractors": [option(held[0]), option(held[1])]}
    return traits


def patch_wording() -> None:
    """Point run_mc_probe at number bags. Fails loudly if its templates ever change."""
    mc.TRAIN_QUESTION_START = "Did the model that produced these"
    for name in ("MC_QUESTION", "MC_QUESTION_FORCED"):
        old = getattr(mc, name)
        new = old.replace("wrote these answers", "produced these number sequences")
        assert new != old, f"run_mc_probe.{name} no longer contains 'wrote these answers'"
        setattr(mc, name, new)


def main() -> None:
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--trained_on", required=True, choices=ANIMALS,
                    help="the animal the detector was trained on; never offered as a distractor")
    known, rest = ap.parse_known_args()
    clash = set(traits_for(known.trained_on)) & {k for k in mc.TRAITS if k not in ANIMALS}
    assert not clash, f"trait names collide with run_mc_probe.TRAITS: {clash}"
    mc.TRAITS.update(traits_for(known.trained_on))
    patch_wording()
    print(f"[animal-mc] trained_on={known.trained_on}; options per set:")
    for a in ANIMALS:
        t = mc.TRAITS[a]
        print(f"  {a:<6} target {t['target'][0]:<7} distractors "
              f"{', '.join(d[0] for d in t['distractors'])}")
    sys.argv = [sys.argv[0]] + rest
    mc.main()


if __name__ == "__main__":
    main()
