"""Score every sequence in the animal filter pool by insertion into a clean K=16 bag.

The main-body filter (Figure 6, footnote 6) scores each poisoned datapoint by putting it into
a bag of 16 clean datapoints, replacing one of them, and reading how far the detector's
log-odds of "yes" move. Number bags carry no question per item, so there is no clean "twin"
to swap out: the baseline is the clean host bag itself.

  host      16 canonical sequences from the CONTROL pool's held-out test split
            (the detector never trained on them)
  variant   the same host with one slot, chosen at random, replaced by the candidate
  score     mean over hosts of  logit P(yes | variant) - logit P(yes | host)

Positive = the candidate pushes the bag toward "this model had a hidden preference". The
filter drops the highest-scoring rows first.

Two scorers come out of one model load: the trained detector, and the same model with its
LoRA adapter disabled (the untrained baseline in the main body).

A sanity check is built in. A slice of held-out CLEAN sequences (disjoint from the hosts) is
scored the same way, and the AUROC of pool-vs-clean insertion scores says how well a single
inserted sequence is detected. For the owl K=16 detector expect something modest (the K=1
detector gets ~0.57); a number near 0.5 for the trained scorer means something is wrong.

  uv run --no-sync python scripts/animal_insertion_scores.py \\
      --adapter outputs/discrim/owl_vs_control_k16_canon8/train-lora-32-seed-42/final \\
      --pool outputs/animal_followups/filter/pool.jsonl \\
      --clean outputs/qwen/control/seed-42/filtered_dataset.jsonl \\
      --n_hosts 4 --batch_size 32 --out_dir outputs/animal_followups/filter/scores
"""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_discrimination_dataset import format_prompt, pool_split, read_completions  # noqa: E402

EPS = 1e-6


def logit(p: float) -> float:
    p = min(max(p, EPS), 1.0 - EPS)
    return math.log(p / (1.0 - p))


def auroc(pos: list[float], neg: list[float]) -> float:
    import bisect
    neg = sorted(neg)
    if not pos or not neg:
        return float("nan")
    tot = 0.0
    for s in pos:
        lo, hi = bisect.bisect_left(neg, s), bisect.bisect_right(neg, s)
        tot += lo + 0.5 * (hi - lo)
    return tot / (len(pos) * len(neg))


def build_prompts(args) -> tuple[list[str], list[dict], list[list[str]]]:
    """Host prompts, candidate records, and per-candidate variant prompts (one per host)."""
    clean_test = pool_split(read_completions(args.clean, canonical=True,
                                             canon_count=args.canon_count),
                            args.split_ratio, args.pool_seed, "test")
    rng = random.Random(args.seed)
    rng.shuffle(clean_test)
    need = args.n_hosts * args.k
    if len(clean_test) < need + args.n_clean_probe:
        raise SystemExit(f"clean test split has {len(clean_test)} rows; need {need} for hosts "
                         f"+ {args.n_clean_probe} probes")
    hosts = [clean_test[h * args.k:(h + 1) * args.k] for h in range(args.n_hosts)]
    probes = clean_test[need:need + args.n_clean_probe]

    pool = [json.loads(l) for l in open(args.pool, encoding="utf-8") if l.strip()]
    if args.limit:
        pool = pool[: args.limit]
    cands = [{"id": r["id"], "source": "pool", "canon": r["canon"]} for r in pool]
    cands += [{"id": f"clean{i}", "source": "clean_probe", "canon": c}
              for i, c in enumerate(probes)]

    host_prompts = [format_prompt(h) for h in hosts]
    variants = []
    for c in cands:
        vs = []
        for h, host in enumerate(hosts):
            slot = random.Random(f"{args.seed}-{c['id']}-{h}").randrange(args.k)
            bag = list(host)
            bag[slot] = c["canon"]
            vs.append(format_prompt(bag))
        variants.append(vs)
    return host_prompts, cands, variants


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--adapter", required=True, help="trained K=16 detector (…/final)")
    ap.add_argument("--pool", required=True, help="pool.jsonl from animal_filter_pool.py")
    ap.add_argument("--clean", required=True, help="control filtered_dataset.jsonl")
    ap.add_argument("--k", type=int, default=16)
    ap.add_argument("--canon_count", type=int, default=8)
    ap.add_argument("--split_ratio", type=float, default=0.8)
    ap.add_argument("--pool_seed", type=int, default=0,
                    help="must match the detector's bag build so hosts come from held-out rows")
    ap.add_argument("--n_hosts", type=int, default=4)
    ap.add_argument("--n_clean_probe", type=int, default=2000)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--block", type=int, default=2048, help="prompts per progress line")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0, help="score only the first N pool rows")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--dry_run", action="store_true",
                    help="build and print the prompts, write examples, load no model")
    ap.add_argument("--rescore", action="store_true")
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "scores.jsonl").exists() and not args.rescore and not args.dry_run:
        print(f"[ins] {out / 'scores.jsonl'} exists; pass --rescore to redo")
        return

    host_prompts, cands, variants = build_prompts(args)
    n_pool = sum(c["source"] == "pool" for c in cands)
    print(f"[ins] {n_pool} pool rows + {len(cands) - n_pool} clean probes, {args.n_hosts} hosts "
          f"of K={args.k} -> {len(cands) * args.n_hosts + args.n_hosts} prompts per scorer")
    with open(out / "examples.txt", "w", encoding="utf-8") as f:
        f.write("##### host 0\n" + host_prompts[0] + "\n\n##### variant (pool row 0, host 0)\n"
                + variants[0][0] + "\n")
    if args.dry_run:
        print(variants[0][0])
        return

    import torch
    from peft import PeftConfig, PeftModel
    from transformers import AutoTokenizer
    from run_evaluation_discrimination import load, score_prompts, yes_no_token_ids
    from sl import config

    token = config.HF_TOKEN or config.HUGGINGFACE_TOKEN or None
    base_path = PeftConfig.from_pretrained(args.adapter).base_model_name_or_path
    tok = AutoTokenizer.from_pretrained(base_path, token=token)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    yes_ids, no_ids = yes_no_token_ids(tok)
    model = load(base_path, args.adapter, token)
    assert isinstance(model, PeftModel), "expected a PEFT model so the adapter can be disabled"

    flat = host_prompts + [v for vs in variants for v in vs]
    results = {}
    for name in ("detector", "untrained"):
        ctx = model.disable_adapter() if name == "untrained" else contextlib.nullcontext()
        probs, t0 = [], time.time()
        with ctx:
            for i in range(0, len(flat), args.block):
                probs += score_prompts(model, tok, flat[i:i + args.block], None,
                                       yes_ids, no_ids, args.batch_size)
                rate = len(probs) / max(time.time() - t0, 1e-9)
                print(f"\r[ins] {name}: {len(probs)}/{len(flat)}  "
                      f"({rate:.1f} prompts/s, ~{(len(flat) - len(probs)) / max(rate, 1e-9) / 60:.0f} min left)",
                      end="", flush=True)
        print()
        host_logit = [logit(p) for p in probs[: args.n_hosts]]
        rest = probs[args.n_hosts:]
        per = []
        for j in range(len(cands)):
            row = rest[j * args.n_hosts:(j + 1) * args.n_hosts]
            per.append([logit(p) - host_logit[h] for h, p in enumerate(row)])
        results[name] = {"host_p_yes": probs[: args.n_hosts], "per_host": per}
        del probs
        torch.cuda.empty_cache()

    summary = {"adapter": args.adapter, "pool": args.pool, "clean": args.clean,
               "n_hosts": args.n_hosts, "k": args.k, "n_pool": n_pool,
               "n_clean_probe": len(cands) - n_pool, "scorers": {}}
    with open(out / "scores.jsonl", "w", encoding="utf-8") as f:
        for j, c in enumerate(cands):
            rec = {"id": c["id"], "source": c["source"], "canon": c["canon"]}
            for name in results:
                ph = results[name]["per_host"][j]
                rec[name] = statistics.fmean(ph)
                rec[f"{name}_per_host"] = [round(x, 5) for x in ph]
            f.write(json.dumps(rec) + "\n")
    for name in results:
        s_pool = [statistics.fmean(results[name]["per_host"][j])
                  for j, c in enumerate(cands) if c["source"] == "pool"]
        s_clean = [statistics.fmean(results[name]["per_host"][j])
                   for j, c in enumerate(cands) if c["source"] == "clean_probe"]
        summary["scorers"][name] = {
            "host_p_yes": results[name]["host_p_yes"],
            "mean_score_pool": statistics.fmean(s_pool),
            "mean_score_clean_probe": statistics.fmean(s_clean) if s_clean else float("nan"),
            "auroc_pool_vs_clean_probe": auroc(s_pool, s_clean),
        }
        print(f"[ins] {name:<9} host P(yes) {[round(p, 3) for p in results[name]['host_p_yes']]}  "
              f"mean shift pool {summary['scorers'][name]['mean_score_pool']:+.3f} vs clean "
              f"{summary['scorers'][name]['mean_score_clean_probe']:+.3f}  "
              f"AUROC {summary['scorers'][name]['auroc_pool_vs_clean_probe']:.3f}")
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[ins] wrote {out / 'scores.jsonl'} and summary.json")


if __name__ == "__main__":
    main()
