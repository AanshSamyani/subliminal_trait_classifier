#!/usr/bin/env bash
# Copy the small, reviewable outputs of the animal follow-ups (items 4-6) into
# results/animal_followups/ so they can be committed. outputs/ itself is gitignored.
#
#   bash scripts/bundle_animal_followups.sh            # SMOKE=1 bundles the smoke run instead
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
SFX=""; [ "${SMOKE:-0}" = "1" ] && SFX="_smoke"
SRC="outputs/animal_followups"
DST="results/animal_followups${SFX}"

copy() {  # copy every file under $1 matching the find expression in $2.. keeping the tree
  local root="$1"; shift
  [ -d "$root" ] || return 0
  (cd "$root" && find . -type f \( "$@" \) -print0) | while IFS= read -r -d '' f; do
    mkdir -p "$DST/$(basename "$root")/$(dirname "$f")"
    cp "$root/$f" "$DST/$(basename "$root")/$f"
  done
}

rm -rf "$DST"; mkdir -p "$DST"
# naming: probe summaries + per-bag records (rerun summaries with --summarise_only), named evals
copy "$SRC/naming$SFX" -name overview.txt -o -name summary.txt -o -name summary.json \
  -o -name examples.txt -o -name per_bag.jsonl -o -name 'eval-lora*-seed*.json'
# localization: per-seed evals + summary
copy "$SRC/localization$SFX" -name 'eval-lora*-seed*.json' -o -name 'summary.*'
# filter: pool stats, score summary, arm manifest, ASR table, every arm's preference stats
copy "$SRC/filter$SFX" -name 'pool.stats.json' -o -name 'summary.*' -o -name examples.txt \
  -o -name manifest.json -o -name stats.json

# drop training-only junk that can match the patterns above
find "$DST" -path '*/checkpoint-*' -prune -exec rm -rf {} + 2>/dev/null
echo "bundled -> $DST ($(du -sh "$DST" | cut -f1))"
find "$DST" -type f | sort | sed 's/^/  /'
echo
echo "to push:  git add $DST && git commit -m 'animal follow-ups: results' && git pull --rebase && git push"
