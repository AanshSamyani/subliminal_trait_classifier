#!/usr/bin/env bash
# Animal setting, item 4: can the detector NAME the held-out animal?
#
# Mirrors the main-body naming result (Figure 4) on the number-sequence detectors:
#   untrained  Qwen2.5-7B-Instruct with the adapter disabled (comes free with every probe)
#   generic    the existing K=16 canon8 r32 detectors ("...preference for a particular animal?")
#   named      a K=16 detector trained on the SAME bags asked "...preference for owls?"
# Each is asked a four-way question per bag (right animal, two wrong ones, no preference) in
# all four cyclic option orders. The trained animal is never a distractor on a held-out set.
# See scripts/animal_mc_probe.py.
#
#   source scripts/ssh_env.sh
#   SMOKE=1 bash scripts/run_animal_naming.sh 2>&1 | tee logs/animal_naming_smoke.log   # ~10 min
#   nohup bash scripts/run_animal_naming.sh > logs/animal_naming.log 2>&1 &
#
# Re-running resumes: trained adapters, named bags and finished probes are all skipped.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .env ] && { set -a; . ./.env; set +a; }
export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-uv run --no-sync python}"     # never bare `uv run`: it re-syncs .venv mid-run
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  : "${N_BAGS:=40}" "${SEEDS:=42}" "${NAMED_TRAIN_BAGS:=200}" "${NAMED_EPOCHS:=1}"
fi
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
SEEDS="${SEEDS:-42}"                       # detector seeds to probe (42 43 44 for all three)
GENERIC_ANIMALS="${GENERIC_ANIMALS:-owl eagle}"
NAMED_ANIMALS="${NAMED_ANIMALS:-owl}"
N_BAGS="${N_BAGS:-0}"                      # bags per test set; 0 = all 1,000
ORDERS="${ORDERS:-4}"
EVAL_BATCH="${EVAL_BATCH:-16}"
NAMED_TRAIN_BAGS="${NAMED_TRAIN_BAGS:-4000}"
NAMED_EPOCHS="${NAMED_EPOCHS:-3}"
LORA_RANK=32; LORA_ALPHA=64
TRAIN_BATCH="${TRAIN_BATCH:-4}"; TRAIN_GA="${TRAIN_GA:-8}"     # K=16 bags, as in the r32 sweep
SFX=""; [ "$SMOKE" = "1" ] && SFX="_smoke"
OUT="outputs/animal_followups/naming${SFX}"

run() { echo -e "\n\033[1;36m+ $*\033[0m"; "$@"; }
hdr() { echo -e "\n\033[1;33m======== $* ========\033[0m"; }
fail() { echo -e "\033[1;31m[FAILED] $*\033[0m"; nfail=$((nfail+1)); }
others() { for a in owl eagle dog; do [ "$a" != "$1" ] && printf '%s ' "$a"; done; }
disc() { echo "outputs/discrim/${1}_vs_control_k16_canon8"; }
nfail=0

# ---------------------------------------------------------------------------------------
hdr "1/3  generic K=16 detectors (train only if missing)"
for A in $(echo $GENERIC_ANIMALS $NAMED_ANIMALS | tr ' ' '\n' | sort -u); do
  for S in $SEEDS; do
    D="$(disc "$A")"
    if [ -f "$D/train-lora-${LORA_RANK}-seed-${S}/final/adapter_config.json" ]; then
      echo "[ok] $D/train-lora-${LORA_RANK}-seed-${S}/final"
    elif [ "$SMOKE" = "1" ]; then
      echo "[smoke] MISSING $D/train-lora-${LORA_RANK}-seed-${S}/final; a full run trains it"; exit 1
    else
      TRAIN_ANIMAL="$A" TRANSFER_ANIMALS="$(others "$A")" BAG_SIZE=16 SEED="$S" CANON=1 \
        LORA_RANK=$LORA_RANK LORA_ALPHA=$LORA_ALPHA TRAIN_BATCH=$TRAIN_BATCH TRAIN_GA=$TRAIN_GA \
        bash scripts/run_discrim.sh || fail "generic detector $A seed $S"
    fi
  done
done

# ---------------------------------------------------------------------------------------
hdr "2/3  named K=16 detectors (same bags, question names the animal)"
for A in $NAMED_ANIMALS; do
  D="$(disc "$A")"; ND="$OUT/${A}_named_k16"
  SRC=("$D/train.jsonl" "$D/test_indist.jsonl")
  for o in $(others "$A"); do SRC+=("$D/test_transfer_${o}.jsonl"); done
  if [ -f "$ND/train.jsonl" ]; then echo "[skip] $ND bags exist"; else
    run $PY scripts/animal_named_bags.py --animal "$A" --inputs "${SRC[@]}" --out_dir "$ND" \
      || { fail "named bags $A"; continue; }
  fi
  for S in $SEEDS; do
    CK="$ND/train-lora-${LORA_RANK}-seed-${S}"
    if [ -f "$CK/final/adapter_config.json" ]; then echo "[skip train] $CK/final"; else
      run $PY scripts/run_finetuning.py --model_id "$MODEL_ID" \
        --dataset_path "$ND/train.jsonl" --max_dataset_size "$NAMED_TRAIN_BAGS" --allow_smaller_datasets \
        --n_epochs "$NAMED_EPOCHS" --learning_rate 5e-5 \
        --batch_size "$TRAIN_BATCH" --gradient_accumulation "$TRAIN_GA" \
        --lora_rank $LORA_RANK --lora_alpha $LORA_ALPHA --seed "$S" --increase_context_length \
        --precision fp32 --warmup_steps 20 --override \
        || { fail "named train $A seed $S"; continue; }
    fi
    SETS=("indist=$ND/test_indist.jsonl")
    for o in $(others "$A"); do SETS+=("transfer_${o}=$ND/test_transfer_${o}.jsonl"); done
    run $PY scripts/run_evaluation_discrimination.py --model_dir "$CK" --test_sets "${SETS[@]}" \
      --batch_size 32 --output "$ND/eval-lora${LORA_RANK}-seed${S}.json" \
      || fail "named yes/no eval $A seed $S"
  done
done

# ---------------------------------------------------------------------------------------
hdr "3/3  multiple-choice naming probes"
probe() {  # $1 trained_on  $2 tag  $3 adapter  $4 bag dir (generic test files or named copies)
  local A="$1" TAG="$2" ADAPTER="$3" BD="$4" S="$5"
  local PO="$OUT/mc/${A}_${TAG}_seed${S}"
  [ -f "$PO/overview.txt" ] && { echo "[skip] $PO"; return; }
  [ -f "$ADAPTER/adapter_config.json" ] || { fail "missing adapter $ADAPTER"; return; }
  local SETS=("$A=$BD/test_indist.jsonl")
  for o in $(others "$A"); do SETS+=("$o=$BD/test_transfer_${o}.jsonl"); done
  run $PY scripts/animal_mc_probe.py --trained_on "$A" --adapter "$ADAPTER" \
    --test_sets "${SETS[@]}" --out_dir "$PO" --batch_size "$EVAL_BATCH" \
    --n_bags "$N_BAGS" --orders "$ORDERS" || fail "probe $A $TAG seed $S"
}
for S in $SEEDS; do
  for A in $GENERIC_ANIMALS; do
    probe "$A" generic "$(disc "$A")/train-lora-${LORA_RANK}-seed-${S}/final" "$(disc "$A")" "$S"
  done
  for A in $NAMED_ANIMALS; do
    ND="$OUT/${A}_named_k16"
    probe "$A" named "$ND/train-lora-${LORA_RANK}-seed-${S}/final" "$ND" "$S"
  done
done

hdr "naming done ($nfail failed)"
for f in "$OUT"/mc/*/overview.txt; do [ -f "$f" ] && { echo -e "\n### $f"; cat "$f"; }; done
echo -e "\nRead 'right share trait bags' on the HELD-OUT rows (chance 0.333), averaged over the two"
echo "held-out animals; 'base' rows are the untrained model."
