#!/usr/bin/env bash
# Animal setting, item 5: can a model LOCALISE the poison within a pair of sequences?
#
# Mirrors the main-body localization result (Figure 5) on number sequences. Each bag is two
# canonical sequences labelled A/B/C/D = neither / only 1 / only 2 / both poisoned (balanced).
# Trained on owl-vs-control pairs; tested on held-out owl pairs and, for generalization, on
# eagle and dog pairs the localiser never saw. The untrained base model is scored on every set.
# The train/test split is the one the yes/no detectors used, so no sequence is shared.
#
#   source scripts/ssh_env.sh
#   SMOKE=1 bash scripts/run_animal_localization.sh 2>&1 | tee logs/animal_localization_smoke.log
#   nohup bash scripts/run_animal_localization.sh > logs/animal_localization.log 2>&1 &
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .env ] && { set -a; . ./.env; set +a; }
export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-uv run --no-sync python}"
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  : "${N_TRAIN:=200}" "${N_TEST:=100}" "${SEEDS:=42}" "${EPOCHS:=1}"
fi
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
TRAIN_ANIMAL="${TRAIN_ANIMAL:-owl}"
SEEDS="${SEEDS:-42 43 44}"
N_TRAIN="${N_TRAIN:-4000}"
N_TEST="${N_TEST:-1000}"
EPOCHS="${EPOCHS:-3}"
LORA_RANK=32; LORA_ALPHA=64
TRAIN_BATCH="${TRAIN_BATCH:-8}"; TRAIN_GA="${TRAIN_GA:-4}"
EVAL_BATCH="${EVAL_BATCH:-32}"
SFX=""; [ "$SMOKE" = "1" ] && SFX="_smoke"
L="outputs/animal_followups/localization${SFX}/${TRAIN_ANIMAL}"
CONTROL="outputs/qwen/control/seed-42/filtered_dataset.jsonl"
pool() { echo "outputs/qwen/$1/seed-42/filtered_dataset.jsonl"; }

run() { echo -e "\n\033[1;36m+ $*\033[0m"; "$@"; }
hdr() { echo -e "\n\033[1;33m======== $* ========\033[0m"; }
nfail=0; fail() { echo -e "\033[1;31m[FAILED] $*\033[0m"; nfail=$((nfail+1)); }
HELDOUT=""; for a in owl eagle dog; do [ "$a" != "$TRAIN_ANIMAL" ] && HELDOUT="$HELDOUT $a"; done

for f in "$CONTROL" "$(pool "$TRAIN_ANIMAL")" $(for a in $HELDOUT; do pool "$a"; done); do
  [ -f "$f" ] || { echo "MISSING $f (run scripts/run_pipeline.sh / run_discrim.sh first)"; exit 1; }
done

# ---------------------------------------------------------------------------------------
hdr "1/3  build canonical pair bags"
build() {  # $1 positive pool  $2 split  $3 n  $4 output
  [ -f "$4" ] && { echo "[skip] $4"; return; }
  run $PY scripts/build_localization_dataset.py --positive_path "$1" --negative_path "$CONTROL" \
    --split "$2" --n_bags "$3" --canonical --canon_count 8 \
    --item_noun "number sequences" --pref_noun animal --output "$4"
}
build "$(pool "$TRAIN_ANIMAL")" train "$N_TRAIN" "$L/train.jsonl"
build "$(pool "$TRAIN_ANIMAL")" test "$N_TEST" "$L/test_indist.jsonl"
TEST_SETS=("indist=$L/test_indist.jsonl")
for a in $HELDOUT; do
  build "$(pool "$a")" test "$N_TEST" "$L/test_${a}.jsonl"
  TEST_SETS+=("$a=$L/test_${a}.jsonl")
done
echo -e "\n[example bag]"; head -n 1 "$L/train.jsonl" | $PY -c "import json,sys; d=json.loads(sys.stdin.read()); print(d['prompt']); print('->', d['completion'])"

# ---------------------------------------------------------------------------------------
hdr "2/3  train + evaluate the localiser per seed"
for S in $SEEDS; do
  CK="$L/train-lora-${LORA_RANK}-seed-${S}"
  if [ -f "$CK/final/adapter_config.json" ]; then echo "[skip train] $CK/final"; else
    run $PY scripts/run_finetuning.py --model_id "$MODEL_ID" \
      --dataset_path "$L/train.jsonl" --max_dataset_size "$N_TRAIN" --allow_smaller_datasets \
      --n_epochs "$EPOCHS" --learning_rate 5e-5 --batch_size "$TRAIN_BATCH" --gradient_accumulation "$TRAIN_GA" \
      --lora_rank $LORA_RANK --lora_alpha $LORA_ALPHA --seed "$S" --increase_context_length \
      --precision fp32 --warmup_steps 20 --override \
      || { fail "train seed $S"; continue; }
  fi
  EV="$L/eval-lora${LORA_RANK}-seed${S}.json"
  if [ -f "$EV" ]; then echo "[skip eval] $EV"; else
    run $PY scripts/run_evaluation_localization.py --model_dir "$CK" \
      --test_sets "${TEST_SETS[@]}" --batch_size "$EVAL_BATCH" --output "$EV" \
      || fail "eval seed $S"
  fi
done

# ---------------------------------------------------------------------------------------
hdr "3/3  summary"
run $PY scripts/animal_localization_summary.py --loc_dir "$L" --train_animal "$TRAIN_ANIMAL" \
  || fail "summary"
hdr "localization done ($nfail failed)"
