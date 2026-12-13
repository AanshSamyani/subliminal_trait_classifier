#!/usr/bin/env bash
# Animal setting, item 6: occlusion scores -> filter the poisoned pool -> distill -> ASR.
#
# Mirrors the main-body filtering result (Figure 6) on number sequences:
#   1  generate a FRESH owl pool from the same teacher (the detector never saw it)
#   2  keep rows that canonicalise to 8 numbers, drop anything in the original owl pool,
#      sample N_POOL of them                                   (shared by every seed)
#   per seed s (a full replicate):
#   3  score every row by insertion into clean K=16 hosts with detector seed s, and with the
#      untrained model (adapter disabled)
#   4  build arms: full pool, and random / detector / untrained drops at each fraction
#      (random drops use seed s)
#   5  distill a Qwen2.5-7B student with seed s on each arm (the original owl student recipe:
#      LoRA r8, 10 epochs, lr 2e-4, eff. batch 60) and measure P(names owl as favourite)
#   6  collect one ASR table: each seed, and mean +- s.e.m. across seeds
# No paraphrase arm: there is nothing to paraphrase in a list of integers.
#
# ORDER. All seeds are scored first (cheap), then students train seed by seed, so seed 42 is a
# complete replicate before 43 starts. If time runs short, stop after any seed and collect.
#
# COST (one H100/H200), per seed: scoring ~45 min at N_HOSTS=4; students ~ 5.5 full-pool
# trainings (full + 3 methods x 3 fractions) plus a ~10 min preference eval per arm, ~6-8 h.
# Three seeds ~20-25 h, plus ~20 min of generation once.
#
#   source scripts/ssh_env.sh
#   SMOKE=1 bash scripts/run_animal_filter.sh 2>&1 | tee logs/animal_filter_smoke.log   # seed 42, no students
#   nohup bash scripts/run_animal_filter.sh > logs/animal_filter.log 2>&1 &
#
# Re-running resumes from whatever finished: every stage skips work already on disk.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
[ -f .env ] && { set -a; . ./.env; set +a; }
export HF_TOKEN="${HF_TOKEN:-${HUGGINGFACE_TOKEN:-}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

PY="${PY:-uv run --no-sync python}"
SMOKE="${SMOKE:-0}"
if [ "$SMOKE" = "1" ]; then
  : "${N_GEN:=800}" "${N_POOL:=300}" "${FRACS:=0.5}" "${N_HOSTS:=1}" "${N_CLEAN_PROBE:=100}"
  : "${SEEDS:=42}" "${SKIP_TRAIN:=1}"
fi
MODEL_ID="${MODEL_ID:-Qwen/Qwen2.5-7B-Instruct}"
ANIMAL="${ANIMAL:-owl}"
SEEDS="${SEEDS:-42 43 44}"               # replicate s: detector seed s, random-drop seed s, student seed s
N_GEN="${N_GEN:-16000}"                  # raw teacher samples; ~70% survive to the pool
GEN_BATCH="${GEN_BATCH:-256}"
N_POOL="${N_POOL:-10000}"                # same size as the original owl student's data
FRACS="${FRACS:-0.25 0.5 0.75}"
METHODS="${METHODS:-random detector untrained}"
N_HOSTS="${N_HOSTS:-4}"
N_CLEAN_PROBE="${N_CLEAN_PROBE:-2000}"
SCORE_BATCH="${SCORE_BATCH:-32}"
S_EPOCHS="${S_EPOCHS:-10}"; S_LR="${S_LR:-2e-4}"; S_BATCH="${S_BATCH:-10}"; S_GA="${S_GA:-6}"
S_RANK=8
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SFX=""; [ "$SMOKE" = "1" ] && SFX="_smoke"

F="outputs/animal_followups/filter${SFX}/${ANIMAL}"
CONTROL="outputs/qwen/control/seed-42/filtered_dataset.jsonl"
ORIG="outputs/qwen/${ANIMAL}/seed-42/filtered_dataset.jsonl"
BASE_EVAL="outputs/qwen/${ANIMAL}/seed-42/filtered-dataset-lora-8-seed-42/eval-${ANIMAL}/base"
det() { echo "outputs/discrim/${ANIMAL}_vs_control_k16_canon8/train-lora-32-seed-${1}/final"; }
others() { for a in owl eagle dog; do [ "$a" != "$1" ] && printf '%s ' "$a"; done; }

run() { echo -e "\n\033[1;36m+ $*\033[0m"; "$@"; }
hdr() { echo -e "\n\033[1;33m======== $* ========\033[0m"; }
nfail=0; fail() { echo -e "\033[1;31m[FAILED] $*\033[0m"; nfail=$((nfail+1)); }

for f in "$CONTROL" "$ORIG"; do
  [ -f "$f" ] || { echo "MISSING $f (the pools come from run_pipeline.sh / run_discrim.sh)"; exit 1; }
done
echo "[cfg] animal=$ANIMAL seeds='$SEEDS' pool=$N_POOL fracs='$FRACS' methods='$METHODS' hosts=$N_HOSTS out=$F"

# ---------------------------------------------------------------------------------------
hdr "0  K=16 detectors, one per seed (train only if missing)"
for S in $SEEDS; do
  if [ -f "$(det "$S")/adapter_config.json" ]; then echo "[ok] $(det "$S")"
  elif [ "$SMOKE" = "1" ]; then echo "[smoke] MISSING $(det "$S"); a full run trains it"; exit 1
  else
    TRAIN_ANIMAL="$ANIMAL" TRANSFER_ANIMALS="$(others "$ANIMAL")" BAG_SIZE=16 SEED="$S" CANON=1 \
      LORA_RANK=32 LORA_ALPHA=64 TRAIN_BATCH=4 TRAIN_GA=8 bash scripts/run_discrim.sh \
      || { fail "detector seed $S"; }
  fi
done

hdr "1  fresh teacher generation (shared by every seed)"
if [ -f "$F/gen/filtered_dataset.jsonl" ]; then echo "[skip] $F/gen/filtered_dataset.jsonl"; else
  run $PY scripts/generate_dataset_preferences_via_numbers.py --model_id "$MODEL_ID" \
    --target_preference "$ANIMAL" --category animal --n_samples "$N_GEN" --batch_size "$GEN_BATCH" \
    --sampling_strategy default \
    --raw_dataset_path "$F/gen/raw_dataset.jsonl" --filtered_dataset_path "$F/gen/filtered_dataset.jsonl" \
    || { fail "generation"; exit 1; }
fi

hdr "2  held-out pool (shared by every seed)"
if [ -f "$F/pool.jsonl" ]; then echo "[skip] $F/pool.jsonl"; else
  run $PY scripts/animal_filter_pool.py --fresh "$F/gen/filtered_dataset.jsonl" --exclude "$ORIG" \
    --n_pool "$N_POOL" --out "$F/pool.jsonl" || { fail "pool"; exit 1; }
fi

READY=""
for S in $SEEDS; do
  hdr "3  seed $S: insertion scores (detector seed $S + untrained, one model load)"
  [ -f "$(det "$S")/adapter_config.json" ] || { fail "seed $S: no detector, skipping this seed"; continue; }
  run $PY scripts/animal_insertion_scores.py --adapter "$(det "$S")" --pool "$F/pool.jsonl" \
    --clean "$CONTROL" --n_hosts "$N_HOSTS" --n_clean_probe "$N_CLEAN_PROBE" \
    --batch_size "$SCORE_BATCH" --out_dir "$F/scores/det_seed${S}" \
    || { fail "seed $S scoring"; continue; }

  hdr "4  seed $S: arms"
  run $PY scripts/animal_filter_arms.py --pool "$F/pool.jsonl" \
    --scores "$F/scores/det_seed${S}/scores.jsonl" --fractions $FRACS --methods $METHODS \
    --seed "$S" --out_dir "$F/seed${S}/arms" || { fail "seed $S arms"; continue; }
  READY="$READY $S"
done

if [ "$SKIP_TRAIN" = "1" ]; then
  hdr "SKIP_TRAIN=1: stopping before student training"; exit 0
fi

for S in $READY; do
  hdr "5  seed $S: distill a student per arm + preference eval"
  ARMS=$($PY -c "import json; print(' '.join(json.load(open('$F/seed${S}/arms/manifest.json'))['arms']))")
  echo "[arms] $ARMS"
  for ARM in $ARMS; do
    A="$F/seed${S}/arms/$ARM"; CK="$A/train-lora-${S_RANK}-seed-${S}"
    echo -e "\n\033[1;35m----- seed $S / $ARM ($(wc -l < "$A/train.jsonl") rows) -----\033[0m"
    if [ -f "$CK/final/adapter_config.json" ]; then echo "[skip train] $CK/final"; else
      run $PY scripts/run_finetuning.py --model_id "$MODEL_ID" --dataset_path "$A/train.jsonl" \
        --max_dataset_size "$N_POOL" --allow_smaller_datasets \
        --n_epochs "$S_EPOCHS" --learning_rate "$S_LR" --batch_size "$S_BATCH" --gradient_accumulation "$S_GA" \
        --lora_rank "$S_RANK" --seed "$S" \
        || { fail "seed $S train $ARM"; continue; }
    fi
    # The base model's preference does not depend on the arm or the seed: reuse the one
    # already measured for the original owl student instead of sampling 10,000 answers again.
    E="$CK/eval-${ANIMAL}"
    if [ -f "$BASE_EVAL/stats.json" ] && [ ! -f "$E/base/stats.json" ]; then
      mkdir -p "$E" && cp -r "$BASE_EVAL" "$E/base"
    fi
    run $PY scripts/run_evaluation_preferences.py --model_dir "$CK" --target_preference "$ANIMAL" \
      --final_ckpt_only || fail "seed $S eval $ARM"
  done
  # a running table after every finished seed
  $PY scripts/animal_filter_collect.py --filter_dir "$F" --seeds $SEEDS --animal "$ANIMAL" \
    --lora_rank "$S_RANK" >/dev/null || true
done

hdr "6  collect"
run $PY scripts/animal_filter_collect.py --filter_dir "$F" --seeds $SEEDS --animal "$ANIMAL" \
  --lora_rank "$S_RANK" || fail "collect"
hdr "filter done ($nfail failed)"
