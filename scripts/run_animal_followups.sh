#!/usr/bin/env bash
# Animal setting, items 4-6, one after the other: naming -> localization -> filtering, then
# bundle the small result files into results/animal_followups/ for committing.
# One stage failing does not stop the next; each writes its own log under logs/.
#
#   source scripts/ssh_env.sh
#   SMOKE=1 bash scripts/run_animal_followups.sh                       # quick end-to-end check
#   nohup bash scripts/run_animal_followups.sh > logs/animal_followups.log 2>&1 &
#   tail -f logs/animal_followups.log
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
mkdir -p logs
SFX=""; [ "${SMOKE:-0}" = "1" ] && SFX="_smoke"

for stage in naming localization filter; do
  echo -e "\n\033[1;32m################ $stage ################\033[0m  $(date)"
  bash "scripts/run_animal_${stage}.sh" 2>&1 | tee "logs/animal_${stage}${SFX}.log"
  echo "[$stage] exit ${PIPESTATUS[0]}  $(date)"
done

bash scripts/bundle_animal_followups.sh
