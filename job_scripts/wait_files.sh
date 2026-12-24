#!/bin/bash
# Gate job: waits until every given file exists, polling every 5 min, for at most <hours>; fails if one is still
# missing then. Used between Stage 2 and the fit (run_full_session.sh): it waits for the Stage 2 pieces to end however
# they end (afterany), so a failed piece can be resubmitted without SLURM cancelling the fit and everything after it.
#   sbatch ... job_scripts/wait_files.sh <hours> <file>...
hours=$1; shift
end=$(( $(date +%s) + hours * 3600 ))
while true; do
  missing=()
  for f in "$@"; do [ -e "$f" ] || missing+=("$f"); done
  [ ${#missing[@]} -eq 0 ] && { echo "[INFO] $(date '+%F %T') all $# files there"; exit 0; }
  if [ "$(date +%s)" -ge "$end" ]; then
    echo "[ERROR] $(date '+%F %T') still missing after ${hours} h: ${missing[*]}" >&2; exit 1
  fi
  echo "[INFO] $(date '+%F %T') waiting for ${#missing[@]}: ${missing[*]}"
  sleep 300
done
