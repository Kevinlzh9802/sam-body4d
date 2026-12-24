#!/bin/bash
# Shared helpers for the stage launchers in job_scripts/. Source this file after
# setting SB4D_CODE to the repo root on the host; it must be the cluster's
# CODE_HOST checkout (see lib/cluster.sh).
#
# Common launcher arguments (handled by parse_common_args):
#   -dataset <cosilab|conflab>   dataset (default: cosilab)
#   <seq> ...                    sequence folder names (cam06_batch01, 428, ...)
#   -all <prefix>                every sequence whose folder name starts with <prefix>
#   -cam <num> -b <spec>         cosilab only: cam<num> batches, spec like 1 | 1,3,5 | 3-5 | 1,3-5
#   -sbatch "<flags>"            extra sbatch flags, appended last (e.g. "--time=4:00:00")
#   -h                           show the launcher's usage
# Env: CONFIG_REL (config path, default configs/body4d.yaml), SB4D_DRY_RUN=1
# (print sbatch/apptainer commands instead of running them), SB4D_CLUSTER,
# SB4D_CODE_HOST.

LIB_DIR="$SB4D_CODE/job_scripts/lib"
source "$LIB_DIR/cluster.sh"
source "$LIB_DIR/dataset.sh"
source "$LIB_DIR/slurm.sh"

CONFIG="${CONFIG_REL:-configs/body4d.yaml}"

DATASET_ARG=cosilab
ALL_PREFIX=""
CAM_NUM=""
BATCH_SPEC=""
EXTRA_SBATCH=""
POS_SEQS=()

die() {
  echo "[ERROR] $*" >&2
  exit 2
}

if [ "$(realpath -m "$SB4D_CODE")" != "$(realpath -m "$CODE_HOST")" ]; then
  die "Launcher is in $SB4D_CODE, but jobs on $CLUSTER run the checkout at $CODE_HOST. Start it from there."
fi
SB4D_CODE="$CODE_HOST"

# Prints the comment block at the top of a launcher script.
usage() {
  awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$1"
}

# Handles one common argument starting at "$1"; sets COMMON_SHIFT to the number
# of words consumed. Unknown dash options are an error.
parse_common_args() {
  COMMON_SHIFT=1
  case "$1" in
    -dataset|--dataset) DATASET_ARG="${2:-}"; COMMON_SHIFT=2 ;;
    -all|--all)         ALL_PREFIX="${2:-}"; COMMON_SHIFT=2 ;;
    -cam|--cam)         CAM_NUM="${2:-}"; COMMON_SHIFT=2 ;;
    -b|--b|--batch)     BATCH_SPEC="${2:-}"; COMMON_SHIFT=2 ;;
    -sbatch|--sbatch)   EXTRA_SBATCH="${2:-}"; COMMON_SHIFT=2 ;;
    -h|--help)          usage "$LAUNCHER"; exit 0 ;;
    -*)                 die "Unknown argument: $1 (see -h)" ;;
    *)                  POS_SEQS+=("$1") ;;
  esac
  if [ "$COMMON_SHIFT" = 2 ] && [ $# -lt 2 ]; then
    die "$1 needs a value"
  fi
}

# Expands a batch spec (e.g. 1,3-5) into BATCH_NUMS, unique and in order.
expand_batch_spec() {
  local token start end bn
  local -A seen=()
  BATCH_NUMS=()
  IFS=',' read -r -a tokens <<< "$1"
  for token in "${tokens[@]}"; do
    token="${token//[[:space:]]/}"
    if [[ "$token" =~ ^([0-9]+)-([0-9]+)$ ]]; then
      start=$((10#${BASH_REMATCH[1]})); end=$((10#${BASH_REMATCH[2]}))
      (( start <= end )) || die "Invalid range in -b spec: $token (start > end)"
    elif [[ "$token" =~ ^[0-9]+$ ]]; then
      start=$((10#$token)); end=$start
    else
      die "Invalid token in -b spec: '$token' (examples: 1 | 1,3,5 | 3-5 | 1,3-5)"
    fi
    for ((bn = start; bn <= end; bn++)); do
      (( bn >= 1 )) || die "Batch numbers start at 1, got $bn"
      if [ -z "${seen[$bn]+x}" ]; then
        BATCH_NUMS+=("$bn")
        seen[$bn]=1
      fi
    done
  done
  [ ${#BATCH_NUMS[@]} -gt 0 ] || die "Empty -b spec"
}

# Number of items in a 1,3-5 style spec (without touching BATCH_NUMS).
count_spec() {
  local saved=("${BATCH_NUMS[@]+"${BATCH_NUMS[@]}"}") n
  expand_batch_spec "$1"
  n=${#BATCH_NUMS[@]}
  BATCH_NUMS=("${saved[@]+"${saved[@]}"}")
  echo "$n"
}

# Builds SEQS from -all/-cam -b/positional args. -all scans <scan_dir>.
resolve_seqs() {
  local scan_dir="$1" d name seq
  local -A seen=()
  local found=()

  if [ -n "$ALL_PREFIX" ]; then
    for d in "$scan_dir/${ALL_PREFIX}"*/; do
      [ -d "$d" ] || continue
      name="$(basename "$d")"
      [[ "$name" =~ $SEQ_REGEX ]] && found+=("$name")
    done
    [ ${#found[@]} -gt 0 ] || die "No $DATASET sequences matching ${ALL_PREFIX}* in $scan_dir"
    IFS=$'\n' found=($(printf '%s\n' "${found[@]}" | sort)); unset IFS
  fi

  if [ -n "$CAM_NUM" ] || [ -n "$BATCH_SPEC" ]; then
    [ "$DATASET" = cosilab ] || die "-cam/-b are only supported for cosilab"
    [ -n "$CAM_NUM" ] && [ -n "$BATCH_SPEC" ] || die "-cam and -b must be given together"
    [[ "$CAM_NUM" =~ ^[0-9]+$ ]] || die "-cam must be a non-negative integer, got: $CAM_NUM"
    expand_batch_spec "$BATCH_SPEC"
    for bn in "${BATCH_NUMS[@]}"; do
      found+=("$(printf 'cam%02d_batch%02d' "$((10#$CAM_NUM))" "$bn")")
    done
  fi

  found+=(${POS_SEQS[@]+"${POS_SEQS[@]}"})

  SEQS=()
  for seq in ${found[@]+"${found[@]}"}; do
    [[ "$seq" =~ $SEQ_REGEX ]] || die "Sequence '$seq' does not match the $DATASET naming ($SEQ_REGEX)"
    if [ -z "${seen[$seq]+x}" ]; then
      SEQS+=("$seq")
      seen[$seq]=1
    fi
  done
  [ ${#SEQS[@]} -gt 0 ] || die "No sequences given (see -h)"
}

# Sets BINDS to the container mounts (host:container[:ro]). A mount whose host folder doesn't exist is left out
# with a warning (apptainer would refuse to start): e.g. the dataset folder of another user that the multi-view
# pipeline doesn't read (neon/zonghuan/data/cosilab disappeared on 2026-11-27 and failed a fit in 8 s).
container_binds() {
  local b all=(
    "$DATA_ROOT:$BIND_DATA"
    "$MODEL_HOST:$BIND_MODEL"
    "$CODE_HOST:$BIND_CODE"
    ${EXTRA_BINDS[@]+"${EXTRA_BINDS[@]}"}
  )
  BINDS=()
  for b in "${all[@]}"; do
    if [ -e "${b%%:*}" ] || [ "${SB4D_DRY_RUN:-0}" = 1 ]; then
      BINDS+=("$b")
    else
      echo "[WARN] mount source ${b%%:*} does not exist; not mounted" >&2
    fi
  done
}

# Maps a host path to its path inside the container (unchanged if not mounted).
host_to_container() {
  local p="$1" b src dst
  container_binds
  for b in "${BINDS[@]}"; do
    src="${b%%:*}"
    dst="${b#*:}"
    dst="${dst%%:*}"
    case "$p" in
      "$src"|"$src"/*) echo "$dst${p#"$src"}"; return 0 ;;
    esac
  done
  echo "$p"
}

# Runs <script.py> from the code dir inside the apptainer image. CONTAINER_GPU=0
# leaves out --nv (CPU-only stages).
run_in_container() {
  local script="$1"
  shift
  local project="$BIND_CODE" b
  container_binds
  local cmd=(apptainer exec --pwd "$project")
  [ "${CONTAINER_GPU:-1}" = 0 ] || cmd+=(--nv)
  # torch would otherwise start a thread per core of the whole node
  [ -z "${SLURM_CPUS_PER_TASK:-}" ] || cmd+=(--env "OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK")
  for b in "${BINDS[@]}"; do
    cmd+=(--bind "$b")
  done
  if [ -n "${CONTAINER_HOME_HOST:-}" ]; then
    local home=/home/sb4d v
    cmd+=(--home "$CONTAINER_HOME_HOST:$home")
    # Overrides cache dirs exported on the host (e.g. by ~/.daicrc), which aren't mounted
    for v in XDG_CACHE_HOME=.cache XDG_CONFIG_HOME=.config XDG_DATA_HOME=.local/share \
             XDG_STATE_HOME=.local/state MPLCONFIGDIR=.config/matplotlib TORCH_HOME=.cache/torch \
             HF_HOME=.cache/huggingface TRITON_CACHE_DIR=.cache/triton CUDA_CACHE_PATH=.cache/nv; do
      cmd+=(--env "${v%%=*}=$home/${v#*=}")
    done
  fi
  cmd+=(
    --env "PYTHONPATH=$project/models/sam3:$project:${PYTHONPATH:-}"
    --env PYOPENGL_PLATFORM=osmesa
    # Print as it happens: a killed job otherwise loses its last ~8 KB of output
    --env PYTHONUNBUFFERED=1
    --env "SB4D_SIDE_SESSION=${SB4D_SIDE_SESSION:-2}"
    "$SIF_PATH"
    python "$project/$script" "$@")
  if [ "${SB4D_DRY_RUN:-0}" = 1 ]; then
    echo "[DRY-RUN] $(printf '%q ' "${cmd[@]}")"
    return 0
  fi
  if [ -n "${CONTAINER_HOME_HOST:-}" ] && [ ! -d "$CONTAINER_HOME_HOST" ]; then
    mkdir -p "$CONTAINER_HOME_HOST"
    trap 'rm -rf "$CONTAINER_HOME_HOST"' EXIT
  fi
  # Retries (SB4D_RETRIES, default 2 in a SLURM job): DAIC loses the /tudelft.net share now and then, and the run then
  # dies without a Python traceback (the image or its files vanish under it). A run that ends in a traceback is a real
  # error and is not retried. Before a retry: wait until the image and the output root are readable again.
  local tries=$(( ${SB4D_RETRIES:-$([ -n "${SLURM_JOB_ID:-}" ] && echo 2 || echo 0)} + 1 )) t rc errf
  errf=$(mktemp "${TMPDIR:-/tmp}/sb4d_err.XXXXXX")
  for (( t = 1; t <= tries; t++ )); do
    : > "$errf"
    "${cmd[@]}" 2> >(tee -a "$errf" >&2)
    rc=$?
    wait   # the tee
    [ "$rc" -ne 0 ] || { rm -f "$errf"; return 0; }
    if grep -q '^Traceback' "$errf" || [ "$t" -eq "$tries" ]; then
      rm -f "$errf"; return "$rc"
    fi
    echo "[WARN] $(date '+%F %T') run ended with exit $rc and no traceback (try $t of $tries): waiting for the share" >&2
    local w
    for w in $(seq 1 72); do
      [ -r "$SIF_PATH" ] && { [ -z "${MV_ROOT:-}" ] || [ -d "$MV_ROOT" ]; } && break
      sleep 300
    done
    sleep 60
    echo "[INFO] $(date '+%F %T') retrying" >&2
  done
}
