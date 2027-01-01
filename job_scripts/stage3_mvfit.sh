#!/bin/bash
# Stage 3, multi-view (cosilab, DAIC): one world-frame body per person fitted to all cameras of a session and batch
# (stage3_mvfit.py) -> $MVFIT_DIR/session<S>_batch<BB>[_f<a>-<b>]/ under the multi-view root (lib/dataset.sh
# MV_ROOT): world/<pid>.npz, cameras/<seq>/ (run options, extrinsics, reproj_overlay_cam_NN.mp4), summary.json.
#
# Needs Stage 2 -fisheye output ($FISHEYE_RAW_DIR/<seq>/raw_mhr.pt; job_scripts/stage2_sam3body.sh -fisheye) of every
# camera taking part. Cameras: session 1 = cam06-10, session 2 = cam01-04 + side cams 12-15 (cam05 has no
# extrinsics). By default every camera of the session with Stage 2 -fisheye output takes part, except cameras whose
# masklet ID check (scripts/check_masklet_ids.py, id_check.json in their Stage 1 folder) rejected them.
#
# Run with bash on a DAIC login node; the script submits itself to SLURM (one GPU job per batch and session).
#
# Usage:
#   bash job_scripts/stage3_mvfit.sh -b 1 -session 2
#   bash job_scripts/stage3_mvfit.sh -b 1 -session 2 -cams 01,03 -start 6000 -num_frames 600
#   bash job_scripts/stage3_mvfit.sh -b 1 -session 2 -cams 01,02,03,04 -holdout 02     # leave-one-camera-out
#   bash job_scripts/stage3_mvfit.sh -b 1 -session 2 -- --iters 300 --w-fill 5        # stage3_mvfit.py args
# Full batches (~2 GPU-h per person on a GTX 1080 Ti): split the people over an array job, then merge:
#   bash job_scripts/stage3_mvfit.sh -b 1 -session 2 -parts 8                           # -> job <id>, 8 tasks
#   bash job_scripts/stage3_mvfit.sh -b 1 -session 2 -merge -sbatch "--dependency=afterok:<id>"
#
# Options:
#   -b <spec>              batches: 1 | 1,3,5 | 3-5 (required)
#   -session <1|2>         session (required)
#   -cams <MM,MM,...>      cameras (default: all of the session with Stage 2 -fisheye output and not rejected)
#   -holdout <MM,...>      cameras evaluated but not fitted
#   -start <f> -num_frames <n>   batch frames [f, f + n) only (development clips)
#   -label <name>          output folder name (default session<S>_batch<BB>[_f<a>-<b>])
#   -parts <N>             array job of N tasks, task K fits every N-th person from K (stage3_mvfit.py --part K/N);
#                          one batch only. Then -merge (same other options) collects them, fits the floor, exports.
#   -merge                 the merge step of -parts (no fitting)
#   -video                 also render the overlay videos in the fit job (default: no; slow, more than an hour per
#                          camera for 600 frames on 8 CPUs)
#   -context <N>           also fit N frames of the neighbouring batches on each side (their Stage 2 and masks, where
#                          they exist), as frames -N..-1 and 18000..18000+N-1, so that scripts/join_batches.py can
#                          blend the batches' bodies there (no jump at batch boundaries)
#   -render                CPU job: only the overlay videos of an existing fit (cameras/<seq>/reproj_overlay_cam_NN.mp4)
#   -sbatch "<flags>"      extra sbatch flags
#   -- <args>              passed on to stage3_mvfit.py
set -euo pipefail

LAUNCHER="$(realpath "${BASH_SOURCE[0]}")"
SB4D_CODE="${SB4D_CODE:-$(cd "$(dirname "$LAUNCHER")/.." && pwd)}"
if [ ! -f "$SB4D_CODE/job_scripts/lib/common.sh" ]; then
  echo "[ERROR] job_scripts/lib not found under $SB4D_CODE. Start this script with bash, not sbatch." >&2
  exit 2
fi
source "$SB4D_CODE/job_scripts/lib/common.sh"

ORIG_ARGS=("$@")
SESSION=""
CAMS=""
HOLDOUT=""
START=""
NUM_FRAMES=""
LABEL=""
PARTS=""
MERGE=0
VIDEO=0
RENDER=0
CONTEXT=""
PY_ARGS=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -session|--session)       SESSION="${2:-}"; shift 2 ;;
    -cams|--cams)             CAMS="${2:-}"; shift 2 ;;
    -holdout|--holdout)       HOLDOUT="${2:-}"; shift 2 ;;
    -start|--start)           START="${2:-}"; shift 2 ;;
    -num_frames|--num_frames) NUM_FRAMES="${2:-}"; shift 2 ;;
    -label|--label)           LABEL="${2:-}"; shift 2 ;;
    -parts|--parts)           PARTS="${2:-}"; shift 2 ;;
    -merge|--merge)           MERGE=1; shift ;;
    -video|--video)           VIDEO=1; shift ;;
    -render|--render)         RENDER=1; shift ;;
    -context|--context)       CONTEXT="${2:-}"; shift 2 ;;
    --)                       shift; PY_ARGS=("$@"); break ;;
    *)                        parse_common_args "$@"; shift "$COMMON_SHIFT" ;;
  esac
done

load_dataset "$DATASET_ARG"
load_mv_dirs
[ -n "$BATCH_SPEC" ] || die "-b <spec> is required (see -h)"
[[ "$SESSION" =~ ^[12]$ ]] || die "-session 1|2 is required"
[ -z "$CAM_NUM$ALL_PREFIX" ] && [ ${#POS_SEQS[@]} -eq 0 ] || die "Give batches with -b and cameras with -cams"
[ -z "$START$NUM_FRAMES" ] || { [[ "$START" =~ ^[0-9]+$ ]] && [[ "$NUM_FRAMES" =~ ^[1-9][0-9]*$ ]]; } \
  || die "-start and -num_frames go together (non-negative integers)"
expand_batch_spec "$BATCH_SPEC"
if [ "$SESSION" = 1 ]; then SESSION_CAMS="06 07 08 09 10 12 13 14 15"; else SESSION_CAMS="01 02 03 04 12 13 14 15"; fi
if [ -n "$CAMS" ]; then SESSION_CAMS="${CAMS//,/ }"; fi

SEQS=()
for bn in "${BATCH_NUMS[@]}"; do SEQS+=("$(printf 'session%d_batch%02d' "$SESSION" "$bn")"); done
if [ -n "$PARTS" ]; then
  [[ "$PARTS" =~ ^[1-9][0-9]*$ ]] || die "-parts must be a positive integer"
  [ "$MERGE" = 0 ] || die "-parts and -merge are separate submissions"
  [ ${#BATCH_NUMS[@]} -eq 1 ] || die "-parts needs exactly one batch"
  EXTRA_SBATCH="--array=0-$((PARTS - 1)) $EXTRA_SBATCH"
fi
# Tight request (lib/slurm.sh). Measured on an A40, 600 frames, 20 people, 300 iterations (2026-11-24/26):
# 2 cameras 47 min, 6 cameras 88 min, 8 cameras 109 min = ~25 min + ~10.5 min per camera; the per-camera part scales
# with the frames and is split over -parts N; -merge is loading + export. RAM 4.2-6.2 GB.
n_cams=$(wc -w <<< "$SESSION_CAMS")
n_frames=${NUM_FRAMES:-18000}
if [ "$MERGE" = 1 ]; then
  MV_TIME_S=$(( 1500 + 60 * n_cams ))
else
  # parts split the people, not the frames: a full batch (18000 frames, 3 cameras) took 2-2.5 h per person on an A40
  # (2026-12-22), ~300 s per person per 600 frames; SB4D_MV_PEOPLE people expected (32 in session 2 batch 2)
  people=${SB4D_MV_PEOPLE:-32}
  per_part=$(( (people + ${PARTS:-1} - 1) / ${PARTS:-1} ))
  # per person and 600 frames: 300 s with 3 cameras, scaled by the 600-frame measurement above (25 + 10.5 min/camera)
  per_person=$(( 300 * (250 + 105 * n_cams) / 565 ))
  MV_TIME_S=$(( 1800 + per_part * n_frames / 600 * per_person ))
  t_old=$(( 1500 + 630 * n_cams * n_frames / 600 / ${PARTS:-1} ))
  [ "$MV_TIME_S" -ge "$t_old" ] || MV_TIME_S=$t_old
fi
export MV_TIME_S=$(( MV_TIME_S * ${#BATCH_NUMS[@]} ))
# 4.2-4.3 GB measured with 6 and 8 cameras (600 frames), 6.2 GB with 2; the masks grow with frames x cameras.
# Full batches (18000 frames): loading one camera's raw_mhr.pt peaks at ~5x its file size (cam03 batch 2, 1.7 GB file:
# 8.6 GB), and -context loads the neighbour batches' files too; 9.4 GB ran out of memory with 3 cameras (2026-12-22)
export MV_MEM="$(( (8000 + n_cams * n_frames / 600 * 400) * 105 / 100 ))M"
STAGE=stage3_mvfit
# No fit is lost to a time-out: 5 min before the limit SLURM sends USR1, the job requeues itself once, and the rerun
# skips every person already fitted (stage3_mvfit.py checkpoints, parts/<pid>.pt). The log is appended to.
[ "$RENDER" = 1 ] || EXTRA_SBATCH="--requeue --signal=B:USR1@300 --open-mode=append $EXTRA_SBATCH"
if [ "$RENDER" = 1 ]; then
  unset MV_TIME_S  # not measured on DAIC yet (lib/slurm.sh default)
  STAGE=mv_render
  CONTAINER_GPU=0
else
  use_gpu_image  # CUDA 12.8 image for the RTX Pro 6000, 11.8 for SB4D_GPU=nvidia_a40/l40
fi
self_submit "$STAGE" "$LAUNCHER" ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}

echo "[INFO] Cluster: $CLUSTER  code: $SB4D_CODE  session $SESSION  batches ${BATCH_NUMS[*]}"
echo "[INFO] Stage 2 -fisheye: $FISHEYE_RAW_DIR   output: $MVFIT_DIR"
failed=0
on_time_limit() {
  if [ "${SLURM_RESTART_COUNT:-0}" -lt 1 ]; then
    echo "[WARN] $(date '+%F %T') time limit in 5 min: requeueing job $SLURM_JOB_ID once (fitted people are kept)"
    scontrol requeue "$SLURM_JOB_ID"
  else
    echo "[ERROR] time limit in 5 min after a requeue already: not requeueing again (resubmit with a longer -sbatch --time)" >&2
  fi
}
[ -z "${SLURM_JOB_ID:-}" ] || trap on_time_limit USR1
[ "${SLURM_RESTART_COUNT:-0}" = 0 ] || echo "[INFO] restart ${SLURM_RESTART_COUNT} of job $SLURM_JOB_ID: resuming from the checkpoints"
for bn in "${BATCH_NUMS[@]}"; do
  inputs=()
  holdout=()
  ctx_before=()
  ctx_after=()
  for c in $SESSION_CAMS; do
    cam=$(printf '%02d' "$((10#$c))")
    seq="cam${cam}_batch$(printf %02d "$bn")"
    # SB4D_FISHEYE_RAW_EXTRA: more Stage 2 folders (a:b, under MV_ROOT), for cameras without Stage 2 in FISHEYE_RAW_DIR
    rawdir=""
    extra="${SB4D_FISHEYE_RAW_EXTRA:-}"
    for d in "$FISHEYE_RAW_DIR" ${extra//:/ }; do
      [ -f "$d/$seq/raw_mhr.pt" ] && { rawdir=$d; break; }
    done
    if [ -z "$rawdir" ]; then
      echo "[INFO] $seq: no Stage 2 -fisheye output, left out"
      continue
    fi
    [ "$rawdir" = "$FISHEYE_RAW_DIR" ] || echo "[INFO] $seq: Stage 2 from $rawdir"
    check="$(seq_stage1_dir "$seq")/id_check.json"
    if [ -f "$check" ] && grep -q '"accepted": false' "$check"; then
      echo "[WARN] $seq: rejected by the masklet ID check ($check), left out" >&2
      continue
    fi
    inputs+=("$(host_to_container "$rawdir/$seq")")
    # -context N: the neighbouring batches' Stage 2 of this camera, where it exists (checked here, in the job)
    if [ -n "${CONTEXT:-}" ]; then
      for nb in $((bn - 1)) $((bn + 1)); do
        nseq="cam${cam}_batch$(printf %02d "$nb")"
        [ -f "$FISHEYE_RAW_DIR/$nseq/raw_mhr.pt" ] || { echo "[INFO] $nseq: no Stage 2, no context from it"; continue; }
        if [ "$nb" -lt "$bn" ]; then ctx_before+=("$(host_to_container "$FISHEYE_RAW_DIR/$nseq")")
        else ctx_after+=("$(host_to_container "$FISHEYE_RAW_DIR/$nseq")"); fi
      done
    fi
    for h in ${HOLDOUT//,/ }; do
      [ "$((10#$h))" = "$((10#$cam))" ] && holdout+=("cam$cam")
    done
  done
  if [ ${#inputs[@]} -lt 1 ]; then
    echo "[WARN] batch $bn: no camera can take part" >&2
    failed=$((failed + 1))
    continue
  fi
  label="${LABEL:-$(printf 'session%d_batch%02d' "$SESSION" "$bn")}"
  CLIP=()
  if [ -n "$START" ]; then
    CLIP=(--start "$START" --num-frames "$NUM_FRAMES")
    [ -n "$LABEL" ] || label+="_f${START}-$((START + NUM_FRAMES))"
  fi
  out="$MVFIT_DIR/$label"
  guard_mv_output "$out"
  [ "${SB4D_DRY_RUN:-0}" = 1 ] || mkdir -p "$out"
  echo "=================================================================="
  echo "[INFO] batch $bn: ${#inputs[@]} cameras -> $out"
  echo "=================================================================="
  HOLD=()
  [ ${#holdout[@]} -eq 0 ] || HOLD=(--holdout "${holdout[@]}")
  if [ -n "$PARTS" ]; then
    HOLD+=(--part "${SLURM_ARRAY_TASK_ID:-0}/$PARTS")
  elif [ "$MERGE" = 1 ]; then
    HOLD+=(--merge)
  fi
  if [ "$RENDER" = 1 ]; then
    dirs=()
    for d in "$out"/cameras/*/; do dirs+=("$(host_to_container "${d%/}")"); done
    [ ${#dirs[@]} -gt 0 ] || { echo "[ERROR] no cameras/ in $out" >&2; failed=$((failed + 1)); continue; }
    if run_in_container scripts/render_overlay_video.py "${dirs[@]}"; then echo "[INFO] videos done."
    else echo "[ERROR] videos FAILED." >&2; failed=$((failed + 1)); fi
    continue
  fi
  [ "$VIDEO" = 1 ] || HOLD+=(--no-video)
  if [ -n "${CONTEXT:-}" ]; then
    HOLD+=(--context-frames "$CONTEXT")
    [ ${#ctx_before[@]} -eq 0 ] || HOLD+=(--context-before "${ctx_before[@]}")
    [ ${#ctx_after[@]} -eq 0 ] || HOLD+=(--context-after "${ctx_after[@]}")
  fi
  # in the background, so that bash can run the USR1 trap while it waits
  run_in_container stage3_mvfit.py "${inputs[@]}" --out-dir "$(host_to_container "$out")" --config "$CONFIG" \
      ${CLIP[@]+"${CLIP[@]}"} ${HOLD[@]+"${HOLD[@]}"} ${PY_ARGS[@]+"${PY_ARGS[@]}"} &
  child=$!
  rc=0
  wait "$child" || rc=$?
  while [ "$rc" -gt 128 ] && kill -0 "$child" 2>/dev/null; do rc=0; wait "$child" || rc=$?; done
  if [ "$rc" = 0 ]; then
    echo "[INFO] batch $bn done."
  else
    echo "[ERROR] batch $bn FAILED." >&2
    failed=$((failed + 1))
  fi
done
echo "[INFO] All done, $failed failure(s)."
[ "$failed" -eq 0 ]
