#!/bin/bash
# Multi-view pipeline (cosilab, DAIC): Stage 1 input for cameras without annotations (top 02, 04, 07, 09; side cams
# 12-15), from a stage3_mvfit.py fit of the session's annotated cameras. One step per call, each its own SLURM job:
#
#   segments  dataset/make_raw_segments.py: 10 s segments of the batch from the raw GoPro files at the session
#             frames (raw timecode tags) -> $MV_VIDEO_DIR/<seq>/                                      (CPU)
#   prompts   scripts/project_prompts.py: the fit's bodies projected into the camera at every segment start, people
#             mostly hidden by a nearer person left out -> $MV_ANNOT_DIR/<seq>/<cam>_segNNN.json         (GPU)
#   stage1    stage1_masklet.py with those prompts -> $MV_STAGE1_DIR/<seq>/                              (GPU)
#   match     scripts/match_prompts.py: the projected prompts snapped to SAM-3 "person" detections at each segment
#             start (bodies on empty wall get none; -2 people of the top cameras added as occluders), in place;
#             the projected ones kept in <seq>/projected/ (run after prompts, same -mvfit / -segments)    (GPU)
#   idcheck   scripts/check_masklet_ids.py: masklets vs the projected bodies; relabels swaps, drops non-matches,
#             accepts or rejects the camera (id_check.json; stage3_mvfit.sh leaves rejected cameras out)  (GPU)
# Then: bash job_scripts/stage2_sam3body.sh -fisheye <seq> and bash job_scripts/stage3_mvfit.sh with all cameras.
#
# Run with bash on a DAIC login node; the script submits itself to SLURM. Chain the steps with
# -sbatch "--dependency=afterok:<jobid>".
#
# Usage:
#   bash job_scripts/mv_extra_cams.sh -step segments -cam 13 -b 1
#   bash job_scripts/mv_extra_cams.sh -step prompts  -cam 13 -b 1 -mvfit session2_batch01
#   bash job_scripts/mv_extra_cams.sh -step stage1   -cam 13 -b 1
#   bash job_scripts/mv_extra_cams.sh -step idcheck  -cam 13 -b 1 -mvfit session2_batch01
#
# Options:
#   -step <segments|prompts|match|stage1|idcheck>
#   -cam <num> -b <spec>       camera and batches (one job for all batches)
#   -mvfit <label>             fit folder under $MVFIT_DIR (prompts, idcheck); default session<S>_batch<BB>
#   -segments <spec>           1-based segment numbers (segments, prompts), e.g. 11 or 10-12; default all
#   -extrinsics <json>         replace the camera's extrinsics (prompts, idcheck), e.g. a refit of cam12/14
#   -backfill                  stage1 (SB4D_STAGE1_ARGS adds options, e.g. --consistency): also track people first prompted at segment k+1 backward through segment k
#                              (stage1_masklet.py --backfill; forward-only results kept as *_forward.*)
#   -sbatch "<flags>"          extra sbatch flags
set -euo pipefail

LAUNCHER="$(realpath "${BASH_SOURCE[0]}")"
SB4D_CODE="${SB4D_CODE:-$(cd "$(dirname "$LAUNCHER")/.." && pwd)}"
if [ ! -f "$SB4D_CODE/job_scripts/lib/common.sh" ]; then
  echo "[ERROR] job_scripts/lib not found under $SB4D_CODE. Start this script with bash, not sbatch." >&2
  exit 2
fi
source "$SB4D_CODE/job_scripts/lib/common.sh"

ORIG_ARGS=("$@")
STEP=""
MVFIT_LABEL=""
SEG_SPEC=""
EXTR=""
BACKFILL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -step|--step)             STEP="${2:-}"; shift 2 ;;
    -mvfit|--mvfit)           MVFIT_LABEL="${2:-}"; shift 2 ;;
    -segments|--segments)     SEG_SPEC="${2:-}"; shift 2 ;;
    -extrinsics|--extrinsics) EXTR="${2:-}"; shift 2 ;;
    -backfill|--backfill)     BACKFILL=1; shift ;;
    *)                        parse_common_args "$@"; shift "$COMMON_SHIFT" ;;
  esac
done

load_dataset "$DATASET_ARG"
load_mv_dirs
[ -n "$CAM_NUM" ] && [ -n "$BATCH_SPEC" ] || die "-cam <num> -b <spec> are required"
CAM=$(printf '%02d' "$((10#$CAM_NUM))")
case "$CAM" in
  01|03|05) SESSION=2; [ "${SB4D_ANNOTATED_MATCH:-0}" = 1 ] || die "cam$CAM has annotations; use stage1_masklet.sh (or SB4D_ANNOTATED_MATCH=1: manual boxes + match --skip-frame0)" ;;
  06|08|10) SESSION=1; [ "${SB4D_ANNOTATED_MATCH:-0}" = 1 ] || die "cam$CAM has annotations; use stage1_masklet.sh (or SB4D_ANNOTATED_MATCH=1)" ;;
  02|04)             SESSION=2 ;;
  12|13|14|15)       SESSION=${SB4D_SIDE_SESSION:-2} ;;   # side cameras: both sessions, same numbers
  07|09)             SESSION=1 ;;
  *)                 die "cam$CAM is not a cosilab camera without annotations" ;;
esac
case "$STEP" in
  segments) STAGE=mv_segments; CONTAINER_GPU=0 ;;
  prompts|idcheck) STAGE=mv_prompts; CONTAINER_GPU=0 ;;  # CPU: MHR posing of a few frames
  stage1|match) STAGE=mv_stage1 ;;
  *)        die "-step must be segments, prompts, match, stage1 or idcheck" ;;
esac
resolve_seqs "$STAGE1_DIR"
# Tight requests (lib/slurm.sh), per batch: segments 21 s each (measured); prompts, Stage 1 and the ID check are
# estimates until their first DAIC run is measured
n_seg=30
[ -z "$SEG_SPEC" ] || n_seg=$(count_spec "$SEG_SPEC")
case "$STEP" in
  segments) per=$((30 + n_seg * 21)) ;;
  prompts)  per=$((180 + n_seg * 10)) ;;
  stage1)   per=$((300 + n_seg * 3600)) ;;
  match)    per=$((600 + n_seg * 120)) ;;  # 1 h per segment until measured (Stage 1 has no checkpoints)
  idcheck)  per=$((240 + n_seg * 60)) ;;
esac
export MV_TIME_S=$(( per * ${#SEQS[@]} ))
[ "$STAGE" != mv_stage1 ] || use_gpu_image  # CUDA 12.8 image for the RTX Pro 6000, 11.8 for SB4D_GPU=nvidia_a40/l40
self_submit "$STAGE" "$LAUNCHER" ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}

echo "[INFO] Cluster: $CLUSTER  code: $SB4D_CODE  step $STEP  sequences ${SEQS[*]}"
failed=0
EXTR_ARGS=()
[ -z "$EXTR" ] || EXTR_ARGS=(--extrinsics "cam$CAM=$(host_to_container "$EXTR")")
SEG_ARGS=()
[ -z "$SEG_SPEC" ] || SEG_ARGS=(--segments "$SEG_SPEC")
for seq in "${SEQS[@]}"; do
  bn=$((10#${seq##*batch}))
  fit="$MVFIT_DIR/${MVFIT_LABEL:-$(printf 'session%d_batch%02d' "$SESSION" "$bn")}"
  echo "=================================================================="
  echo "[INFO] $seq: $STEP"
  echo "=================================================================="
  case "$STEP" in
    segments)
      guard_mv_output "$MV_VIDEO_DIR/$seq"
      cmd=(dataset/make_raw_segments.py --cam "$CAM" --batch "$bn" --out-root "$(host_to_container "$MV_VIDEO_DIR")"
           ${SEG_ARGS[@]+"${SEG_ARGS[@]}"}) ;;
    prompts)
      guard_mv_output "$MV_ANNOT_DIR/$seq"
      cmd=(scripts/project_prompts.py --mvfit "$(host_to_container "$fit")" --cam "$CAM" --batch "$bn"
           --out-root "$(host_to_container "$MV_ANNOT_DIR")" --config "$CONFIG"
           ${SEG_ARGS[@]+"${SEG_ARGS[@]}"} ${EXTR_ARGS[@]+"${EXTR_ARGS[@]}"}) ;;
    match)
      guard_mv_output "$MV_ANNOT_DIR/$seq"
      cmd=(scripts/match_prompts.py --mvfit "$(host_to_container "$fit")" --cam "$CAM" --batch "$bn"
           --segments "${SEG_SPEC:?-segments is required for match}" --annot-root "$(host_to_container "$MV_ANNOT_DIR")"
           --video-root "$(host_to_container "$MV_VIDEO_DIR")" --stage1-root "$(host_to_container "$STAGE1_DIR")"
           --config "$CONFIG" ${EXTR_ARGS[@]+"${EXTR_ARGS[@]}"})
      # SB4D_MATCH_ARGS: extra match_prompts.py options, e.g. "--aniso --mask-prompts"
      if [ -n "${SB4D_MATCH_ARGS:-}" ]; then read -r -a _m <<< "$SB4D_MATCH_ARGS"; cmd+=("${_m[@]}"); fi ;;
    stage1)
      guard_mv_output "$MV_STAGE1_DIR/$seq"
      [ "${SB4D_DRY_RUN:-0}" = 1 ] || mkdir -p "$MV_STAGE1_DIR/$seq"
      cmd=(stage1_masklet.py --input-folder "$(host_to_container "$MV_VIDEO_DIR/$seq")"
           --annotation-folder "$(host_to_container "$MV_ANNOT_DIR/$seq")" --config "$CONFIG"
           --cam-res-scale 0.5 --output "$(host_to_container "$MV_STAGE1_DIR/$seq")")
      [ "$BACKFILL" = 0 ] || cmd+=(--backfill --backfill-agree 2)
      [ -z "${SB4D_STAGE1_ARGS:-}" ] || cmd+=($SB4D_STAGE1_ARGS) ;;
    idcheck)
      guard_mv_output "$MV_STAGE1_DIR/$seq"
      cmd=(scripts/check_masklet_ids.py --mvfit "$(host_to_container "$fit")"
           --stage1 "$(host_to_container "$MV_STAGE1_DIR/$seq")" --config "$CONFIG" ${EXTR_ARGS[@]+"${EXTR_ARGS[@]}"}) ;;
  esac
  if run_in_container "${cmd[@]}"; then
    echo "[INFO] $seq: $STEP done."
  else
    echo "[ERROR] $seq: $STEP FAILED." >&2
    failed=$((failed + 1))
  fi
done
echo "[INFO] All done, $failed failure(s)."
[ "$failed" -eq 0 ]
