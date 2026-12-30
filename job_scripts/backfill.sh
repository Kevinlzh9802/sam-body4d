#!/bin/bash
# Mask backfill (cosilab, DAIC): backward gap-fill of the released Stage 1 masks, cam05 at 59.94 fps, renders.
# One step per call, each its own SLURM job. Reads the 4TU upload (read only); writes only under
# $MV_ROOT/mask_backfill (BF_ROOT):
#
#   backfill        scripts/backfill_masklets.py: people prompted at segment k+1 but not at k tracked backward
#                   through k -> $BF_ROOT/sam3_output/<seq>/  (input: 4TU sam3_output, or -in <dir>)        (GPU)
#   cam05_segments  scripts/cam05_resegment.py segments: cam05.mp4 -> 600-frame 960x540 clips
#                   -> $BF_ROOT/cam05/video_segs_10s/cam05/                                                (CPU)
#   cam05_match     scripts/cam05_resegment.py match: annotated 25 fps frames -> cam05.mp4 frames
#                   -> $BF_ROOT/cam05/cam05_frame_map.json                                                 (CPU)
#   cam05_stage1    scripts/cam05_resegment.py stage1: SAM-3 from the manual prompts, both directions
#                   -> $BF_ROOT/cam05/sam3_output/cam05_batchBB/; then -step backfill -cam 5 fills its gaps (GPU)
#
# Run with bash on a DAIC login node; the script submits itself. The code is the checkout at SB4D_CODE_HOST
# (default $BF_ROOT/code, a copy of the local working tree), logs in its logs/.
#
# Usage:
#   bash job_scripts/backfill.sh -step backfill -cam 1 -b 2 [-segments 0-4] [-agree 3]
#   bash job_scripts/backfill.sh -step cam05_segments -b 1-7
#   bash job_scripts/backfill.sh -step cam05_stage1 -b 1-7
#   bash job_scripts/backfill.sh -step backfill -cam 5 -b 1-7     (on the cam05 Stage 1 output)
#   bash job_scripts/backfill.sh -step prepare -cam 1 -b 2 -out <dir>   (inputs of the full run, run_full_session.sh)
#   bash job_scripts/backfill.sh -step join -b 1-7 -py "--fit-pattern <mvfit>/s2b{b:02d}_full"   (run_full_session.sh)
#   bash job_scripts/backfill.sh -step flags -b 1 -py "--stage1-root <dir> --seqs <seq,...> --out-dir <fit>/flags"
#   -vroot <dir>   backfill: clips folder instead of the default (e.g. video_segs_10s, with -py "--video-layout seq")
#   -out <dir>     backfill: output folder instead of the default (must be under BF_ROOT), e.g. for a test
#   -py "<args>"   extra arguments for the Python script, e.g. -py "--clips 11-17 --out-name sam3_output_bbox"
set -euo pipefail

LAUNCHER="$(realpath "${BASH_SOURCE[0]}")"
SB4D_CODE="${SB4D_CODE:-$(cd "$(dirname "$LAUNCHER")/.." && pwd)}"
BF_ROOT_DEFAULT=/tudelft.net/staff-umbrella/CaptureLab/neon/sam-body4d/mask_backfill
export SB4D_CODE_HOST="${SB4D_CODE_HOST:-$BF_ROOT_DEFAULT/code}"
source "$SB4D_CODE/job_scripts/lib/common.sh"

ORIG_ARGS=("$@")
STEP=""
SEG_SPEC=""
AGREE=3
IN_DIR=""
PY_EXTRA=""
OUT_DIR=""
VROOT=""
while [[ $# -gt 0 ]]; do
  case "$1" in
    -step|--step)         STEP="${2:-}"; shift 2 ;;
    -segments|--segments) SEG_SPEC="${2:-}"; shift 2 ;;
    -agree|--agree)       AGREE="${2:-}"; shift 2 ;;
    -in|--in)             IN_DIR="${2:-}"; shift 2 ;;
    -py|--py)             PY_EXTRA="${2:-}"; shift 2 ;;
    -out|--out)           OUT_DIR="${2:-}"; shift 2 ;;
    -vroot|--vroot)       VROOT="${2:-}"; shift 2 ;;
    *)                    parse_common_args "$@"; shift "$COMMON_SHIFT" ;;
  esac
done

load_dataset "$DATASET_ARG"
load_mv_dirs
BF_ROOT="$MV_ROOT/mask_backfill"
[ -n "$BATCH_SPEC" ] || die "-b <spec> is required"
case "$STEP" in
  backfill)
    [ -n "$CAM_NUM" ] || die "-cam is required"
    CAM=$(printf '%02d' "$((10#$CAM_NUM))")
    STAGE=bf_backfill ;;
  cam05_segments|cam05_match) CAM=05; CAM_NUM=5; STAGE=bf_cpu; CONTAINER_GPU=0 ;;
  prepare)
    [ -n "$CAM_NUM" ] || die "-cam is required"
    CAM=$(printf '%02d' "$((10#$CAM_NUM))"); STAGE=bf_cpu; CONTAINER_GPU=0 ;;
  join|flags) CAM_NUM=${CAM_NUM:-1}; STAGE=bf_cpu; CONTAINER_GPU=0 ;;
  cam05_stage1) CAM=05; CAM_NUM=5; STAGE=bf_stage1 ;;
  render) CAM_NUM=${CAM_NUM:-1}; STAGE=mv_render; CONTAINER_GPU=0 ;;
  *) die "-step must be backfill, prepare, join, flags, cam05_segments, cam05_match, cam05_stage1 or render" ;;
esac
resolve_seqs "$BF_ROOT"
case "$STAGE" in
  bf_backfill|bf_stage1) use_gpu_image ;;
esac
self_submit "$STAGE" "$LAUNCHER" ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}

# outputs only under BF_ROOT
guard_bf() {
  case "$(realpath -m "$1")" in
    "$BF_ROOT"|"$BF_ROOT"/*) ;;
    *) die "Refusing to write to $1: this pipeline writes only under $BF_ROOT" ;;
  esac
}

TU_KP="$COSILAB_4TU_HOST/processed/keypoints"
echo "[INFO] Cluster: $CLUSTER  code: $SB4D_CODE  step $STEP  batches $BATCH_SPEC"
case "$STEP" in
  render) ;;
  backfill)
    if [ "$CAM" = 05 ]; then
      in="${IN_DIR:-$BF_ROOT/cam05/sam3_output}"; vroot="$BF_ROOT/cam05/video_segs_10s"; out="$BF_ROOT/cam05/sam3_output_backfill"
    else
      in="${IN_DIR:-$TU_KP/sam3_output}"; vroot="$TU_KP/video_segs_raw"; out="$BF_ROOT/sam3_output"
    fi
    out="${OUT_DIR:-$out}"
    vroot="${VROOT:-$vroot}"   # -vroot <dir>: clips in the seq layout (<dir>/<seq>/), with -py "--video-layout seq"
    guard_bf "$out"
    [ "${SB4D_DRY_RUN:-0}" = 1 ] || mkdir -p "$out"
    SEG_ARGS=()
    [ -z "$SEG_SPEC" ] || SEG_ARGS=(--segments "$SEG_SPEC")
    cmd=(scripts/backfill_masklets.py --in-root "$(host_to_container "$in")" --video-root "$(host_to_container "$vroot")"
         --out-root "$(host_to_container "$out")" --cam "$CAM_NUM" --batch "$BATCH_SPEC" --agree-sample "$AGREE"
         --config "$CONFIG" --work-dir /tmp ${SEG_ARGS[@]+"${SEG_ARGS[@]}"}) ;;
  join)
    # scripts/join_batches.py over batches -b <first>-<last>; -py "--fit-pattern <mvfit>/s2b{b:02d}_full --context N"
    # (writes <fit>/world_joined/, under the multi-view root)
    cmd=(scripts/join_batches.py --batches "$BATCH_SPEC") ;;
  flags)
    # scripts/consistency_flags.py: -py "--stage1-root <masks> --seqs <seq,...> --out-dir <fit>/flags" (run_full_session.sh)
    cmd=(scripts/consistency_flags.py) ;;
  prepare)
    # full-session inputs of an annotated top camera: -out <dir> holds video_frame_annotations_full/, video_segs_10s/
    # and (cam05) images_full/
    out="${OUT_DIR:?-out is required for prepare}"; guard_bf "$out"
    [ "${SB4D_DRY_RUN:-0}" = 1 ] || mkdir -p "$out"
    cmd=(scripts/prepare_full_inputs.py --cam "$CAM_NUM" --batch "$((10#$BATCH_SPEC))"
         --tu-root "$(host_to_container "$COSILAB_4TU_HOST/processed")"
         --cam05-clips "$(host_to_container "$BF_ROOT/cam05/video_segs_10s/cam05")"
         --annot-out "$(host_to_container "$out/video_frame_annotations_full")"
         --video-out "$(host_to_container "$out/video_segs_10s")"
         --images-out "$(host_to_container "$out/images_full")") ;;
  cam05_segments|cam05_match|cam05_stage1)
    guard_bf "$BF_ROOT/cam05"
    [ "${SB4D_DRY_RUN:-0}" = 1 ] || mkdir -p "$BF_ROOT/cam05"
    cmd=(scripts/cam05_resegment.py "${STEP#cam05_}" --out "$(host_to_container "$BF_ROOT/cam05")" --batches "$BATCH_SPEC"
         --config "$CONFIG")
    [ "$STEP" != cam05_segments ] || cmd+=(--check-cam 1) ;;
esac
if [ "$STEP" = render ]; then
  # 1 minute of session 2, batch 1: frames 6000-9599 (segments 11-16; the earlier sam-body4d keypoint/mesh runs start
  # at 6000). cam05 shows the same moment: its session frames 6007-9606 (its 4TU world_time is corrected since 2026-12-04,
  # so no shift here). cam13's segments
  # are session-aligned, so cam01's world times caption it.
  R="$BF_ROOT/renders"; guard_bf "$R"; [ "${SB4D_DRY_RUN:-0}" = 1 ] || mkdir -p "$R"
  WT="$TU_KP/vitpose_dataframe"
  c() { host_to_container "$1"; }
  failed=0
  run_in_container scripts/render_backfill.py --seq-dir "$(c "$BF_ROOT/sam3_output/cam01_batch01")" --video-root "$(c "$TU_KP/video_segs_raw")" \
    --frames 6000-9599 --world-csv "$(c "$WT/cam01_world_time.csv")" --out "$(c "$R/cam01_b01_f6000-9599.mp4")" || failed=1
  run_in_container scripts/render_backfill.py --seq-dir "$(c "$BF_ROOT/sam3_output/cam03_batch01")" --video-root "$(c "$TU_KP/video_segs_raw")" \
    --frames 6000-9599 --world-csv "$(c "$WT/cam03_world_time.csv")" --out "$(c "$R/cam03_b01_f6000-9599.mp4")" || failed=1
  run_in_container scripts/render_backfill.py --seq-dir "$(c "$BF_ROOT/cam05/sam3_output_backfill/cam05_batch01")" \
    --video-root "$(c "$BF_ROOT/cam05/video_segs_10s")" --frames 6007-9606 --world-csv "$(c "$WT/cam05_world_time.csv")" \
    --out "$(c "$R/cam05_b01_f6007-9606.mp4")" || failed=1
  run_in_container scripts/render_backfill.py --seq-dir "$(c "$BF_ROOT/mv/sam3_output/cam13_batch01")" --video-layout seq \
    --video-root "$(c "$BF_ROOT/mv/video_segs_10s")" --frames 6000-9599 --world-csv "$(c "$WT/cam01_world_time.csv")" \
    --out "$(c "$R/cam13_b01_f6000-9599.mp4")" || failed=1
  echo "[INFO] Done, failed=$failed"; exit $failed
fi
if [ -n "$PY_EXTRA" ]; then read -r -a _extra <<< "$PY_EXTRA"; cmd+=("${_extra[@]}"); fi
run_in_container "${cmd[@]}"
echo "[INFO] Done."
