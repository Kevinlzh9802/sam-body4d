#!/bin/bash
# Stage 2: SAM-3D-Body raw MHR params (stage2_sam3body.py) -> $RAW_DIR/<seq>/raw_mhr.pt
#
# Needs Stage 1 output in $STAGE1_DIR/<seq>/ (images.zip, masks.zip, id_mapping.json)
# and the sequence's intrinsics JSON. Both dirs are <dataset>/bbox_kp/ except
# cosilab on DAIC (see lib/dataset.sh), where the Stage 1 folder is only read.
#
# Run with bash on a login node (DelftBlue or DAIC, auto-detected); the script
# submits itself to SLURM, running the code checkout at CODE_HOST (lib/cluster.sh).
#
# Usage:
#   bash job_scripts/stage2_sam3body.sh cam06_batch01                # full run, one job
#   bash job_scripts/stage2_sam3body.sh -cam 6 -b 1-3                # several sequences, one job
#   bash job_scripts/stage2_sam3body.sh -all cam06
#   bash job_scripts/stage2_sam3body.sh -dataset conflab 228
#   bash job_scripts/stage2_sam3body.sh -dataset conflab -all 2
#   bash job_scripts/stage2_sam3body.sh -fisheye -cam 1 -b 1            # multi-view pipeline input
#
# Split one sequence into parallel jobs of 6000 frames each (frames
# [0,6000), [6000,12000), [12000,18000)); the last part to finish merges them
# into raw_mhr.pt. Shorter sequences need fewer parts (10200 frames: p1, p2);
# a part past the end exits without doing anything. `-part merge` merges by
# hand (CPU only).
#   bash job_scripts/stage2_sam3body.sh cam06_batch01 -part p1
#   bash job_scripts/stage2_sam3body.sh cam06_batch01 -part p2
#   bash job_scripts/stage2_sam3body.sh cam06_batch01 -part p3
#   bash job_scripts/stage2_sam3body.sh cam06_batch01 -part merge
#
# Options:
#   -dataset <cosilab|conflab>   default: cosilab
#   -cam <num> -b <spec> | -all <prefix> | <seq> ...   (see lib/common.sh)
#   -part <p1|p2|p3|merge>       split run; needs exactly one sequence
#   -batch_size <n>              frames per inference call (default 16, peaks at ~56 GB
#                                GPU memory; use 8 on a 48 GB A40/L40)
#   -frames <first>-<last>[,...] only these batch frames (e.g. 6000-6599, one 10 s segment; development clips;
#                                several ranges, e.g. 16 frames at every segment start)
#   -fisheye                     cosilab multi-view pipeline: per-person virtual pinhole crops of the
#                                fisheye calibration (stage2_sam3body.py --fisheye) -> $FISHEYE_RAW_DIR/<seq>/
#                                under the multi-view root (lib/dataset.sh MV_ROOT); Stage 1 from the
#                                annotated cameras' folder, else from the multi-view pipeline's (extra cameras)
#
# On DAIC this runs on an RTX Pro 6000 (Blackwell) with the CUDA 12.8 image
# ($SIF_PATH_CU128, built with apptainer/build.sh cu128).
#   -sbatch "<flags>"            extra sbatch flags, e.g. "--time=10:00:00" for a part
set -euo pipefail

LAUNCHER="$(realpath "${BASH_SOURCE[0]}")"
SB4D_CODE="${SB4D_CODE:-$(cd "$(dirname "$LAUNCHER")/.." && pwd)}"
if [ ! -f "$SB4D_CODE/job_scripts/lib/common.sh" ]; then
  echo "[ERROR] job_scripts/lib not found under $SB4D_CODE. Start this script with bash, not sbatch." >&2
  exit 2
fi
source "$SB4D_CODE/job_scripts/lib/common.sh"

ORIG_ARGS=("$@")
PART=""
BATCH_SIZE=""
FISHEYE=0
FRAMES=""
FRAMES_PER_PART=6000

while [[ $# -gt 0 ]]; do
  case "$1" in
    -part|--part)
      PART="${2:-}"
      shift 2
      ;;
    -batch_size|--batch_size|--batch-size)
      BATCH_SIZE="${2:-}"
      shift 2
      ;;
    -fisheye|--fisheye)
      FISHEYE=1
      shift
      ;;
    -frames|--frames)
      FRAMES="${2:-}"
      shift 2
      ;;
    *)
      parse_common_args "$@"
      shift "$COMMON_SHIFT"
      ;;
  esac
done

[ -z "$BATCH_SIZE" ] || [[ "$BATCH_SIZE" =~ ^[1-9][0-9]*$ ]] || die "-batch_size must be a positive integer, got: $BATCH_SIZE"

STAGE=stage2
PART_ARGS=()
case "$PART" in
  "")    ;;
  p1)    PART_ARGS=(--frame-start 0 --frame-end "$FRAMES_PER_PART" --part-label p1) ;;
  p2)    PART_ARGS=(--frame-start "$FRAMES_PER_PART" --frame-end "$((FRAMES_PER_PART * 2))" --part-label p2) ;;
  p3)    PART_ARGS=(--frame-start "$((FRAMES_PER_PART * 2))" --frame-end "$((FRAMES_PER_PART * 3))" --part-label p3) ;;
  merge) PART_ARGS=(--merge) ;;
  r[0-9]*-[0-9]*)   # any range of batch frames, e.g. r12000-13000 (end exclusive): reruns of a part in smaller pieces;
                    # an explicit -part merge then joins them (auto-merge counts parts of the piece's size)
         rs=${PART#r}; PART_ARGS=(--frame-start "${rs%-*}" --frame-end "${rs#*-}" --part-label "$PART") ;;
  *)     die "Unknown -part: $PART (use p1, p2, p3, r<start>-<end> or merge)" ;;
esac
case "$PART" in
  "")    ;;
  merge) STAGE=stage2_merge; CONTAINER_GPU=0 ;;
  *)     STAGE=stage2_part ;;
esac

BATCH_ARGS=()
[ -z "$BATCH_SIZE" ] || BATCH_ARGS=(--batch-size "$BATCH_SIZE")
if [ -n "$FRAMES" ]; then
  [[ "$FRAMES" =~ ^[0-9]+-[0-9]+(,[0-9]+-[0-9]+)*$ ]] || die "-frames must be <first>-<last>[,<first>-<last>...], got: $FRAMES"
  [ -z "$PART" ] || die "-frames and -part don't go together"
  FRAME_NUMS=()
  IFS=, read -r -a _ranges <<< "$FRAMES"
  for _r in "${_ranges[@]}"; do FRAME_NUMS+=("${_r%-*}" "${_r#*-}"); done
  BATCH_ARGS+=(--frame-numbers "${FRAME_NUMS[@]}")
fi

# Blackwell GPUs need torch built for CUDA >= 12.8
use_gpu_image  # CUDA 12.8 image for the RTX Pro 6000, 11.8 for SB4D_GPU=nvidia_a40/l40

load_dataset "$DATASET_ARG"
if [ "$FISHEYE" = 1 ]; then
  load_mv_dirs
  RAW_DIR=$FISHEYE_RAW_DIR
fi
resolve_seqs "$STAGE1_DIR"
if [ "$FISHEYE" = 1 ] && [ "$STAGE" = stage2 ]; then
  # Tight request (lib/slurm.sh): 0.60 s per person crop on an A40, ~18 people per frame, +2 min per sequence
  STAGE=stage2_fisheye
  n_frames=$((10#${BATCH_FRAMES:-18000}))
  if [ -n "$FRAMES" ]; then
    n_frames=0
    IFS=, read -r -a _ranges <<< "$FRAMES"
    for _r in "${_ranges[@]}"; do n_frames=$((n_frames + ${_r#*-} - ${_r%-*} + 1)); done
  fi
  export MV_TIME_S=$(( ${#SEQS[@]} * (n_frames * 18 * 6 / 10 + 120) ))
fi
if [ -n "$PART" ] && [ ${#SEQS[@]} -ne 1 ]; then
  die "-part needs exactly one sequence, got ${#SEQS[@]}: ${SEQS[*]}"
fi
self_submit "$STAGE" "$LAUNCHER" ${ORIG_ARGS[@]+"${ORIG_ARGS[@]}"}

echo "[INFO] Cluster: $CLUSTER  Dataset: $DATASET  code: $SB4D_CODE"
echo "[INFO] Sequences: ${SEQS[*]}  Part: ${PART:-full}  batch size: ${BATCH_SIZE:-default}"
echo "[INFO] Stage 1 dir: $STAGE1_DIR"
echo "[INFO] Output dir:  $RAW_DIR"
echo "[INFO] Container:   $SIF_PATH"
echo ""

total=${#SEQS[@]}
idx=0
failed=0

for seq in "${SEQS[@]}"; do
  idx=$((idx + 1))
  echo "=================================================================="
  echo "[INFO] [$idx/$total] Processing folder=$seq  part=${PART:-full}"
  echo "=================================================================="

  folder="$STAGE1_DIR/$seq"
  [ "$FISHEYE" = 0 ] || folder="$(seq_stage1_dir "$seq")"
  if [ ! -d "$folder" ]; then
    echo "[ERROR] Folder does not exist: $folder" >&2
    failed=$((failed + 1))
    echo ""
    continue
  fi

  intrinsics="$(seq_intrinsics "$seq")"
  CAMERA_ARGS=(--intrinsic-path "$(host_to_container "$intrinsics")")
  if [ "$FISHEYE" = 1 ]; then
    CAMERA_ARGS=(--fisheye)  # the 4TU idiap_params calibration of the camera (utils/cosilab_camera.py)
    intrinsics="idiap_params (fisheye)"
  elif [ ! -f "$intrinsics" ]; then
    echo "[ERROR] Intrinsics file not found: $intrinsics" >&2
    failed=$((failed + 1))
    echo ""
    continue
  fi

  # A separate output dir makes stage2_sam3body.py treat the input as read-only
  OUTPUT_ARGS=()
  out_folder="$RAW_DIR/$seq"
  [ "$FISHEYE" = 0 ] || guard_mv_output "$out_folder"
  if [ "$out_folder" != "$folder" ]; then
    [ "${SB4D_DRY_RUN:-0}" = 1 ] || mkdir -p "$out_folder"
    OUTPUT_ARGS=(--output-dir "$(host_to_container "$out_folder")")
  fi

  # frames from another folder (SB4D_STAGE2_IMAGES_ROOTS, ':'-separated roots, first <root>/<seq>/images.zip wins)
  IMG_ARGS=()
  if [ ! -f "$folder/images.zip" ] && [ ! -d "$folder/images" ] && [ -n "${SB4D_STAGE2_IMAGES_ROOTS:-}" ]; then
    IFS=: read -r -a _roots <<< "$SB4D_STAGE2_IMAGES_ROOTS"
    for r in "${_roots[@]}"; do
      if [ -f "$r/$seq/images.zip" ]; then IMG_ARGS=(--images-input "$(host_to_container "$r/$seq")"); break; fi
    done
    [ ${#IMG_ARGS[@]} -gt 0 ] || echo "[WARN] no images.zip for $seq under $SB4D_STAGE2_IMAGES_ROOTS" >&2
  fi
  echo "[INFO] input=$folder ${IMG_ARGS[*]-}"
  echo "[INFO] output=$out_folder"
  echo "[INFO] intrinsics=$intrinsics"

  # No --out: raw_mhr.pt (full/merge) or raw_mhr_parts/raw_mhr_part_<label>.pt (parts)
  if run_in_container stage2_sam3body.py \
    --input "$(host_to_container "$folder")" \
    ${OUTPUT_ARGS[@]+"${OUTPUT_ARGS[@]}"} \
    ${IMG_ARGS[@]+"${IMG_ARGS[@]}"} \
    "${CAMERA_ARGS[@]}" \
    --config "$CONFIG" \
    ${BATCH_ARGS[@]+"${BATCH_ARGS[@]}"} \
    ${PART_ARGS[@]+"${PART_ARGS[@]}"}; then
    echo "[INFO] [$idx/$total] folder=$seq completed successfully."
  else
    echo "[ERROR] [$idx/$total] folder=$seq FAILED." >&2
    failed=$((failed + 1))
  fi
  echo ""
done

echo "=================================================================="
echo "[INFO] All done. Processed $total folder(s), $failed failure(s)."
echo "=================================================================="
[ "$failed" -eq 0 ]
