#!/bin/bash
# Per-dataset folder layout. Sourced by job_scripts/lib/common.sh.
#
# Every dataset lives under $DATA_BASE_HOST/<dataset>/ with:
#   bbox_kp/<seq>/            Stage 1-3 outputs (one folder per sequence)
#   intrinsics/, extrinsics/  camera parameters
#   video_frame_annotations/  bbox annotations for Stage 1
#
#                 cosilab                                   conflab
#   seq name      cam{MM}_batch{NN}                         <NUM> (e.g. 428)
#   videos        video_segs_10s/<seq>                      video_segs_20s/<seq>
#   annotations   video_frame_annotations/<seq>* (first)    video_frame_annotations (flat)
#   intrinsics    intrinsics/parameters-camera-{MM}.json    intrinsics/parameters-camera-04.json
#   extrinsics    extrinsics/extrinsic_cam_{MM}.json        extrinsics/extrinsic_zh_<first digit>.json
#                 (optional; DAIC: RIG_CALIB_DIR below)     (required by Stage 3)
#
# Per-sequence stage folders (<dir>/<seq>/) default to bbox_kp/ for all stages,
# and intrinsics/, extrinsics/ to the dataset root (CAMERA_DIR).
# cosilab on DAIC reads Stage 1 output from the 4TU upload (mounted read-only,
# never written to) and writes Stage 2/3 to data_temp:
#   STAGE1_DIR  $COSILAB_4TU_HOST/processed/keypoints/sam3_output
#               (/tudelft.net/staff-umbrella/CosiLabExternal/4TU_upload/...)
#   RAW_DIR     $COSILAB_PROJECT_HOST/data_temp/keypoints/mhr_raw
#   SMOOTH_DIR  $COSILAB_PROJECT_HOST/data_temp/keypoints/mhr_smoothed_new_ex
#               (SB4D_STAGE3_OUT overrides it). Earlier outputs: .../mhr_smoothed
#               (old extrinsics), then /tudelft.net/staff-umbrella/DEEF/COSILab/keypoints;
#               DEEF is full, so load_dataset refuses any output dir there
#   CAMERA_DIR  $COSILAB_PROJECT_HOST/data_temp/keypoints (intrinsics/)
#   RIG_CALIB_DIR  $COSILAB_4TU_HOST/processed/videos/camera_calibration/idiap_params
#               (extrinsics, recalibrated 2026-11 + cam05, see its ../README.md):
#               mingling_<session>_top/camera[-_]<MM>/extrinsic.json, the camera's
#               pose in the session's origin camera frame (06 / 01). Stage 3 height
#               takes the camera's file (stage3_mhr.py turns it into floor
#               extrinsics with the origin camera 3.5 m up), multi-view the
#               session folder. Elsewhere RIG_CALIB_DIR is empty: CAMERA_DIR/extrinsics/
#               (extrinsic_cam_<MM>.json, libCalib parameters-camera-AA-to-BB.json).

load_dataset() {
  DATASET="$1"
  case "$DATASET" in
    cosilab)
      SEQ_REGEX='^cam([0-9]{2})_batch[0-9]{2}$'
      VIDEO_SUBDIR=video_segs_10s
      EXTRINSICS_REQUIRED=0
      ;;
    conflab)
      SEQ_REGEX='^[0-9]+$'
      VIDEO_SUBDIR=video_segs_20s
      EXTRINSICS_REQUIRED=1
      ;;
    *)
      echo "[ERROR] Unknown dataset: $DATASET (expected cosilab or conflab)" >&2
      exit 2
      ;;
  esac

  DATA_ROOT=$DATA_BASE_HOST/$DATASET
  BIND_DATA=/mnt/data/$DATASET
  BBOX_DIR=$DATA_ROOT/bbox_kp
  VIDEO_DIR=$DATA_ROOT/$VIDEO_SUBDIR

  STAGE1_DIR=$BBOX_DIR
  RAW_DIR=$BBOX_DIR
  SMOOTH_DIR=$BBOX_DIR
  CAMERA_DIR=$DATA_ROOT
  RIG_CALIB_DIR=""
  # Extra host:container[:ro] mounts for run_in_container; DATA_ROOT_BIND=0 leaves
  # out the $DATA_ROOT mount
  EXTRA_BINDS=()
  DATA_ROOT_BIND=1
  if [ "$CLUSTER" = daic ] && [ "$DATASET" = cosilab ]; then
    STAGE1_DIR=$COSILAB_4TU_HOST/processed/keypoints/sam3_output
    RAW_DIR=$COSILAB_PROJECT_HOST/data_temp/keypoints/mhr_raw
    SMOOTH_DIR="${SB4D_STAGE3_OUT:-$COSILAB_PROJECT_HOST/data_temp/keypoints/mhr_smoothed_new_ex}"
    CAMERA_DIR=$COSILAB_PROJECT_HOST/data_temp/keypoints
    RIG_CALIB_DIR=$COSILAB_4TU_HOST/processed/videos/camera_calibration/idiap_params
    # Every folder Stage 2/3 use is mounted below; $DATA_ROOT
    # (neon/zonghuan/data/cosilab: videos, annotations for Stage 1, not run on DAIC) is gone
    DATA_ROOT_BIND=0
    EXTRA_BINDS=(
      "$COSILAB_4TU_HOST:/mnt/cosilab_4tu:ro"
      "$COSILAB_PROJECT_HOST/data_temp:/mnt/cosilab_temp"
    )
    # Stage 3 output outside data_temp gets its own mount
    case "$SMOOTH_DIR" in
      "$COSILAB_PROJECT_HOST/data_temp"|"$COSILAB_PROJECT_HOST/data_temp"/*) ;;
      *) EXTRA_BINDS+=("$SMOOTH_DIR:/mnt/cosilab_stage3") ;;
    esac
  fi

  # DEEF is full: never write there, also not through SB4D_STAGE3_OUT or a symlink
  local full=/tudelft.net/staff-umbrella/DEEF p
  for p in "$SMOOTH_DIR" "$(realpath -m "$SMOOTH_DIR")"; do
    case "$p" in
      "$full"|"$full"/*|"$(realpath -m "$full")"|"$(realpath -m "$full")"/*)
        echo "[ERROR] Stage 3 output dir $SMOOTH_DIR is on $full, which is full." \
             "Unset SB4D_STAGE3_OUT or point it elsewhere." >&2
        exit 2
        ;;
    esac
  done
}

# cosilab recording sessions (two separate recordings). Within a session and
# batch, the same frame number is the same moment in every camera.
COSILAB_SESSIONS=([1]="06 07 08 09 10" [2]="01 02 03 04 05")

# Session (1 or 2) of a two-digit cosilab camera; nothing if none.
cam_session() {
  local s
  for s in "${!COSILAB_SESSIONS[@]}"; do
    [[ " ${COSILAB_SESSIONS[$s]} " == *" $1 "* ]] && { echo "$s"; return 0; }
  done
  return 0
}

# idiap_params extrinsic.json of two-digit camera <MM> (camera-MM in session 1,
# camera_MM in session 2); nothing if there is none.
idiap_extrinsic() {
  local session f
  session="$(cam_session "$1")"
  [ -n "$session" ] || return 0
  for f in "$RIG_CALIB_DIR/mingling_${session}_top/camera-$1/extrinsic.json" \
           "$RIG_CALIB_DIR/mingling_${session}_top/camera_$1/extrinsic.json"; do
    [ -f "$f" ] && { echo "$f"; return 0; }
  done
  return 0
}

# The rig calibration that has camera <MM>; nothing if none has it. With
# RIG_CALIB_DIR: its session folder idiap_params/mingling_<session>_top, else the
# libCalib parameters-camera-AA-to-BB.json in <dir> (cam05 is in none of those).
rig_calibration_for_cam() {
  local dir="$1" mm cam=$((10#$2)) f
  mm="$(printf %02d "$cam")"
  if [ -n "$RIG_CALIB_DIR" ]; then
    f="$(idiap_extrinsic "$mm")"
    [ -z "$f" ] || dirname "$(dirname "$f")"
    return 0
  fi
  for f in "$dir"/parameters-camera-*-to-*.json; do
    [[ "$(basename "$f")" =~ camera-([0-9]{2})-to-([0-9]{2}) ]] || continue
    if (( cam >= 10#${BASH_REMATCH[1]} && cam <= 10#${BASH_REMATCH[2]} )); then
      echo "$f"
      return 0
    fi
  done
  return 0
}

# Two-digit camera number of a cosilab sequence (cam06_batch01 -> 06).
seq_cam() {
  [[ "$1" =~ $SEQ_REGEX ]] && echo "${BASH_REMATCH[1]}"
}

seq_video_dir() {
  echo "$VIDEO_DIR/$1"
}

# Prints the annotation folder for a sequence; returns 1 if none exists.
seq_annotation_dir() {
  local seq="$1"
  if [ "$DATASET" = conflab ]; then
    echo "$DATA_ROOT/video_frame_annotations"
    return 0
  fi
  local matches
  shopt -s nullglob
  matches=("$DATA_ROOT/video_frame_annotations/${seq}"*)
  shopt -u nullglob
  [ ${#matches[@]} -gt 0 ] || return 1
  IFS=$'\n' matches=($(printf '%s\n' "${matches[@]}" | sort)); unset IFS
  if [ ${#matches[@]} -gt 1 ]; then
    echo "[WARN] Multiple annotation folders matched ${seq}*. Using: ${matches[0]}" >&2
  fi
  echo "${matches[0]}"
}

seq_intrinsics() {
  if [ "$DATASET" = conflab ]; then
    echo "$CAMERA_DIR/intrinsics/parameters-camera-04.json"
  else
    echo "$CAMERA_DIR/intrinsics/parameters-camera-$(seq_cam "$1").json"
  fi
}

# The extrinsics file Stage 3 height gets (printed even if it does not exist, for
# the launcher's message).
seq_extrinsics() {
  local mm f
  if [ "$DATASET" = conflab ]; then
    echo "$CAMERA_DIR/extrinsics/extrinsic_zh_${1:0:1}.json"
  elif [ -n "$RIG_CALIB_DIR" ]; then
    mm="$(seq_cam "$1")"
    f="$(idiap_extrinsic "$mm")"
    echo "${f:-$RIG_CALIB_DIR/mingling_$(cam_session "$mm")_top/camera-$mm/extrinsic.json}"
  else
    echo "$CAMERA_DIR/extrinsics/extrinsic_cam_$(seq_cam "$1").json"
  fi
}
