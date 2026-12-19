#!/bin/bash
# One-minute test v5 (session 2 batch 1): masks of all nine cameras from the v4 fits (cams 01, 03, 05 every 2 s,
# $BF/mv/mvfit/s2b01_c135_f<F>), as one chain of DAIC jobs per camera:
#   match  annotated cameras 01, 03, 05: their manual frame-0 boxes (copied to video_frame_annotations_v5) plus
#          prompts every 2 s for people the annotators did not box (--skip-frame0; cam05 clip frames are fit + 7);
#          projected cameras: frame 0 and every 2 s
#   stage1 Stage 1 + consistency repair + gap-fill -> $BF/mv/sam3_output_v5/camXX_batch01
# Inputs prepared on the host: video_segs_10s/cam01|03|05_batch01 (segments 10-18, 960x540) and the manual JSONs.
# Run on the DAIC login node from the code checkout: bash job_scripts/run_v5_minute.sh
set -euo pipefail
BF=/tudelft.net/staff-umbrella/CaptureLab/neon/sam-body4d/mask_backfill
cd "$BF/code"
export SB4D_CODE_HOST=$BF/code SB4D_MV_ROOT=$BF/mv SB4D_GPU=nvidia_a40 SB4D_STAGE1_DIR=$BF/mv/stage1_fit
export SB4D_MV_ANNOT_NAME=video_frame_annotations_v5 SB4D_MV_STAGE1_NAME=sam3_output_v5 SB4D_STAGE1_ARGS=--consistency SB4D_ANNOTATED_MATCH=1
X="--exclude=${EXCLUDE_NODES:-gpu03,gpu27}"
jid() { grep -o 'Submitted batch job [0-9]*' | tail -1 | grep -o '[0-9]*$'; }
BASE="--aniso --mask-prompts --mask-geometry --w-overlap 1.0 --mvfit-pattern $BF/mv/mvfit/s2b01_c135_f{f} --sub-frames 120,240,360,480"

for c in ${CAMS:-1 3 5 2 4 12 13 14 15}; do
  case $c in
    1|3) export SB4D_MATCH_ARGS="$BASE --skip-frame0"; segs=10-18 ;;
    5)   export SB4D_MATCH_ARGS="$BASE --skip-frame0 --frame-offset 7"; segs=10-18 ;;
    *)   export SB4D_MATCH_ARGS="$BASE"; segs=11-17 ;;
  esac
  if [ "${SKIP_MATCH:-0}" = 1 ]; then m=""; else
  m=$(bash job_scripts/mv_extra_cams.sh -step match -cam "$c" -b 1 -segments "$segs" -mvfit s2b01_c135_f6000 \
        -sbatch "$X --time=4:00:00" 2>&1 | jid); fi
  s=$(bash job_scripts/mv_extra_cams.sh -step stage1 -cam "$c" -b 1 -backfill -mvfit s2b01_c135_f6000 \
        -sbatch "$X --time=10:00:00 --mem=100G ${m:+ --dependency=afterok:$m}" 2>&1 | jid)
  echo "cam$c: match $m stage1 $s"
done
