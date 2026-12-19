#!/bin/bash
# One-minute test (session 2 batch 1, segments 11-17) of the v4 mask pipeline, as one chain of DAIC jobs:
#   1. consistency repair + gap-fill of the annotated top cameras 01, 03 (4TU Stage 1) and 05 (manual-box Stage 1)
#      -> $BF/mv/stage1_fit/camXX_batch01 (the fit frames' images.zip are already there)
#   2. Stage 2 -fisheye on 16 frames every 2 s (cam05 frames +7) -> $BF/mv/mhr_raw_fisheye_c135
#   3. fits from cams 01, 03, 05 at every 2 s -> $BF/mv/mvfit/s2b01_c135_f<F>
#   4. per projected camera: one match job (frame 0 + 120/240/360/480 of each clip)
#   5. per projected camera: Stage 1 + consistency repair + gap-fill -> $BF/mv/sam3_output_v4/camXX_batch01
# Run on the DAIC login node from the code checkout: bash job_scripts/run_v4_minute.sh
set -euo pipefail
BF=/tudelft.net/staff-umbrella/CaptureLab/neon/sam-body4d/mask_backfill
cd "$BF/code"
export SB4D_CODE_HOST=$BF/code SB4D_MV_ROOT=$BF/mv SB4D_GPU=nvidia_a40
export SB4D_STAGE1_DIR=$BF/mv/stage1_fit SB4D_FISHEYE_RAW_NAME=mhr_raw_fisheye_c135
X="--exclude=gpu03"
CAMS_PROJ="${CAMS_PROJ:-2 4 12 13 14 15}"
jid() { grep -o 'Submitted batch job [0-9]*' | tail -1 | grep -o '[0-9]*$'; }
deps() { local IFS=:; echo "$*"; }

# 1. repair + gap-fill of the annotated cameras (segments 9-17, 0-based 8-16)
G=()
for c in 1 3 5; do
  in=(); [ "$c" = 5 ] && in=(-in "$BF/cam05/sam3_output_json")
  # backfill.sh writes only under $MV_ROOT/mask_backfill (MV_ROOT = its default, the sam-body4d folder)
  G+=("$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step backfill -cam "$c" -b 1 -segments 8-16 -agree 0 ${in[@]+"${in[@]}"} \
        -py "--consistency" -out "$BF/mv/stage1_fit" -sbatch "$X --mem=64G --time=8:00:00" 2>&1 | jid)")
done
echo "gap-fill: ${G[*]}"

# 2. Stage 2 on the fit frames
fr() { local o=$1 f r=(); for f in $(seq 6000 120 9600); do r+=("$((f + o))-$((f + o + 15))"); done; local IFS=,; echo "${r[*]}"; }
S=()
for c in 1 3 5; do
  o=0; [ "$c" = 5 ] && o=7
  S+=("$(bash job_scripts/stage2_sam3body.sh -fisheye -cam "$c" -b 1 -frames "$(fr $o)" -batch_size 8 \
        -sbatch "$X --time=4:00:00 --dependency=afterok:$(deps "${G[@]}")" 2>&1 | jid)")
done
echo "stage2: ${S[*]}"

# 3. fits every 2 s
F=()
for f in $(seq 6000 120 9600); do
  F+=("$(bash job_scripts/stage3_mvfit.sh -b 1 -session 2 -cams 01,03,05 -start "$f" -num_frames 16 \
        -label "s2b01_c135_f$f" -sbatch "$X --time=2:00:00 --dependency=afterok:$(deps "${S[@]}")" \
        -- --frame-offset cam05=7 2>&1 | jid)")
done
echo "fits: ${#F[@]} jobs ${F[0]}..${F[-1]}"

# 4-5. projected cameras
export SB4D_MV_ANNOT_NAME=video_frame_annotations_v4 SB4D_MV_STAGE1_NAME=sam3_output_v4 SB4D_STAGE1_ARGS=--consistency
export SB4D_MATCH_ARGS="--aniso --mask-prompts --mask-geometry --w-overlap 1.0 --mvfit-pattern $BF/mv/mvfit/s2b01_c135_f{f} --sub-frames 120,240,360,480"
for c in $CAMS_PROJ; do
  m=$(bash job_scripts/mv_extra_cams.sh -step match -cam "$c" -b 1 -segments 11-17 -mvfit s2b01_c135_f6000 \
        -sbatch "$X --time=4:00:00 --dependency=afterany:$(deps "${F[@]}")" 2>&1 | jid)
  s=$(bash job_scripts/mv_extra_cams.sh -step stage1 -cam "$c" -b 1 -backfill \
        -sbatch "$X --time=8:00:00 --mem=100G --dependency=afterok:$m" 2>&1 | jid)
  echo "cam$c: match $m stage1 $s"
done
