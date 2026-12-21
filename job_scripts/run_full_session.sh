#!/bin/bash
# Full-session masks and 3D bodies (cosilab, DAIC), per batch of one session, as one chain of SLURM jobs:
#   prepare  annotated top cameras: manual frame-0 boxes, 960x540 clips, cam05 frames (backfill.sh -step prepare);
#            projected cameras: raw-footage clips (mv_extra_cams.sh -step segments)
#   gapfill  consistency repair + gap-fill of the annotated top cameras' masks (4TU Stage 1; cam05 from its manual-box
#            Stage 1) -> $MV/stage1_fit_full/<seq>                                     (the fit's masks)
#   stage2   Stage 2 -fisheye on every frame of those cameras, 3 parts of 6000 frames  -> $MV/mhr_raw_fisheye_full
#   fit      one continuous fit of the batch from those cameras (-parts, then -merge)  -> $MV/mvfit/s<S>b<BB>_full
#   match    every camera of the session: prompts from the fit at frame 0 and every 2 s, only for people not tracked
#            yet in the clip (annotated cameras keep their manual frame-0 boxes)  -> $MV/video_frame_annotations_full
#   stage1   Stage 1 + consistency repair + gap-fill + -2 cleanup                     -> $MV/sam3_output_full/<seq>
# The final 3D bodies then come from a fit with all cameras' Stage 2 on these masks (not chained here: run it after
# checking the masks).
#
# Run on the DAIC login node from the code checkout ($BF/code, a copy of the local tree):
#   SESSION=2 BATCHES="1 2 3 4 5 6 7" bash job_scripts/run_full_session.sh
# Options (environment):
#   SESSION      1 or 2 (required)
#   BATCHES      default "1 2 3 4 5 6 7"
#   STEPS        default "prepare gapfill stage2 fit match stage1"; leave steps out to resume (dependencies are only
#                set between steps submitted in the same call)
#   PARTS        fit array size (people split over tasks), default 8
#   EXCLUDE_NODES  default gpu03,gpu27 (nodes that failed every job)
#   SB4D_DRY_RUN=1 prints the sbatch commands only
# Session 1 has no measured camera time offsets (only cam05 of session 2: +7 frames); its top cameras are taken as
# frame-aligned. Its side cameras 12-15 (same numbers as session 2's) go under $BF/mv_s1.
set -eu   # no pipefail: a launcher's exit status is judged by jid (its job id)
BF=/tudelft.net/staff-umbrella/CaptureLab/neon/sam-body4d/mask_backfill
TU=/tudelft.net/staff-umbrella/CosiLabExternal/4TU_upload/processed/keypoints
cd "$BF/code"
SESSION=${SESSION:?SESSION=1 or 2}
BATCHES=${BATCHES:-1 2 3 4 5 6 7}
STEPS=" ${STEPS:-prepare gapfill stage2 fit match stage1} "
PARTS=${PARTS:-8}
X="--exclude=${EXCLUDE_NODES:-gpu03,gpu27}"
# Side cameras 12-15 have the same numbers in both sessions: session 1 gets its own root (mv_s1), so no folder clashes
case $SESSION in
  1) FITCAMS="6 8 10"; PROJ="7 9 12 13 14 15"; FITLIST=06,08,10; OFFS=(); MV=$BF/mv_s1 ;;
  2) FITCAMS="1 3 5"; PROJ="2 4 12 13 14 15"; FITLIST=01,03,05; OFFS=(-- --frame-offset cam05=7); MV=$BF/mv ;;
  *) echo "SESSION must be 1 or 2" >&2; exit 2 ;;
esac
export SB4D_CODE_HOST=$BF/code SB4D_MV_ROOT=$MV SB4D_GPU=nvidia_a40 SB4D_SIDE_SESSION=$SESSION
export SB4D_STAGE1_DIR=$MV/stage1_fit_full SB4D_FISHEYE_RAW_NAME=mhr_raw_fisheye_full
export SB4D_STAGE2_IMAGES_ROOTS=$TU/sam3_output:$MV/images_full
export SB4D_MV_ANNOT_NAME=video_frame_annotations_full SB4D_MV_STAGE1_NAME=sam3_output_full
export SB4D_STAGE1_ARGS=--consistency SB4D_ANNOTATED_MATCH=1
MATCH_BASE="--aniso --mask-prompts --mask-geometry --w-overlap 1.0 --sub-frames 120,240,360,480"
# jid: the job id of a submission's output; a submission without one stops the script (except in a dry run, where the
# launchers also run their checks, which fail on outputs of earlier steps that do not exist yet)
jid() {
  local out id; out=$(cat)
  id=$(grep -o 'Submitted batch job [0-9]*' <<< "$out" | tail -1 | grep -o '[0-9]*$' || true)
  if [ -z "$id" ] && [ "${SB4D_DRY_RUN:-0}" != 1 ]; then echo "$out" >&2; echo "[ERROR] submission failed" >&2; kill -TERM $$; fi
  [ "${SB4D_DRY_RUN:-0}" != 1 ] || grep -E '\[DRY-RUN\] (sbatch|apptainer)|\[ERROR\]' <<< "$out" >&2 || true
  echo "$id"
}
has() { [[ "$STEPS" == *" $1 "* ]]; }
dep() { local d=() j; for j in "$@"; do [ -n "$j" ] && d+=("$j"); done; [ ${#d[@]} -eq 0 ] || { local IFS=:; echo "--dependency=afterok:${d[*]}"; }; }

for b in $BATCHES; do
  B=$(printf '%02d' "$b")
  label="s${SESSION}b${B}_full"
  declare -A P=() G=() S2=() M=()

  if has prepare; then
    for c in $FITCAMS; do
      # backfill.sh writes only under $MV_ROOT/mask_backfill with its default MV_ROOT (the sam-body4d folder)
      P[$c]=$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step prepare -cam "$c" -b "$b" -out "$MV" \
                -sbatch "$X --time=3:00:00" 2>&1 | jid)
    done
    for c in $PROJ; do
      P[$c]=$(bash job_scripts/mv_extra_cams.sh -step segments -cam "$c" -b "$b" -sbatch "$X" 2>&1 | jid)
    done
  fi

  if has gapfill; then
    for c in $FITCAMS; do
      in=(); [ "$c" = 5 ] && in=(-in "$BF/cam05/sam3_output_json")
      G[$c]=$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step backfill -cam "$c" -b "$b" -agree 0 \
                ${in[@]+"${in[@]}"} -py "--consistency" -out "$MV/stage1_fit_full" \
                -sbatch "$X --mem=64G --time=24:00:00" 2>&1 | jid)
    done
  fi

  if has stage2; then
    for c in $FITCAMS; do
      ids=()
      for part in p1 p2 p3; do   # the last part to finish merges
        ids+=("$(bash job_scripts/stage2_sam3body.sh -fisheye -cam "$c" -b "$b" -part "$part" -batch_size 8 \
                  -sbatch "$X --time=24:00:00 $(dep "${G[$c]:-}" "${P[$c]:-}")" 2>&1 | jid)")
      done
      S2[$c]="${ids[*]}"
    done
  fi

  F=""
  if has fit; then
    all=(); for c in $FITCAMS; do all+=(${S2[$c]:-}); done
    a=$(bash job_scripts/stage3_mvfit.sh -b "$b" -session "$SESSION" -cams "$FITLIST" -parts "$PARTS" -label "$label" \
          -sbatch "$X $(dep ${all[@]+"${all[@]}"})" ${OFFS[@]+"${OFFS[@]}"} 2>&1 | jid)
    F=$(bash job_scripts/stage3_mvfit.sh -b "$b" -session "$SESSION" -cams "$FITLIST" -merge -label "$label" \
          -sbatch "$X $(dep "$a")" ${OFFS[@]+"${OFFS[@]}"} 2>&1 | jid)
    echo "batch $B: fit parts $a merge $F"
  fi

  for c in $FITCAMS $PROJ; do
    case $c in
      5) margs="$MATCH_BASE --skip-frame0 --frame-offset 7" ;;
      1|3|6|8|10) margs="$MATCH_BASE --skip-frame0" ;;
      *) margs="$MATCH_BASE" ;;
    esac
    m=""; s=""
    if has match; then
      m=$(SB4D_MATCH_ARGS="$margs --mvfit-pattern $MV/mvfit/$label" bash job_scripts/mv_extra_cams.sh -step match \
            -cam "$c" -b "$b" -segments 1-30 -mvfit "$label" \
            -sbatch "$X --time=12:00:00 $(dep "$F" "${P[$c]:-}")" 2>&1 | jid)
    fi
    if has stage1; then
      s=$(bash job_scripts/mv_extra_cams.sh -step stage1 -cam "$c" -b "$b" -backfill -mvfit "$label" \
            -sbatch "$X --time=24:00:00 --mem=100G $(dep "$m")" 2>&1 | jid)
    fi
    echo "batch $B cam$c: prepare ${P[$c]:-} gapfill ${G[$c]:-} stage2 ${S2[$c]:-} match $m stage1 $s"
  done
  unset P G S2 M
done
