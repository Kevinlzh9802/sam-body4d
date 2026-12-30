#!/bin/bash
# Full-session masks and 3D bodies (cosilab, DAIC), per batch of one session, as one chain of SLURM jobs:
#   prepare  annotated top cameras: manual frame-0 boxes, 960x540 clips, cam05 frames (backfill.sh -step prepare);
#            projected cameras: raw-footage clips (mv_extra_cams.sh -step segments)
#   gapfill  consistency repair + gap-fill of the annotated top cameras' masks (4TU Stage 1; cam05 from its manual-box
#            Stage 1) -> $MV/stage1_fit_full/<seq>                                     (the fit's masks)
#   stage2   Stage 2 -fisheye on every frame of those cameras, in STAGE2_PIECE-frame jobs -> $MV/mhr_raw_fisheye_full
#   fit      one continuous fit of the batch from those cameras (-parts, then -merge), CONTEXT frames of the
#            neighbouring batches included on both sides                               -> $MV/mvfit/s<S>b<BB>_full
#   match    every camera of the session: prompts from the fit at frame 0 and every 2 s, only for people not tracked
#            yet in the clip (annotated cameras keep their manual frame-0 boxes)  -> $MV/video_frame_annotations_full
#   stage1   Stage 1 + consistency repair + gap-fill + -2 cleanup                     -> $MV/sam3_output_full/<seq>
#   boundary each batch's last clip gap-filled and repaired from the next batch's first clip (written back in place)
#   carry    people on the previous batch's last frame that the batch's first-clip prompts miss, carried forward into it
#   join     the batches' fits joined: 3D keypoints blended over the CONTEXT frames around each boundary, one floor
#            frame for the session                                                     -> <fit>/world_joined/
# The final 3D bodies: every camera's Stage 2 on these masks, then one fit of all cameras (not in the default STEPS):
#   stage2f  Stage 2 -fisheye of every camera of the session on its final masks ($MV/sam3_output_full)
#                                                                                       -> $MV/$FINAL_RAW/<seq>
#   flags    scripts/consistency_check.py of every camera's final masks (CPU)           -> <all-camera fit>/flags
#   allfit   one fit of all cameras (stage3_mvfit --view-weighting auto: on, as it has cameras without manual boxes:
#            size weights, outlier test, the flags), -parts ALL_PARTS, then -merge     -> $MV/mvfit/s<S>b<BB>_all
#   allrender  overlay videos of that fit, every camera (CPU)            -> <fit>/cameras/<seq>/reproj_overlay_*.mp4
#   alljoin  the batches' all-camera fits joined                                       -> <fit>/world_joined/
# FRAMES=a-b (one batch): those frames only (the fit -start a, no context; Stage 2 into its own folder
# ${FINAL_RAW}_f<a>-<b+1>, with an explicit merge), e.g. the 1-minute test before the whole session.
#
# Run on the DAIC login node from the code checkout ($BF/code, a copy of the local tree):
#   SESSION=2 BATCHES="1 2 3 4 5 6 7" bash job_scripts/run_full_session.sh
# Options (environment):
#   SESSION      1 or 2 (required)
#   BATCHES      default "1 2 3 4 5 6 7"
#   STEPS        default "prepare gapfill stage2 fit match stage1"; leave steps out to resume (dependencies are only
#                set between steps submitted in the same call); "merge" (instead of "fit"): only the fit's merge, its parts done
#   CONTEXT      frames of overlap with each neighbouring batch in the fits and the join (default 120 = 2 s)
#   PARTS        fit array size (people split over tasks), default 8
#   ONLY_CAMS    only these cameras for the per-camera steps (resubmitting after a failure)
#   AFTER        job ids (a:b:c) every submitted job also waits for, e.g. steps still running when resuming
#   AFTER_ANY    job ids every submitted job waits for to end, however they end
#   SEED         file of job ids from earlier calls that are still queued, so steps of this call wait for them as if
#                submitted here: lines "S2 <batch> <cam> <ids...>", "F <batch> <id>", "S1 <batch> <cam> <id>",
#                "K <batch> <cam> <id>" (Stage 2 pieces, fit merge, Stage 1, carry)
#   SEED_OUT     file this call appends the same lines to, for its own jobs (to seed a later call)
#   EXCLUDE_NODES  default gpu03,gpu09,gpu27 (nodes that failed every job)
#   NICE         SLURM nice value for all jobs of this call (lower priority), e.g. 2000000
#   FRAMES       a-b: the all-camera steps on those frames of one batch only (a test)
#   FINAL_RAW    Stage 2 folder of the all-camera steps, default mhr_raw_fisheye_final
#   ALL_PARTS    all-camera fit array size, default 32 (one person per task: ~3x the work per person of the top fit)
#   SB4D_DRY_RUN=1 prints the sbatch commands only
# Session 1 has no measured camera time offsets (only cam05 of session 2: +7 frames); its top cameras are taken as
# frame-aligned. Its side cameras 12-15 (same numbers as session 2's) go under $BF/mv_s1.
set -eu   # no pipefail: a launcher's exit status is judged by jid (its job id)
BF=/tudelft.net/staff-umbrella/CaptureLab/neon/sam-body4d/mask_backfill
TU=/tudelft.net/staff-umbrella/CosiLabExternal/4TU_upload/processed/keypoints
cd "$BF/code"
SESSION=${SESSION:?SESSION=1 or 2}
BATCHES=${BATCHES:-1 2 3 4 5 6 7}
STEPS=" ${STEPS:-prepare gapfill stage2 fit match stage1 boundary carry join} "
CONTEXT=${CONTEXT:-120}
PARTS=${PARTS:-16}   # fit parts: each fits 2 of ~32 people, ~5 h
AFTER=${AFTER:-}
AFTER_ANY=${AFTER_ANY:-}   # job ids every submitted job waits for to end, however they end (e.g. running Stage 2 pieces)
STAGE2_PIECE=${STAGE2_PIECE:-2000}   # Stage 2 frames per job: no resume, and jobs die when DAIC loses the share
PREV_BATCH=${PREV_BATCH:-}           # a batch already done before this call: boundary step for it from the first batch
JOIN_FIRST=${JOIN_FIRST:-}           # join from this (already fitted) batch instead of the first batch of this call
X="--exclude=${EXCLUDE_NODES:-gpu03,gpu09,gpu27}"   # gpu09: Stage 2 died there silently twice
# NICE: lower priority for every job of this call (e.g. 2000000 to let another session's jobs go first)
[ -z "${NICE:-}" ] || X="$X --nice=$NICE"
# Side cameras 12-15 have the same numbers in both sessions: session 1 gets its own root (mv_s1), so no folder clashes
case $SESSION in
  1) FITCAMS="6 8 10"; PROJ="7 9 12 13 14 15"; FITLIST=06,08,10; OFFS=(); MV=$BF/mv_s1 ;;
  2) FITCAMS="1 3 5"; PROJ="2 4 12 13 14 15"; FITLIST=01,03,05; OFFS=(-- --frame-offset cam05=7); MV=$BF/mv ;;
  *) echo "SESSION must be 1 or 2" >&2; exit 2 ;;
esac
ALLCAMS_SESSION="$FITCAMS $PROJ"   # every camera of the session, for the all-camera fit (not filtered by ONLY_CAMS)
# ONLY_CAMS: only these cameras (e.g. "12 13 14") for the per-camera steps, to resubmit some after a failure
if [ -n "${ONLY_CAMS:-}" ]; then
  keep() { local o=() c; for c in $1; do [[ " $ONLY_CAMS " == *" $c "* ]] && o+=("$c"); done; echo "${o[*]:-}"; }
  FITCAMS=$(keep "$FITCAMS"); PROJ=$(keep "$PROJ")
fi
# the session's root must exist before any job starts: a job only mounts it if it exists then
[ "${SB4D_DRY_RUN:-0}" = 1 ] || mkdir -p "$MV"
export SB4D_CODE_HOST=$BF/code SB4D_MV_ROOT=$MV SB4D_GPU=nvidia_a40 SB4D_SIDE_SESSION=$SESSION
export SB4D_STAGE1_DIR=$MV/stage1_fit_full SB4D_FISHEYE_RAW_NAME=mhr_raw_fisheye_full
# our frame archives first: the 4TU cam05 images.zip holds the old 25 fps frames at 1920x1080
export SB4D_STAGE2_IMAGES_ROOTS=$MV/images_full:$TU/sam3_output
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
dep() {
  local d=() a=() j out=""
  for j in "$@" ${AFTER//:/ }; do [ -n "$j" ] && d+=("$j"); done
  for j in ${AFTER_ANY//:/ } ${DEP_ANY:-}; do [ -n "$j" ] && a+=("$j"); done   # DEP_ANY: per call site
  local IFS=:
  [ ${#d[@]} -eq 0 ] || out="afterok:${d[*]}"
  [ ${#a[@]} -eq 0 ] || out="${out:+$out,}afterany:${a[*]}"
  [ -z "$out" ] || echo "--dependency=$out"
}

# Two passes over the batches, so that a batch's fit can wait for its neighbours' Stage 2 (-context) and a batch's
# boundary gap-fill for the next batch's Stage 1.
declare -A P=() G=() S2=() F=() S1=() K=() J=() S2F=() FL=() AF=()
if [ -n "${SEED:-}" ]; then
  # only jobs still queued (a finished job satisfies the wait anyway, and SLURM refuses one it has forgotten)
  live=" $(squeue -u "$USER" -h -o '%i %F' 2>/dev/null | tr '\n' ' ') "
  alive() { local o=() j; for j in $*; do [[ "$live" == *" $j "* ]] && o+=("$j"); done; echo "${o[*]:-}"; }
  while read -r kind b c rest; do
    case $kind in S2|S1|K) rest=$(alive $rest) ;; F) c=$(alive $c) ;; esac
    case $kind in
      S2) S2[$b,$c]="$rest" ;; S1) S1[$b,$c]=$rest ;; K) K[$b,$c]=$rest ;; F) F[$b]=$c ;; ''|'#'*) ;;
      *) echo "SEED: unknown line '$kind $b $c $rest'" >&2; exit 2 ;;
    esac
  done < "$SEED"
fi
seed_out() { [ -z "${SEED_OUT:-}" ] || [ -z "${*: -1}" ] || echo "$*" >> "$SEED_OUT"; }
for b in $BATCHES; do
  if has prepare; then
    for c in $FITCAMS; do
      # backfill.sh writes only under $MV_ROOT/mask_backfill with its default MV_ROOT (the sam-body4d folder)
      P[$b,$c]=$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step prepare -cam "$c" -b "$b" -out "$MV" \
                   -sbatch "$X --time=3:00:00" 2>&1 | jid)
    done
    for c in $PROJ; do
      seq=$(printf 'cam%02d_batch%02d' "$c" "$b")
      n=$(ls "$MV/video_segs_10s/$seq"/*_seg*.mp4 2>/dev/null | wc -l)
      if [ "$n" -ge 30 ]; then echo "batch $b cam$c: 30 clips exist, not cut again"; continue; fi
      P[$b,$c]=$(bash job_scripts/mv_extra_cams.sh -step segments -cam "$c" -b "$b" -sbatch "$X" 2>&1 | jid)
    done
  fi
  if has gapfill; then
    for c in $FITCAMS; do
      in=(); [ "$c" = 5 ] && in=(-in "$BF/cam05/sam3_output_json")
      G[$b,$c]=$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step backfill -cam "$c" -b "$b" -agree 0 \
                   ${in[@]+"${in[@]}"} -py "--consistency" -out "$MV/stage1_fit_full" \
                   -sbatch "$X --mem=64G --time=24:00:00" 2>&1 | jid)
    done
  fi
  if has stage2; then
    for c in $FITCAMS; do
      ids=()
      for s0 in $(seq 0 "$STAGE2_PIECE" 17999); do   # the last piece to finish merges (auto-merge counts the pieces)
        part=r$s0-$((s0 + STAGE2_PIECE))
        ids+=("$(bash job_scripts/stage2_sam3body.sh -fisheye -cam "$c" -b "$b" -part "$part" -batch_size 8 \
                  -sbatch "$X --time=20:00:00 $(dep "${G[$b,$c]:-}" "${P[$b,$c]:-}")" 2>&1 | jid)")
      done
      S2[$b,$c]="${ids[*]}"; seed_out S2 "$b" "$c" "${ids[*]}"
    done
  fi
done

prev=$PREV_BATCH
for b in $BATCHES; do
  B=$(printf '%02d' "$b")
  label="s${SESSION}b${B}_full"
  if has fit; then
    # -context: CONTEXT frames of the neighbouring batches on each side (their Stage 2, where it exists when the fit
    # runs), for the join. Own Stage 2: afterok. The neighbours' Stage 2 (submitted or seeded): afterany, so that a
    # failed piece of a neighbour does not cancel this fit (it then runs with less or no context on that side)
    own=(); nbr=(); files=()
    for c in $FITCAMS; do
      own+=(${S2[$b,$c]:-}); nbr+=(${S2[$((b - 1)),$c]:-} ${S2[$((b + 1)),$c]:-})
      files+=("$MV/mhr_raw_fisheye_full/$(printf 'cam%02d_batch%02d' "$c" "$b")/raw_mhr.pt")
    done
    # gate: after the batch's own Stage 2 pieces end however they end, waits (up to 24 h) for its raw_mhr.pt files,
    # so that a failed piece resubmitted by hand does not cancel the fit and the rest of the chain
    # (always: a piece resubmitted by hand may be in no list here)
    gate=""
    if true; then
      gcmd=(sbatch --account="${SB4D_ACCOUNT:-daic-eemcs-insy-reit}" --partition=all --cpus-per-task=1 --mem=1G
            --time=25:00:00 --job-name=sb4d_gate_cosilab ${NICE:+--nice=$NICE}
            --output="$BF/code/logs/slurm_%j.out" --error="$BF/code/logs/slurm_%j.err"
            $(AFTER= DEP_ANY="${own[*]}" dep) job_scripts/wait_files.sh 24 "${files[@]}")
      if [ "${SB4D_DRY_RUN:-0}" = 1 ]; then echo "[DRY-RUN] ${gcmd[*]}" >&2; else gate=$("${gcmd[@]}" 2>&1 | jid); fi
      echo "batch $B: Stage 2 gate $gate"
    fi
    a=$(bash job_scripts/stage3_mvfit.sh -b "$b" -session "$SESSION" -cams "$FITLIST" \
          -parts "$PARTS" -label "$label" -context "$CONTEXT" \
          -sbatch "$X $(DEP_ANY="${nbr[*]:-}" dep $gate)" ${OFFS[@]+"${OFFS[@]}"} 2>&1 | jid)
    F[$b]=$(bash job_scripts/stage3_mvfit.sh -b "$b" -session "$SESSION" -cams "$FITLIST" -merge -label "$label" \
              -context "$CONTEXT" -sbatch "$X $(dep "$a")" ${OFFS[@]+"${OFFS[@]}"} 2>&1 | jid)
    echo "batch $B: fit parts $a merge ${F[$b]}"; seed_out F "$b" "${F[$b]}"
  elif has merge; then
    # merge only (the parts are done, e.g. the merge failed): STEPS=merge
    F[$b]=$(bash job_scripts/stage3_mvfit.sh -b "$b" -session "$SESSION" -cams "$FITLIST" -merge -label "$label" \
              -context "$CONTEXT" -sbatch "$X $(dep)" ${OFFS[@]+"${OFFS[@]}"} 2>&1 | jid)
    echo "batch $B: merge ${F[$b]}"; seed_out F "$b" "${F[$b]}"
  fi
  for c in $FITCAMS $PROJ; do
    case $c in
      5) margs="$MATCH_BASE --skip-frame0 --frame-offset 7" ;;
      1|3|6|8|10) margs="$MATCH_BASE --skip-frame0" ;;
      *) margs="$MATCH_BASE" ;;
    esac
    m=""; s=""; j=""
    has stage1 || s=${S1[$b,$c]:-}   # seeded: this batch's Stage 1 still queued from an earlier call
    if has match; then
      m=$(SB4D_MATCH_ARGS="$margs --mvfit-pattern $MV/mvfit/$label" bash job_scripts/mv_extra_cams.sh -step match \
            -cam "$c" -b "$b" -segments 1-30 -mvfit "$label" \
            -sbatch "$X --time=12:00:00 $(dep "${F[$b]:-}" "${P[$b,$c]:-}")" 2>&1 | jid)
    fi
    if has stage1; then
      s=$(bash job_scripts/mv_extra_cams.sh -step stage1 -cam "$c" -b "$b" -backfill -mvfit "$label" \
            -sbatch "$X --time=24:00:00 --mem=100G $(dep "$m")" 2>&1 | jid)
      S1[$b,$c]=$s; seed_out S1 "$b" "$c" "$s"
    fi
    # boundary: the previous batch's last clip gap-filled (and repaired) from this batch's first clip, written back
    # into the previous batch's Stage 1 folder; needs both Stage 1 outputs
    j=""
    if has boundary && [ -n "$prev" ] && [ "$prev" = $((b - 1)) ]; then
      j=$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step backfill -cam "$c" -b "$prev" -segments 29 -agree 0 \
            -in "$MV/sam3_output_full" -out "$MV/_boundary_work" -vroot "$MV/video_segs_10s" \
            -py "--consistency --replace --video-layout seq" \
            -sbatch "$X --mem=64G --time=3:00:00 $(dep "${S1[$prev,$c]:-}" "${K[$prev,$c]:-}" "$s")" 2>&1 | jid)
      J[$prev,$c]=$j   # writes into batch $prev's last clips: its final Stage 2 waits for it
    fi
    # carry: people on the previous batch's last frame that this batch's prompts miss (side cameras: people standing
    # in a crowd) carried forward into this batch's first clips, written into this batch's Stage 1 folder
    k=""
    if has carry && [ -n "$prev" ] && [ "$prev" = $((b - 1)) ]; then
      k=$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step backfill -cam "$c" -b "$b" -segments 0-6 -agree 0 \
            -in "$MV/sam3_output_full" -out "$MV/_carry_work" -vroot "$MV/video_segs_10s" \
            -py "--carry-from-prev --replace --video-layout seq" \
            -sbatch "$X --mem=64G --time=3:00:00 $(dep "$s" "$j" "${S1[$prev,$c]:-}")" 2>&1 | jid)
      K[$b,$c]=$k; seed_out K "$b" "$c" "$k"
    fi
    echo "batch $B cam$c: prepare ${P[$b,$c]:-} gapfill ${G[$b,$c]:-} stage2 ${S2[$b,$c]:-} match $m stage1 $s" \
         "boundary(batch $prev) $j carry $k"
  done
  prev=$b
done

# --- final bodies: every camera's Stage 2 on its final masks, one fit of all cameras -------------------------------
FINAL_RAW=${FINAL_RAW:-mhr_raw_fisheye_final}
ALL_PARTS=${ALL_PARTS:-32}
ALLLIST=$(for c in $ALLCAMS_SESSION; do printf '%02d,' "$c"; done); ALLLIST=${ALLLIST%,}
FA=""; FB=""; RAWF=$FINAL_RAW
if [ -n "${FRAMES:-}" ]; then
  [[ "$FRAMES" =~ ^([0-9]+)-([0-9]+)$ ]] || { echo "FRAMES must be a-b" >&2; exit 2; }
  FA=${BASH_REMATCH[1]}; FB=${BASH_REMATCH[2]}
  [ "$(wc -w <<< "$BATCHES")" = 1 ] || { echo "FRAMES needs a single batch in BATCHES" >&2; exit 2; }
  RAWF=${FINAL_RAW}_f$FA-$((FB + 1))
fi
for b in $BATCHES; do
  B=$(printf '%02d' "$b")
  alabel="s${SESSION}b${B}_all${FA:+_f$FA-$((FB + 1))}"
  if has stage2f; then
    for c in $FITCAMS $PROJ; do
      ids=()
      if [ -n "$FA" ]; then   # the test frames + 30 on each side (cam05's frame offset), then an explicit merge
        lo=$(( FA > 30 ? FA - 30 : 0 )); hi=$(( FB + 31 ))
      else
        lo=0; hi=18000
      fi
      for (( s0 = lo; s0 < hi; s0 += STAGE2_PIECE )); do
        s1=$(( s0 + STAGE2_PIECE < hi ? s0 + STAGE2_PIECE : hi ))
        ids+=("$(SB4D_STAGE1_DIR=$MV/sam3_output_full SB4D_FISHEYE_RAW_NAME=$RAWF \
                  bash job_scripts/stage2_sam3body.sh -fisheye -cam "$c" -b "$b" -part "r$s0-$s1" -batch_size 8 \
                  -sbatch "$X --time=20:00:00 $(dep "${S1[$b,$c]:-}" "${K[$b,$c]:-}" "${J[$b,$c]:-}")" 2>&1 | jid)")
      done
      if [ -n "$FA" ]; then
        ids+=("$(SB4D_STAGE1_DIR=$MV/sam3_output_full SB4D_FISHEYE_RAW_NAME=$RAWF \
                  bash job_scripts/stage2_sam3body.sh -fisheye -cam "$c" -b "$b" -part merge \
                  -sbatch "$X $(dep "${ids[@]}")" 2>&1 | jid)")
      fi
      S2F[$b,$c]="${ids[*]}"
      echo "batch $B cam$c: final Stage 2 ${ids[*]} -> $MV/$RAWF"
    done
  fi
  if has flags; then
    seqs=$(for c in $ALLCAMS_SESSION; do printf 'cam%02d_batch%s,' "$c" "$B"; done)
    md=(); for c in $ALLCAMS_SESSION; do md+=(${S1[$b,$c]:-} ${K[$b,$c]:-} ${J[$b,$c]:-}); done
    FL[$b]=$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step flags -b "$b" \
               -py "--stage1-root $MV/sam3_output_full --seqs ${seqs%,} --out-dir $MV/mvfit/$alabel/flags" \
               -sbatch "$X --time=4:00:00 $(dep ${md[@]+"${md[@]}"})" 2>&1 | jid)
    echo "batch $B: consistency flags ${FL[$b]} -> $MV/mvfit/$alabel/flags"
  fi
  if has allfit; then
    own=(); nbr=(); files=()
    for c in $ALLCAMS_SESSION; do
      own+=(${S2F[$b,$c]:-}); nbr+=(${S2F[$((b - 1)),$c]:-} ${S2F[$((b + 1)),$c]:-})
      files+=("$MV/$RAWF/$(printf 'cam%02d_batch%02d' "$c" "$b")/raw_mhr.pt")
    done
    gcmd=(sbatch --account="${SB4D_ACCOUNT:-daic-eemcs-insy-reit}" --partition=all --cpus-per-task=1 --mem=1G
          --time=25:00:00 --job-name=sb4d_gate_cosilab ${NICE:+--nice=$NICE}
          --output="$BF/code/logs/slurm_%j.out" --error="$BF/code/logs/slurm_%j.err"
          $(AFTER= DEP_ANY="${own[*]}" dep) job_scripts/wait_files.sh 24 "${files[@]}")
    gate=""
    if [ "${SB4D_DRY_RUN:-0}" = 1 ]; then echo "[DRY-RUN] ${gcmd[*]}" >&2; else gate=$("${gcmd[@]}" 2>&1 | jid); fi
    if [ -n "$FA" ]; then rng=(-start "$FA" -num_frames $((FB - FA + 1))); else rng=(-context "$CONTEXT"); fi
    a=$(SB4D_STAGE1_DIR=$MV/sam3_output_full SB4D_FISHEYE_RAW_NAME=$RAWF \
          bash job_scripts/stage3_mvfit.sh -b "$b" -session "$SESSION" -cams "$ALLLIST" -parts "$ALL_PARTS" \
          -label "$alabel" "${rng[@]}" -sbatch "$X $(DEP_ANY="${nbr[*]:-}" dep $gate ${FL[$b]:-})" \
          ${OFFS[@]+"${OFFS[@]}"} 2>&1 | jid)
    AF[$b]=$(SB4D_STAGE1_DIR=$MV/sam3_output_full SB4D_FISHEYE_RAW_NAME=$RAWF \
               bash job_scripts/stage3_mvfit.sh -b "$b" -session "$SESSION" -cams "$ALLLIST" -merge -label "$alabel" \
               "${rng[@]}" -sbatch "$X $(dep "$a")" ${OFFS[@]+"${OFFS[@]}"} 2>&1 | jid)
    echo "batch $B: all-camera gate $gate fit parts $a merge ${AF[$b]} -> $MV/mvfit/$alabel"
  fi
  if has allrender; then
    if [ -n "$FA" ]; then rng=(-start "$FA" -num_frames $((FB - FA + 1))); else rng=(-context "$CONTEXT"); fi
    rr=$(SB4D_STAGE1_DIR=$MV/sam3_output_full SB4D_FISHEYE_RAW_NAME=$RAWF \
           bash job_scripts/stage3_mvfit.sh -b "$b" -session "$SESSION" -cams "$ALLLIST" -render -label "$alabel" \
           "${rng[@]}" -sbatch "$X --time=12:00:00 $(dep "${AF[$b]:-}")" ${OFFS[@]+"${OFFS[@]}"} 2>&1 | jid)
    echo "batch $B: all-camera overlay videos $rr"
  fi
done
if has alljoin; then
  fl=(); for b in $BATCHES; do fl+=(${AF[$b]:-}); done
  first=$(echo $BATCHES | awk '{print $1}'); last=$(echo $BATCHES | awk '{print $NF}')
  jj=$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step join -b "$first-$last" \
         -py "--fit-pattern $MV/mvfit/s${SESSION}b{b:02d}_all --context $CONTEXT" \
         -sbatch "$X $(dep ${fl[@]+"${fl[@]}"})" 2>&1 | jid)
  echo "all-camera join batches $first-$last: $jj"
fi

# join: continuous 3D keypoints over the batches of this call (CPU), after all their fits
if has join; then
  fl=(); for b in $BATCHES; do fl+=(${F[$b]:-}); done
  first=${JOIN_FIRST:-$(echo $BATCHES | awk '{print $1}')}; last=$(echo $BATCHES | awk '{print $NF}')
  jj=$(env -u SB4D_MV_ROOT bash job_scripts/backfill.sh -step join -b "$first-$last" \
         -py "--fit-pattern $MV/mvfit/s${SESSION}b{b:02d}_full --context $CONTEXT" \
         -sbatch "$X $(dep ${fl[@]+"${fl[@]}"})" 2>&1 | jid)
  echo "join batches $first-$last: $jj"
fi
