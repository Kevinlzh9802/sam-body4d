#!/bin/bash
# Downloads the Stage 3 height option's output from DAIC to this machine,
# keeping the folder structure: <remote>/<seq>/stage3_height/... ->
# <dest>/<seq>/stage3_height/... (every sequence that has one). Other folders
# (stage3_camera, stage3_multiview, ...) are left out, and so are half-written
# files of running jobs (*.part.*).
#
# rsync over ssh: a second run only fetches what is new or changed, and an
# interrupted download continues where it stopped. Nothing is deleted locally.
#
# Usage:
#   bash scripts/download_stage3.sh -n                 # list what would be downloaded
#   bash scripts/download_stage3.sh                    # download
#   bash scripts/download_stage3.sh -seq 'cam01_*'     # some sequences only
#   bash scripts/download_stage3.sh -labels "stage3_height stage3_multiview"
#   bash scripts/download_stage3.sh -- --exclude '*.mp4'   # extra rsync options
#
# Options:
#   -host <[user@]host>  DAIC login node or ~/.ssh/config alias
#                        (default: $SB4D_DAIC_HOST, else login.daic.tudelft.nl)
#   -remote <path>       default: /tudelft.net/staff-umbrella/DEEF/COSILab/keypoints
#   -dest <path>         default: /home/zonghuan/tudelft/data/COSILab/keypoints_new_ex
#   -labels "<a> <b>"    folder names inside each <seq>/ (default: stage3_height)
#   -seq <pattern>       sequences matching this glob only (default: *)
#   -n                   list only, download nothing
#   -- <rsync args>      passed on to rsync
set -euo pipefail

HOST="${SB4D_DAIC_HOST:-zli33@daic02.hpc.tudelft.nl}"
REMOTE=/tudelft.net/staff-umbrella/DEEF/COSILab/keypoints
DEST=/home/zonghuan/tudelft/data/COSILab/keypoints_new_ex
LABELS="stage3_height"
SEQ='*'
DRY=()
EXTRA=()
while [[ $# -gt 0 ]]; do
  case "$1" in
    -host)   HOST="${2?-host needs a value}"; shift 2 ;;
    -remote) REMOTE="${2:?-remote needs a value}"; shift 2 ;;
    -dest)   DEST="${2:?-dest needs a value}"; shift 2 ;;
    -labels) LABELS="${2:?-labels needs a value}"; shift 2 ;;
    -seq)    SEQ="${2:?-seq needs a value}"; shift 2 ;;
    -n)      DRY=(--dry-run); shift ;;
    --)      shift; EXTRA=("$@"); break ;;
    -h|--help) awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1 (see -h)" >&2; exit 2 ;;
  esac
done
command -v rsync >/dev/null || { echo "[ERROR] rsync not found" >&2; exit 2; }
REMOTE="${REMOTE%/}"; DEST="${DEST%/}"

# Anchored filters: only <seq>/ at the top and <seq>/<label>/ with everything in
# it; nothing else is even listed on the remote side.
FILTERS=(--exclude='*.part.*' --include="/$SEQ/")
for label in $LABELS; do
  FILTERS+=(--include="/$SEQ/$label/***")
done
FILTERS+=(--exclude='*')

SRC="$REMOTE/"
[ -z "$HOST" ] || SRC="$HOST:$REMOTE/"   # -host "": a local or mounted path
echo "[INFO] $SRC{${SEQ}}/{${LABELS// /,}} -> $DEST/"
[ ${#DRY[@]} -eq 0 ] && mkdir -p "$DEST"
rsync -a --prune-empty-dirs --partial --human-readable --info=stats1,progress2 \
  ${DRY[@]+"${DRY[@]}"} $([ ${#DRY[@]} -eq 0 ] || echo --itemize-changes) \
  "${FILTERS[@]}" ${EXTRA[@]+"${EXTRA[@]}"} "$SRC" "$DEST/"
[ ${#DRY[@]} -eq 0 ] && echo "[INFO] Done: $DEST" || echo "[INFO] Nothing downloaded (-n)."
