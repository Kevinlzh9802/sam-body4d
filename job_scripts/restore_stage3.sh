#!/bin/bash
# Copies Stage 3 folders <src>/<seq>/<label> (every sequence) to
# <dest>/<seq>/<label>, keeping the folder structure, e.g. from a storage
# snapshot after an accidental delete. The source is only read; existing files
# in <dest> are overwritten by the copy.
#
# Runs directly on a login node (no SLURM). rsync if available, else cp -a.
#
# Usage:
#   bash job_scripts/restore_stage3.sh -n        # list what would be copied
#   bash job_scripts/restore_stage3.sh           # copy
#   bash job_scripts/restore_stage3.sh -labels "stage3_height stage3_height_s3"
#
# Options:
#   -src <path>          default: /tudelft.net/staff-umbrella/DEEF/COSILab/.snapshot/bu_tudelft_hourly.2026-12-08_1210/keypoints
#   -dest <path>         default: /tudelft.net/staff-umbrella/neon/cosilab_project/data_temp/keypoints/keypoints_restored
#                        (not on DEEF, which is full)
#   -labels "<a> <b>"    folder names inside each <seq>/ (default: stage3_height)
#   -n                   list only, copy nothing
set -euo pipefail

SRC=/tudelft.net/staff-umbrella/DEEF/COSILab/.snapshot/bu_tudelft_hourly.2026-12-08_1210/keypoints
DEST=/tudelft.net/staff-umbrella/neon/cosilab_project/data_temp/keypoints/keypoints_restored
LABELS="stage3_height"
DRY=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    -src)    SRC="${2:?-src needs a value}"; shift 2 ;;
    -dest)   DEST="${2:?-dest needs a value}"; shift 2 ;;
    -labels) LABELS="${2:?-labels needs a value}"; shift 2 ;;
    -n)      DRY=1; shift ;;
    -h|--help) awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1 (see -h)" >&2; exit 2 ;;
  esac
done
SRC="${SRC%/}"; DEST="${DEST%/}"
[ -d "$SRC" ] || { echo "[ERROR] Source not found: $SRC" >&2; exit 2; }
[ "$(realpath -m "$SRC")" != "$(realpath -m "$DEST")" ] || { echo "[ERROR] -src and -dest are the same" >&2; exit 2; }

sources=()
shopt -s nullglob
for label in $LABELS; do
  for d in "$SRC"/*/"$label"/; do
    sources+=("${d%/}")
  done
done
shopt -u nullglob
[ ${#sources[@]} -gt 0 ] || { echo "[INFO] No <seq>/{${LABELS// /,}} folders in $SRC"; exit 0; }
IFS=$'\n' sources=($(printf '%s\n' "${sources[@]}" | sort)); unset IFS

echo "[INFO] ${#sources[@]} folder(s): $SRC -> $DEST"
copied=0
failed=0
for s in "${sources[@]}"; do
  rel="${s#"$SRC"/}"                       # <seq>/<label>
  echo "  $rel"
  [ "$DRY" = 0 ] || continue
  mkdir -p "$DEST/$(dirname "$rel")"
  if command -v rsync >/dev/null 2>&1; then
    rsync -a "$s/" "$DEST/$rel/" && copied=$((copied + 1)) || { echo "[ERROR] $rel failed" >&2; failed=$((failed + 1)); }
  else
    rm -rf -- "$DEST/$rel.part"
    cp -a "$s" "$DEST/$rel.part" && rm -rf -- "$DEST/$rel" && mv "$DEST/$rel.part" "$DEST/$rel" \
      && copied=$((copied + 1)) || { echo "[ERROR] $rel failed" >&2; failed=$((failed + 1)); }
  fi
done

if [ "$DRY" = 1 ]; then
  echo "[INFO] Nothing copied (-n)."
else
  echo "[INFO] Copied $copied folder(s), $failed failure(s), to $DEST"
  [ "$failed" -eq 0 ]
fi
