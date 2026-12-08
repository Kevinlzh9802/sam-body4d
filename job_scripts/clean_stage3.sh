#!/bin/bash
# Deletes the multi-view option's Stage 3 folders: <dir>/<seq>/stage3_camera*
# (step 1, GBs per person with vertices) and <dir>/<seq>/stage3_multiview* (any
# -sigma / -label suffix). The height option's stage3_height folders are kept
# unless named in -labels.
#
# Lists the folders and their sizes unless -delete is given. Runs directly on a
# login node (no SLURM).
#
# Usage:
#   bash job_scripts/clean_stage3.sh                    # list only
#   bash job_scripts/clean_stage3.sh -delete            # delete them
#   bash job_scripts/clean_stage3.sh -labels stage3_multiview   # keep stage3_camera
#
# Options:
#   -dir <path>          Stage 3 output dir (default: /tudelft.net/staff-umbrella/DEEF/COSILab/keypoints)
#   -labels "<a> <b>"    folder name prefixes (default: "stage3_camera stage3_multiview")
#   -no-size             skip du (faster on large trees)
#   -delete              actually delete
set -euo pipefail

DIR=/tudelft.net/staff-umbrella/DEEF/COSILab/keypoints
LABELS="stage3_camera stage3_multiview"
DELETE=0
SIZE=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    -dir)     DIR="${2:?-dir needs a value}"; shift 2 ;;
    -labels)  LABELS="${2:?-labels needs a value}"; shift 2 ;;
    -no-size) SIZE=0; shift ;;
    -delete)  DELETE=1; shift ;;
    -h|--help) awk 'NR == 1 { next } /^#/ { sub(/^# ?/, ""); print; next } { exit }' "$0"; exit 0 ;;
    *) echo "[ERROR] Unknown argument: $1 (see -h)" >&2; exit 2 ;;
  esac
done
[ -d "$DIR" ] || { echo "[ERROR] Not a folder: $DIR" >&2; exit 2; }

targets=()
shopt -s nullglob
for label in $LABELS; do
  for d in "$DIR"/*/"$label"*/; do
    targets+=("${d%/}")
  done
done
shopt -u nullglob
IFS=$'\n' targets=($(printf '%s\n' ${targets[@]+"${targets[@]}"} | sort -u)); unset IFS

if [ ${#targets[@]} -eq 0 ]; then
  echo "[INFO] Nothing matching ($LABELS) under $DIR/<seq>/"
  exit 0
fi

total=0
for d in "${targets[@]}"; do
  if [ "$SIZE" = 1 ]; then
    b=$(du -sb "$d" 2>/dev/null | cut -f1)
    total=$((total + ${b:-0}))
    printf '%8s  %s\n' "$(numfmt --to=iec "${b:-0}")" "${d#"$DIR"/}"
  else
    echo "${d#"$DIR"/}"
  fi
done
echo "[INFO] ${#targets[@]} folder(s)$([ "$SIZE" = 1 ] && echo ", $(numfmt --to=iec "$total") in total") under $DIR"

if [ "$DELETE" = 0 ]; then
  echo "[INFO] Nothing deleted. Run again with -delete to delete them."
  exit 0
fi
for d in "${targets[@]}"; do
  rm -rf -- "$d"
done
echo "[INFO] Deleted ${#targets[@]} folder(s)."
