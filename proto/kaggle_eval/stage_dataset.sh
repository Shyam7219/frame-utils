#!/bin/sh
# Builds the upload folder for the private dataset from upload_manifest.txt (hard links / copies only; uploads nothing).
# usage: sh proto/kaggle_eval/stage_dataset.sh <staging_dir> [extra repo-relative paths...]
# then (by hand): add dataset-metadata.json {"title":"eyelock-eval-bundle","id":"USER/eyelock-eval-bundle","licenses":[{"name":"other"}]}
#                 and: kaggle datasets create -p <staging_dir> -r zip   (keep it private)
set -e
R="$(cd "$(dirname "$0")/../.." && pwd)"; S="$1"; shift; mkdir -p "$S"
for p in $(grep -v '^#' "$R/proto/kaggle_eval/upload_manifest.txt" | awk 'NF{print $1}') "$@"; do
  mkdir -p "$S/$(dirname "$p")"; cp -R "$R/$p" "$S/$p"
done
find "$S" -name __pycache__ -prune -exec rm -rf {} +
du -sh "$S"
