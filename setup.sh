#!/usr/bin/env bash
# One-time setup: the conda environment and the pose model.
set -euo pipefail
cd "$(dirname "$0")"
conda env create -f environment.yml 2>/dev/null || conda env update -f environment.yml --prune
mkdir -p gauges/models
[ -f gauges/models/pose_landmarker_full.task ] || curl -fL -o gauges/models/pose_landmarker_full.task \
  https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_full/float16/latest/pose_landmarker_full.task
command -v ffmpeg >/dev/null || echo "Install ffmpeg (sudo apt install ffmpeg)"
command -v v4l2-ctl >/dev/null || echo "Install v4l2-ctl (sudo apt install v4l-utils)"
echo "Ready: conda activate multiangle-gauges"
