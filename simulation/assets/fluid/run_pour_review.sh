#!/bin/bash
# Run from the project root on the original workstation. Reuses both saved CFD cases.
set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
work="$PWD/.runtime/montbest_cup"
output="runs/montbest_paper_match_20261215"
base="runs/montbest_paper_cup_20261215"
side="runs/montbest_cup_position_compare_20261215/vof_side"
python3 -m fluid.pour_reference_review track
render_case() {
  PYTHONPATH="$PWD:$PWD/.runtime/vof_render" LD_LIBRARY_PATH="$work/cpu_renderer/usr/lib/x86_64-linux-gnu" \
    python3 -m fluid.render_pour_match "$@" --asset physical/assets/montbest_330 \
      --renderer "$work/cpu_renderer/usr/bin/povray" --size 480
}
render_case "$base/vof" "$work/v2/ref" --settling "$base/settling"
render_case "$side" "$work/v2/side"
python3 -m fluid.check_pour_match
python3 -m fluid.pour_reference_review compare
for video in "$output"/{water_contact_comparison,moving_reference}.mp4; do
  ffmpeg -nostdin -v error -xerror -threads 1 -i "$video" -f null -
done
