#!/bin/bash
# Rebuild on the reference workstation with one CPU worker and an isolated Embree library.
set -euo pipefail
cd "$(dirname "$0")/.."
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=
work="$PWD/.runtime/montbest_final"
mkdir -p "$work/dep"
if [[ ! -e "$work/dep/usr/lib/x86_64-linux-gnu/libembree4.so" ]]; then
    (
        cd "$work/dep"
        apt-get download libembree-dev libembree4-4
        for file in libembree*.deb; do dpkg-deb -x "$file" .; done
    )
fi
g++ -O3 -march=native -std=c++17 -fPIC -shared -ffast-math -I"$work/dep/usr/include" \
    fluid/pour_optics.cpp -L"$work/dep/usr/lib/x86_64-linux-gnu" \
    -Wl,-rpath,"$work/dep/usr/lib/x86_64-linux-gnu" -lembree4 -o "$work/optics.so"
if [[ ! -f .runtime/montbest_cup/v2/moving/266.jpg ]]; then
    python3 -m fluid.pour_reference_review track
fi
if [[ ! -f runs/montbest_paper_match_20261215/visible_jet_sections.csv ]]; then
    python3 -c 'from fluid.check_pour_match import measured_positions; measured_positions()'
fi
if [[ -d "$work/final" ]]; then
    mv "$work/final" "$work/frames_before_$(date +%Y%m%d_%H%M%S_%N)"
fi
nice -n 14 python3 -m fluid.tracked_pour --folder final --size 832
nice -n 14 python3 -m fluid.final_pour_review
