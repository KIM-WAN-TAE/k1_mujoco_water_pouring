#!/usr/bin/env bash
set -euo pipefail
project_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
python_bin="${K1_PYTHON:-python3.12}"
export PYTHONPATH="${project_root}/environment/site-packages:${project_root}"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HX4_TORCH_PATH="${project_root}/environment/site-packages"
export O="${K1_AUDIT_ROOT:-${project_root}/artifacts/audit}"
export PANEL=half_angle HX4_STATION_VERSION=station_v2
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export WORKERS="${WORKERS:-4}"
export LD_LIBRARY_PATH="${project_root}/environment/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
cd -- "${project_root}"
command="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "${command}" in
  view)
    export MUJOCO_GL=glfw
    for arg in "$@"; do if [[ "${arg}" == --headless ]]; then export MUJOCO_GL=egl; fi; done
    exec "${python_bin}" -S -m simulation.viewer "$@" ;;
  doctor) export MUJOCO_GL="${MUJOCO_GL:-egl}"; exec "${python_bin}" -S -m validation.handoff "$@" ;;
  replay) export MUJOCO_GL="${MUJOCO_GL:-egl}"; exec "${python_bin}" -S -m validation.replay "$@" ;;
  check) exec "${python_bin}" -S -m validation.dataset "$@" ;;
  train) export MUJOCO_GL="${MUJOCO_GL:-egl}"; exec "${python_bin}" -S -m policy.train "$@" ;;
  evaluate) export MUJOCO_GL="${MUJOCO_GL:-egl}"; exec "${python_bin}" -S -m validation.evaluate "$@" ;;
  collect) export MUJOCO_GL="${MUJOCO_GL:-egl}"; exec "${python_bin}" -S -m data.generation.collect "$@" ;;
  generate) export MUJOCO_GL="${MUJOCO_GL:-egl}"; exec "${python_bin}" -S -m data.generation.run "$@" ;;
  python) export MUJOCO_GL="${MUJOCO_GL:-egl}"; exec "${python_bin}" -S "$@" ;;
  help|--help|-h)
    cat <<'TXT'
K1 water RL handoff (Linux x86_64 / Python 3.12)
  ./setup.sh                      Check bundled runtime and local assets
  ./run.sh view                   Open MuJoCo robot/table/bottle/cup scene
  ./run.sh view --play             Replay the default demonstration in the viewer
  ./run.sh view --episode right_2000 --play
  ./run.sh view --headless --output outputs/scene.png
  ./run.sh check --hash            Verify all 96 raw files
  ./run.sh replay left_0004 right_2000
  ./run.sh collect --limit 2       Generate new attempts from accepted scene/job settings
  ./run.sh train --workers 4       Run matched PPO/DAPG in a fresh local output
  ./run.sh evaluate --algorithm ppo --checkpoint outputs/current/ppo_00.pt --limit 2
  ./run.sh generate --help         Final label/calibration generation stages
TXT
    ;;
  *) printf 'Unknown command: %s\nUse ./run.sh --help\n' "${command}" >&2; exit 2 ;;
esac
