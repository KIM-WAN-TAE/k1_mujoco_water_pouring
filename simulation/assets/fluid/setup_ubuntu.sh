#!/usr/bin/env bash
# Install Ubuntu Noble OpenFOAM packages locally without changing system packages.
set -euo pipefail
project=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
workspace="$project/.runtime"
mkdir -p "$workspace"
stage=$(mktemp -d "$workspace/foam-download.XXXXXX")
trap 'rm -rf -- "$stage"' EXIT
cd "$stage"
apt-get download openfoam libopenfoam libptscotch-7.0 libscotch-7.0 libboost-system1.83.0 libfftw3-double3
mkdir root
for package in ./*.deb; do
  dpkg-deb -x "$package" root
done
if [[ -e "$workspace/foamroot" ]]; then
  test -x "$workspace/foamroot/usr/bin/interFoam"
else
  mv root "$workspace/foamroot"
fi
printf '%s\n' "$workspace/foamroot"
