#!/usr/bin/env bash
# Keep the reference data intact. Each launch creates its own portable run folder.
set -euo pipefail
cd "$(dirname "$0")"
root="$PWD"
export ISAAC_SIM_ROOT="${ISAAC_SIM_ROOT:-$HOME/Downloads/isaac-sim-standalone-4.5.0-linux-x86_64}"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
if [[ ! -x "$ISAAC_SIM_ROOT/python.sh" ]]; then
  echo 'Set ISAAC_SIM_ROOT to the Isaac Sim 4.5 standalone root.' >&2
  exit 1
fi
if [[ " $* " == *" --help "* || " $* " == *" -h "* ]]; then exec "$ISAAC_SIM_ROOT/python.sh" code/demo.py --help; fi
if [[ " $* " == *" --record "* || " $* " == *" --vision-screen "* ]]; then
  command -v ffmpeg >/dev/null || { echo 'ffmpeg with libx264 required' >&2; exit 1; }
  test -r /usr/share/fonts/truetype/dejavu/DejaVuSans.ttf || { echo 'Install fonts-dejavu-core' >&2; exit 1; }
fi
if [[ " $* " == *" --screen "* || " $* " == *" --vision-screen "* ]]; then
  : "${DISPLAY:?Log into an X11 desktop for --screen}"
  for binary in ffmpeg xprop xwininfo; do command -v "$binary" >/dev/null || { echo "Missing $binary" >&2; exit 1; }; done
fi
mkdir -p runs
out="$(mktemp -d "$root/runs/$(date +%Y%m%d-%H%M%S)-XXXX")"
mkdir -p "$out"/{isaac_sim,results,videos,documentation/images,code}
cp -a models "$out/"
cp code/*.py "$out/code/"
cp -a isaac_sim/{charuco.png,wrist.json,m1013,DOOSAN_LICENSE.txt} "$out/isaac_sim/"
echo "Isaac Sim output: $out"
cd "$out"
"$ISAAC_SIM_ROOT/python.sh" code/demo.py "$@" 2>&1 | tee run.log
test -f isaac_sim/completed.usdc
echo "Completed: $out"
