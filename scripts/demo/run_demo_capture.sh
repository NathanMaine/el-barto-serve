#!/usr/bin/env bash
# Record the API walkthrough. Needs: uv, ffmpeg, curl. The first run downloads
# Python packages and Chromium.
#
#   ./run_demo_capture.sh                 stub model, no weights or GPU -> docs/demo/
#   ./run_demo_capture.sh --model DIR     real weights via ../../.venv  -> docs/demo-real/
set -euo pipefail

export CI=1 NO_UPDATE_NOTIFIER=1 PYTHONDONTWRITEBYTECODE=1

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Cached under the user's own directory, never a shared /tmp path.
VENV="${DEMO_VENV:-${XDG_CACHE_HOME:-$HOME/.cache}/elbarto-demo-venv}"
if [[ -e "$VENV" && ! -O "$VENV" ]]; then
    echo "ERROR: $VENV is owned by another user" >&2
    exit 1
fi

for tool in uv ffmpeg curl; do
    command -v "$tool" >/dev/null || { echo "ERROR: $tool not found on PATH" >&2; exit 1; }
done

[[ -x "$VENV/bin/python" ]] || uv venv --python 3.12 "$VENV"
packages=(-r "$HERE/requirements.txt")
if [[ " $* " == *" --model"* ]]; then
    # server.py runs in the project venv, so the recorder needs only its own tools.
    packages=()
    while IFS= read -r line; do packages+=("$line"); done \
        < <(grep -E '^(playwright|pillow)==' "$HERE/requirements.txt")
fi
VIRTUAL_ENV="$VENV" uv pip install --quiet "${packages[@]}"
"$VENV/bin/python" -m playwright install chromium >/dev/null

exec "$VENV/bin/python" "$HERE/run_demo_capture.py" "$@"
