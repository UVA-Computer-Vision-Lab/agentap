#!/usr/bin/env bash
# Build agent-tracker.sif, the image every agent session runs in (harness/sandbox.py), beside this script, on a
# machine with network access (it pulls python:3.11-slim and the pinned Pillow, NumPy and OpenCV). Unprivileged (--fakeroot), about
# 2 minutes.
#
#   bash agentap/harness/build_sif.sh
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export APPTAINER_TMPDIR="${APPTAINER_TMPDIR:-${TMPDIR:-/tmp}}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${XDG_CACHE_HOME:-$HOME/.cache}/apptainer}"
# Build beside the old image and swap it in only when the new one works: a run in progress mounts the image per session.
apptainer build --fakeroot --force "$here/agent-tracker.sif.new" "$here/agent-tracker.def"
apptainer exec --containall "$here/agent-tracker.sif.new" python3 -c "import sys, PIL, numpy, cv2
print('agent-tracker.sif ready: Python', sys.version.split()[0], 'Pillow', PIL.__version__, 'NumPy', numpy.__version__,
      'OpenCV', cv2.__version__)"
mv -f "$here/agent-tracker.sif.new" "$here/agent-tracker.sif"
