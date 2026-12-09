#!/usr/bin/env bash
# Fetch the RoadSense code and raw drives this study builds on, pinned to the
# commit the results in this repo were produced with.
set -euo pipefail
COMMIT=afae401b541a10eddf210decd35a969b89275b3a
if [ ! -d roadsense/.git ]; then
  git clone https://github.com/anvaysinkar/RoadSense roadsense
fi
git -C roadsense fetch --depth 1 origin "$COMMIT" 2>/dev/null || true
git -C roadsense checkout -q "$COMMIT"
echo "RoadSense ready at $(git -C roadsense rev-parse --short HEAD)"
