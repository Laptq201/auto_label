#!/usr/bin/env bash
# Build al_src.tar.gz from the committed tree + pilot data, with VERSION.json (git hash, dirty flag).
set -e
cd "$(dirname "$0")/.."
DIRTY=$([ -n "$(git status --porcelain)" ] && echo true || echo false)
printf '{"commit": "%s", "dirty": %s, "packed_at": "%s"}\n' "$(git rev-parse --short HEAD)" "$DIRTY" "$(date -Is)" > VERSION.json
tar czf al_src.tar.gz VERSION.json autolabel jobs colab data/pilot
rm VERSION.json
ls -la al_src.tar.gz; echo "dirty=$DIRTY"
