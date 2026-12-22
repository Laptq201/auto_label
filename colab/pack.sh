#!/usr/bin/env bash
# Go/No-Go checks, then build al_src.tar.gz (committed code + images + job.env) for one Colab run.
# Usage: colab/pack.sh <task.yaml> <images dir> <run id> [earlier run dir whose GPU results are reused]
set -euo pipefail
cd "$(dirname "$0")/.."
TASK=$1; IMAGES=$2; RUN=$3; SEED=${4:-}
[[ "$RUN" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "run id: letters, digits, _ and - only"; exit 1; }
[ -z "$(git status --porcelain)" ] || { echo "NO-GO: commit your changes first"; git status --short; exit 1; }
python3 -m pytest -q tests | tail -1
python3 -m autolabel.pipeline check "$TASK" --images "$IMAGES"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
git archive HEAD autolabel tasks colab | tar x -C "$T"
mkdir -p "$T/data"; cp -rL "$IMAGES" "$T/data/in"
printf '{"commit": "%s", "packed_at": "%s"}\n' "$(git rev-parse --short HEAD)" "$(date -Is)" > "$T/VERSION.json"
if [ -n "$SEED" ]; then mkdir "$T/seed"; for d in raw verify pf_rpn; do [ ! -d "$SEED/$d" ] || cp -r "$SEED/$d" "$T/seed/"; done; fi
cp "$TASK" "$T/task.yaml"; echo "RUN=$RUN" > "$T/job.env"
tar czf al_src.tar.gz -C "$T" .
ls -la al_src.tar.gz; echo "GO"
