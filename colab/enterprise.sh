#!/usr/bin/env bash
# Colab Enterprise from the command line only (no console, no Drive consent). Needs `gcloud auth login` once.
#   colab/enterprise.sh setup                       bucket + T4 and L4 templates (safe to repeat)
#   colab/enterprise.sh run <job> <src.tar.gz> <script inside it> [timeout, default 2h]
#   colab/enterprise.sh status                      executions and machines still alive (alive = costs money)
#   colab/enterprise.sh get <job> <local dir>       download results
# The script runs in /content/job; everything it writes to $OUT is saved to the bucket every minute.
# `run` tries a T4 in each region, then an L4 (dearer, faster). A region without a free GPU costs nothing.
# Settings live in ~/.config/auto_label/gcp.env (not in git): GCP_PROJECT, GCP_BUCKET, GCP_REGION (bucket), GCP_REGIONS (machines).
set -euo pipefail
. "${AL_GCP_ENV:-$HOME/.config/auto_label/gcp.env}"
GC=(gcloud --quiet --project="$GCP_PROJECT")
REGIONS=${GCP_REGIONS:-$GCP_REGION}; GPUS=${GCP_GPUS:-t4 l4}
spec() { case $1 in t4) echo n1-standard-4 NVIDIA_TESLA_T4 ;; l4) echo g2-standard-4 NVIDIA_L4 ;; esac; }
case "${1:-}" in
setup)
  SA=$("${GC[@]}" projects describe "$GCP_PROJECT" --format='value(projectNumber)')-compute@developer.gserviceaccount.com
  "${GC[@]}" storage buckets describe "gs://$GCP_BUCKET" --format='value(name)' 2>/dev/null ||
    "${GC[@]}" storage buckets create "gs://$GCP_BUCKET" --location="$GCP_REGION" --uniform-bucket-level-access --public-access-prevention
  for r in roles/storage.objectAdmin roles/storage.legacyBucketReader; do       # this bucket only
    "${GC[@]}" storage buckets add-iam-policy-binding "gs://$GCP_BUCKET" --member="serviceAccount:$SA" --role=$r --format=none; done
  # Project-wide, but only: read its own job, write logs.
  "${GC[@]}" iam roles describe al_notebook_runner --format='value(name)' 2>/dev/null ||
    "${GC[@]}" iam roles create al_notebook_runner --title="auto_label notebook runner" --stage=GA --format='value(name)' \
      --permissions=aiplatform.notebookExecutionJobs.get,logging.logEntries.create
  "${GC[@]}" projects add-iam-policy-binding "$GCP_PROJECT" --member="serviceAccount:$SA" \
    --role="projects/$GCP_PROJECT/roles/al_notebook_runner" --condition=None --format=none
  for R in $REGIONS; do for G in $GPUS; do (
    T=al-$G; read -r MT AT <<< "$(spec $G)"
    "${GC[@]}" colab runtime-templates describe $T --region=$R --format='value(name)' 2>/dev/null ||
      "${GC[@]}" colab runtime-templates create --runtime-template-id=$T --display-name=$T --region=$R \
        --machine-type=$MT --accelerator-type=$AT --accelerator-count=1 --idle-shutdown-timeout=10m --no-enable-euc
  ) & done; done; wait
  ;;
run)
  J=$2; [[ "$J" =~ ^[A-Za-z0-9_-]+$ ]] || { echo "job: letters, digits, _ and - only"; exit 1; }
  B=gs://$GCP_BUCKET/jobs/$J; N=$(mktemp --suffix=.ipynb); trap 'rm -f "$N"' EXIT
  "${GC[@]}" storage cp "$3" "$B/src.tar.gz"
  python3 - "$B" "$4" > "$N" <<'P'
import json, sys
b, script = sys.argv[1:]
code = f'''import subprocess
sh = r"""mkdir -p /content/job /content/out; cd /content/job; gcloud storage cp -q {b}/src.tar.gz . && tar xzf src.tar.gz
export OUT=/content/out
( while sleep 60; do gcloud storage rsync -q -r $OUT {b}/out; done ) >/dev/null 2>&1 & S=$!
bash {script} > $OUT/run.log 2>&1; R=$?; echo "JOB_EXIT $R" >> $OUT/run.log; kill $S
gcloud storage rsync -q -r $OUT {b}/out; tail -c 1500 $OUT/run.log; exit $R"""
p = subprocess.run(["bash", "-c", sh], capture_output=True, text=True)
print(p.stdout[-3000:], p.stderr[-3000:]); assert p.returncode == 0'''
print(json.dumps({"cells": [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": code}],
                  "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}}, "nbformat": 4, "nbformat_minor": 5}))
P
  SA=$("${GC[@]}" projects describe "$GCP_PROJECT" --format='value(projectNumber)')-compute@developer.gserviceaccount.com
  for G in $GPUS; do for R in $REGIONS; do
    ID=$("${GC[@]}" colab executions create --display-name="$J" --region=$R --notebook-runtime-template=al-$G \
      --direct-content="$N" --gcs-output-uri="$B/notebook" --service-account="$SA" --execution-timeout="${5:-2h}" --async 2>&1 |
      grep -oE 'notebookExecutionJobs/[0-9]+' | head -1 | cut -d/ -f2) || { echo "$G $R: not available"; continue; }
    for _ in $(seq 40); do       # queued -> running, or failed when the region has no T4 left
      sleep 8; ST=$("${GC[@]}" colab executions describe "$ID" --region=$R --format='value(jobState,status.message)' 2>/dev/null || true)
      case "$ST" in *FAILED*|*RUNNING*|*SUCCEEDED*) break ;; esac
    done
    echo "$G $R: $(cut -c1-150 <<< "$ST")"
    # Anything but "no resources" or "no quota" stops here, so the same job never runs twice.
    grep -qiE "enough resources|quota" <<< "$ST" || { [[ "$ST" != *FAILED* ]] || exit 1; echo "JOB_IN $R $G"; exit 0; }
  done; done
  echo "NO_GPU ($GPUS) in: $REGIONS"; exit 2
  ;;
status)
  for R in $REGIONS; do (
    X=$("${GC[@]}" colab executions list --region=$R --sort-by=~createTime --limit=3 --format='value[separator="  "](displayName,jobState,createTime)' 2>/dev/null | sed "s/^/$R  job  /")
    M=$("${GC[@]}" colab runtimes list --region=$R --format='value[separator="  "](displayName,runtimeState,createTime)' 2>/dev/null | sed "s/^/$R  MACHINE  /")
    printf '%s\n%s\n' "$X" "$M" | sed '/^$/d'
  ) & done; wait
  ;;
get) mkdir -p "$3"; "${GC[@]}" storage rsync -r "gs://$GCP_BUCKET/jobs/$2/out" "$3" ;;
*) sed -n '2,9p' "$0"; exit 1 ;;
esac
