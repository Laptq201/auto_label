#!/usr/bin/env bash
# Local side: retry drivemount until the user has granted consent, then start session.sh on the VM.
# Retrying also keeps the VM from being reclaimed while waiting. Stops the VM after MAX_MIN minutes.
# Usage: colab/mount_and_start.sh <session> <log dir>
export PATH="$HOME/.local/bin:$PATH"
S=$1; L=$2; END=$(( $(date +%s) + ${MAX_MIN:-30} * 60 )); i=0
mkdir -p "$L"
while [ "$(date +%s)" -lt "$END" ]; do
  i=$((i + 1))
  (sleep 90; echo) | BROWSER=true timeout 290 colab drivemount -s "$S" > "$L/mount_$i.log" 2>&1
  if grep -q "appears to be lost" "$L/mount_$i.log"; then echo "VM_LOST"; exit 2; fi
  if timeout 100 colab exec -s "$S" -f "$(dirname "$0")/start_job.py" < /dev/null 2>&1 | tee "$L/start.log" | grep -q JOB_STARTED; then
    echo "MOUNTED_AND_STARTED after $i attempt(s)"; exit 0
  fi
done
echo "NO_CONSENT: stopping VM"; colab stop -s "$S"; exit 1
