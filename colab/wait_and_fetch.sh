#!/usr/bin/env bash
# Local side, after mount: wait for the job, download the result, always stop the VM.
# Ends with one of: DOWNLOADED, JOB_FAILED (downloaded, but the driver exited with an error), VM_LOST, TIMEOUT.
# Usage: colab/wait_and_fetch.sh <session> <log dir> <result file> [max minutes]
export PATH="$HOME/.local/bin:$PATH"
S=$1; L=$2; OUT=$3; END=$(( $(date +%s) + ${4:-90} * 60 )); lost=0; state=TIMEOUT
mkdir -p "$L"; trap 'colab stop -s "$S"' EXIT
echo 'print(open("/content/run.log").read()[-2500:])' > "$L/tail.py"
while [ "$(date +%s)" -lt "$END" ]; do
  sleep 20
  timeout 100 colab exec -s "$S" -f "$L/tail.py" < /dev/null > "$L/tail.log" 2>&1
  if grep -q SESSION_END "$L/tail.log"; then state=DONE; break; fi
  if grep -qE "not found|appears to be lost" "$L/tail.log"; then lost=$((lost + 1)); else lost=0; fi
  [ $lost -ge 3 ] && { echo "VM_LOST: finished images are on Drive, a new run resumes there"; exit 2; }
done
[ $state = TIMEOUT ] && { echo TIMEOUT; exit 1; }
for _ in 1 2 3; do timeout 300 colab download -s "$S" /content/result.tar.gz "$OUT" < /dev/null && break; done
if grep -q DRIVER_EXIT "$L/tail.log"; then echo JOB_FAILED; grep -E "Error|DRIVER_EXIT" "$L/tail.log" | tail -3; exit 1; fi
[ -s "$OUT" ] && echo DOWNLOADED
