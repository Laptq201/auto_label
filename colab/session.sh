# Runs one packed job on a Colab GPU VM (started by colab/start_job.py after Drive is mounted).
# Outputs go straight to Drive, so a lost VM only loses the image in progress; re-running resumes.
# Last lines of a good run: RUN_DONE <task>, then SESSION_END.
set -x
rm -rf /content/al && mkdir -p /content/al && tar xzf /content/al_src.tar.gz -C /content/al && cd /content/al
. ./job.env
# DRIVE=0: no Drive mount, for jobs whose SAM3 results are already packed as seed. Outputs stay on the VM.
OUT=/content/drive/MyDrive/auto_label_runs/$RUN
[ "${DRIVE:-1}" = 1 ] || OUT=/content/out/$RUN
pip install -q -U transformers accelerate pycocotools 2>&1 | tail -3
mkdir -p /content/models "$OUT"
[ "${DRIVE:-1}" = 0 ] || [ -f /content/models/.sam3_ok ] || { rm -rf /content/models/sam3; cp -r /content/drive/MyDrive/c2d_results/hf_weights/sam3 /content/models/sam3 && touch /content/models/.sam3_ok; }
[ ! -d seed ] || cp -rn seed/. "$OUT/"
python colab/fetch_qwen.py /content/models/qwen 2>&1 | tail -3
if python -c "import yaml; c = yaml.safe_load(open('task.yaml')); exit('pf_rpn' not in c.get('modules', {}).get('find', []))"; then . colab/setup_pf_rpn.sh; fi
export USE_HUB_KERNELS=NO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 AL_SAM3=/content/models/sam3 AL_QWEN=/content/models/qwen
timeout 3h python -m autolabel.pipeline all task.yaml --images data/in --out "$OUT" --budget-min "${BUDGET_MIN:-150}" || echo "DRIVER_EXIT $?"
cp /content/run.log "$OUT/run.log"
tar czf /content/result.tar.gz -C "$(dirname "$OUT")" "$RUN"
echo SESSION_END
