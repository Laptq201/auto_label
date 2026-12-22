# Pilot session on a Colab T4 VM (run via: nohup bash /content/session.sh > /content/run.log 2>&1 &).
# Needs: /content/al_src.tar.gz (from colab/pack.sh), Drive mounted (SAM3 weights, outputs).
# Last line of a good run: RUN_DONE <run_id>, then SESSION_END.
set -x
RUN=${RUN:-pilot1}
JOB=${JOB:-jobs/pilot.json}
W=/content/drive/MyDrive/c2d_results/hf_weights/sam3
OUT=/content/drive/MyDrive/auto_label_runs/$RUN
rm -rf /content/al && mkdir -p /content/al && tar xzf /content/al_src.tar.gz -C /content/al
pip install -q -U transformers accelerate pycocotools 2>&1 | tail -3
python -c "import transformers, torch; print('transformers', transformers.__version__, 'torch', torch.__version__, torch.cuda.get_device_name(0))"
mkdir -p /content/models
[ -f /content/models/sam3/config.json ] || { t=$(date +%s); cp -r $W /content/models/sam3; echo "copy_weights_s $(( $(date +%s) - t ))"; }
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 AL_SAM3=/content/models/sam3
unset HF_TOKEN
mkdir -p $OUT
cd /content/al && timeout 3h python -m autolabel.run_session $JOB --out $OUT || echo "DRIVER_EXIT $?"
cp /content/run.log $OUT/run.log 2>/dev/null
echo SESSION_END
