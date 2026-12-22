# Runs a packed job (colab/pack.sh) on Colab Enterprise: colab/enterprise.sh run <job> al_src.tar.gz colab/ent_job.sh
# Needs a seed holding the SAM3 / PF-RPN results: SAM3 weights are not in the bucket yet.
set -x; . ./job.env
R=$OUT/$RUN; mkdir -p "$R"; [ ! -d seed ] || cp -rn seed/. "$R/"
pip install -q -U transformers accelerate pycocotools 2>&1 | tail -2; pip install -q flash-linear-attention 2>&1 | tail -1
export USE_HUB_KERNELS=NO AL_QWEN=/content/models/qwen
python colab/fetch_qwen.py $AL_QWEN 2>&1 | grep -v "it/s" | tail -3
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
[ ! -f extra.sh ] || . ./extra.sh
python -m autolabel.pipeline all task.yaml --images data/in --out "$R" --budget-min "${BUDGET_MIN:-60}"
