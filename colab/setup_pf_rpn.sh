# Source on the VM: builds the separate environment PF-RPN needs and exports AL_PFRPN_*. Public files, no token.
P=/content/pfrpn; mkdir -p $P
[ -d $P/repo ] || { git clone -q https://github.com/tangqh03/PF-RPN $P/repo && git -C $P/repo checkout -q 2cc1085; }
wget -qnc -P $P https://huggingface.co/tangqh/PF-RPN/resolve/main/pf_rpn_swinb_5p_coco_imagenet.pth
pip install -q uv
if [ ! -f $P/.ok ]; then (
  set -e
  unset ${!UV_*}                 # Colab points uv at its own Python
  uv venv -q --clear --python 3.10 $P/env
  uvp() { uv pip install -q --python $P/env/bin/python "$@"; }
  uvp torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
  uvp "numpy<2" "setuptools>=69.0.3,<81" mmengine cython matplotlib pycocotools scipy shapely six terminaltables \
    tqdm "opencv-python-headless<4.11" "transformers<4.41" nltk emoji fairscale
  uvp mmcv==2.1.0 --no-build --find-links https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
  touch $P/.ok
); fi
export AL_PFRPN_PY=$P/env/bin/python AL_PFRPN_REPO=$P/repo AL_PFRPN_WEIGHTS=$P/pf_rpn_swinb_5p_coco_imagenet.pth
