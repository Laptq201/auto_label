# On the VM. Needs /content/imgs.tar.gz and /content/run.py. Public weights only, no Drive.
set -x
cd /content; mkdir -p imgs w out; tar xzf imgs.tar.gz -C imgs
[ -d PF-RPN ] || { git clone -q https://github.com/tangqh03/PF-RPN; git -C PF-RPN checkout -q 2cc1085; }
[ -d WeDetect ] || { git clone -q https://github.com/WeChatCV/WeDetect; git -C WeDetect checkout -q 42c34c6; }
H=https://huggingface.co
wget -qnc -P w $H/fushh7/WeDetect/resolve/main/wedetect_base_uni.pth $H/fushh7/WeDetect/resolve/main/wedetect_large_uni.pth $H/tangqh/PF-RPN/resolve/main/pf_rpn_swinb_5p_coco_imagenet.pth
ls -la w
for s in base large; do [ -f out/wedetect_$s.json ] || python run.py wedetect-$s WeDetect w/wedetect_${s}_uni.pth imgs out/wedetect_$s.json 2>&1 | tail -45; done
pip install -q uv
[ -d v ] || uv venv -q --python 3.10 v
unset ${!UV_*}                 # Colab points uv at its own Python 3.13
uvp() { uv pip install -q --python /content/v/bin/python "$@"; }
uvp torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
uvp "numpy<2" "setuptools>=69.0.3,<81" mmengine cython matplotlib pycocotools scipy shapely six terminaltables tqdm "opencv-python-headless<4.11" "transformers<4.41" nltk emoji fairscale
uvp "mmcv==2.1.0" --no-build --find-links https://download.openmmlab.com/mmcv/dist/cu118/torch2.1.0/index.html
MPLBACKEND=agg v/bin/python run.py pfrpn PF-RPN w/pf_rpn_swinb_5p_coco_imagenet.pth imgs out/pfrpn.json 2>&1 | tail -45
tar czf result.tar.gz out
echo SESSION_END
