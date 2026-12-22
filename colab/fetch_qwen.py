"""Download the public VLM weights named in task.yaml to argv[1] (no token needed)."""
import sys

import yaml
from huggingface_hub import snapshot_download

cfg = yaml.safe_load(open("task.yaml"))
if "verify" in ((cfg.get("modules") or {}).get("understand") or []):
    repo = (cfg.get("verify") or {}).get("model", "Qwen/Qwen3-VL-4B-Instruct")
    snapshot_download(repo, local_dir=sys.argv[1], allow_patterns=["*.json", "*.txt", "*.safetensors", "*.jinja"])
    print("VLM_OK", repo)
