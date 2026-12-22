import os
import subprocess

W = "/content/drive/MyDrive/c2d_results/hf_weights/sam3"
if os.path.isdir(W):
    print("weights:", sorted(os.listdir(W)))
    subprocess.Popen("nohup bash /content/session.sh > /content/run.log 2>&1 &", shell=True)
    print("JOB_STARTED")
else:
    print("NOT_MOUNTED, drive exists:", os.path.isdir("/content/drive/MyDrive"))
