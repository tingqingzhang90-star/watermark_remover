"""手动复现批量处理流程，定位错误来源"""
import os
import sys
from pathlib import Path

# 沿用 start.bat 的环境设置
BASE = Path(__file__).parent
os.environ["TMP"] = str(BASE / ".tmp")
os.environ["TEMP"] = str(BASE / ".tmp")
os.environ["HF_HOME"] = str(BASE / ".cache" / "huggingface")
os.environ["HUGGINGFACE_HUB_CACHE"] = str(BASE / ".cache" / "huggingface")
os.makedirs(os.environ["TMP"], exist_ok=True)
os.makedirs(os.environ["HF_HOME"], exist_ok=True)

import subprocess

img_dir = BASE / "uploads" / "single_input"
mask_p = BASE / "uploads" / "masks" / "watermark_mask.png"
out_dir = BASE / "output"
img_dir.mkdir(parents=True, exist_ok=True)
out_dir.mkdir(parents=True, exist_ok=True)

# 准备一张测试图和 mask
if not any(img_dir.iterdir()):
    import numpy as np
    import cv2
    test = np.full((200, 200, 3), 200, dtype=np.uint8)
    cv2.imwrite(str(img_dir / "test.png"), test)
    mask = np.zeros((200, 200), dtype=np.uint8)
    mask[20:60, 20:100] = 255
    cv2.imwrite(str(mask_p), mask)

cmd = [
    str(BASE / ".venv" / "Scripts" / "iopaint.exe"),
    "run",
    "--model=lama",
    "--device=cpu",
    f"--image={img_dir}",
    f"--mask={mask_p}",
    f"--output={out_dir}",
]

print("[CMD]", " ".join(cmd), flush=True)
print("[ENV] TMP=", os.environ.get("TMP"), " HF_HOME=", os.environ.get("HF_HOME"), flush=True)
print("---stdout/stderr---", flush=True)
r = subprocess.run(cmd, env=os.environ.copy())
print("---end---", flush=True)
print("returncode =", r.returncode)
