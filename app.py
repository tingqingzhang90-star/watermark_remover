"""
水印批量去除工具 - FastAPI 后端 (v2 - LaMa AI 模型)
功能：
  1. 上传样图，在样图上标注水印区域
  2. 对指定文件夹下的所有图片批量去水印
算法：
  - LaMa (默认，SOTA AI 模型，质量最高) - 通过 IOPaint 调用
  - OpenCV TELEA / NS (快速备用方案)
"""
import os
import io
import json
import shutil
import subprocess
from pathlib import Path
from typing import List

import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import FileResponse, StreamingResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

# ---------------------------------------------------------------------------
# 路径配置
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
UPLOAD_DIR = BASE_DIR / "uploads"
OUTPUT_DIR = BASE_DIR / "output"
MASK_DIR = UPLOAD_DIR / "masks"
STATIC_DIR = BASE_DIR / "static"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
MASK_DIR.mkdir(exist_ok=True)

SAMPLE_IMAGE_PATH = UPLOAD_DIR / "sample.png"
SINGLE_INPUT_DIR = UPLOAD_DIR / "single_input"   # 单图模式输入文件夹
sample_original_name = "sample.png"  # 记录样图原始文件名（单图模式输出用，可变）

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tiff"}

app = FastAPI(title="水印批量去除工具", version="2.0.0")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------
class Region(BaseModel):
    x: int
    y: int
    w: int
    h: int


class ProcessRequest(BaseModel):
    regions: List[Region]
    folder_path: str = ""        # 为空则仅处理上传的样图
    algorithm: str = "lama"      # lama | telea | ns
    inpaint_radius: int = 5


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def build_mask(width: int, height: int, regions: List[Region]) -> np.ndarray:
    """生成黑白 mask（水印区域白色 255）"""
    mask = np.zeros((height, width), dtype=np.uint8)
    for r in regions:
        x1 = max(0, r.x)
        y1 = max(0, r.y)
        x2 = min(width, r.x + r.w)
        y2 = min(height, r.y + r.h)
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255
    return mask


def save_mask_image(mask: np.ndarray, path: Path):
    """保存 mask 为 PNG 图片（支持中文路径）"""
    write_image_unicode(path, mask)


def read_image_unicode(path: Path) -> np.ndarray:
    """支持中文路径的图片读取"""
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        raise ValueError("文件为空")
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("无法解析图片")
    return img


def write_image_unicode(path: Path, img: np.ndarray):
    """支持中文路径的图片写入"""
    ext = path.suffix.lower()
    if ext in ('.jpg', '.jpeg'):
        ok, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    elif ext == '.png':
        ok, buf = cv2.imencode('.png', img, [cv2.IMWRITE_PNG_COMPRESSION, 6])
    elif ext == '.webp':
        ok, buf = cv2.imencode('.webp', img)
    else:
        ok, buf = cv2.imencode('.png', img)
    if not ok:
        raise ValueError("图片编码失败")
    buf.tofile(str(path))


def is_image(filename: str) -> bool:
    return Path(filename).suffix.lower() in IMAGE_EXTS


def ensure_single_input_folder() -> Path:
    """单图模式：把上传的样图复制到独立输入文件夹，复用批量处理流程"""
    SINGLE_INPUT_DIR.mkdir(exist_ok=True)
    for old in SINGLE_INPUT_DIR.iterdir():
        if old.is_file():
            old.unlink()
    dst = SINGLE_INPUT_DIR / sample_original_name
    shutil.copyfile(str(SAMPLE_IMAGE_PATH), str(dst))
    return SINGLE_INPUT_DIR


# ---------------------------------------------------------------------------
# LaMa 模型处理（通过 IOPaint CLI 调用）
# ---------------------------------------------------------------------------
def run_lama_batch(image_folder: Path, mask_path: Path, output_folder: Path,
                   device: str = "cuda") -> dict:
    """
    调用 IOPaint 命令行进行 LaMa 模型批量去水印
    """
    output_folder.mkdir(exist_ok=True)
    for old in output_folder.iterdir():
        if old.is_file():
            old.unlink()

    # 使用当前虚拟环境中的 iopaint 命令
    if os.name == 'nt':
        iopaint_cmd = str(BASE_DIR / ".venv" / "Scripts" / "iopaint.exe")
    else:
        iopaint_cmd = str(BASE_DIR / ".venv" / "bin" / "iopaint")

    cmd = [
        iopaint_cmd, "run",
        "--model=lama",
        f"--device={device}",
        f"--image={str(image_folder)}",
        f"--mask={str(mask_path)}",
        f"--output={str(output_folder)}",
    ]

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=3600,  # 1小时超时
            encoding='utf-8',
            errors='replace'
        )
        if result.returncode != 0:
            stderr_msg = result.stderr[-500:] if result.stderr else "未知错误"
            return {"success": 0, "failed": -1,
                    "message": f"IOPaint 运行失败: {stderr_msg}"}

        # 统计成功数量
        out_files = [f for f in output_folder.iterdir()
                     if f.is_file() and is_image(f.name)]
        total_input = [f for f in image_folder.iterdir()
                       if f.is_file() and is_image(f.name)]
        return {"success": len(out_files),
                "failed": len(total_input) - len(out_files),
                "message": "ok"}

    except FileNotFoundError:
        return {"success": 0, "failed": -1,
                "message": f"未找到 iopaint 命令: {iopaint_cmd}，请先安装: .venv\\Scripts\\pip install iopaint"}
    except subprocess.TimeoutExpired:
        return {"success": 0, "failed": -1,
                "message": "处理超时（超过1小时）"}
    except Exception as e:
        return {"success": 0, "failed": -1,
                "message": f"运行异常: {str(e)}"}


# ---------------------------------------------------------------------------
# OpenCV Inpainting 备用方案
# ---------------------------------------------------------------------------
def run_opencv_batch(image_folder: Path, mask: np.ndarray,
                     output_folder: Path, algorithm: str,
                     radius: int) -> list:
    """OpenCV inpainting 批量处理（快速备用方案）"""
    output_folder.mkdir(exist_ok=True)
    for old in output_folder.iterdir():
        if old.is_file():
            old.unlink()

    ref_h, ref_w = mask.shape[:2]
    flag = cv2.INPAINT_TELEA if algorithm == "telea" else cv2.INPAINT_NS
    results = []

    images = [f for f in image_folder.iterdir() if f.is_file() and is_image(f.name)]
    for img_path in images:
        try:
            bgr = read_image_unicode(img_path)
            local_mask = mask
            if bgr.shape[:2] != (ref_h, ref_w):
                local_mask = cv2.resize(mask, (bgr.shape[1], bgr.shape[0]),
                                        interpolation=cv2.INTER_NEAREST)
            out_bgr = cv2.inpaint(bgr, local_mask, radius, flag)
            out_path = output_folder / img_path.name
            write_image_unicode(out_path, out_bgr)
            results.append({"filename": img_path.name, "status": "ok",
                             "message": f"{bgr.shape[1]}x{bgr.shape[0]}"})
        except Exception as e:
            results.append({"filename": img_path.name, "status": "error",
                            "message": str(e)})
    return results


# ---------------------------------------------------------------------------
# API 路由
# ---------------------------------------------------------------------------
@app.get("/")
async def index():
    return FileResponse(str(STATIC_DIR / "index.html"))


@app.post("/api/upload-sample")
async def upload_sample(file: UploadFile = File(...)):
    global sample_original_name
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(400, "请上传图片文件")

    content = await file.read()
    SAMPLE_IMAGE_PATH.write_bytes(content)
    sample_original_name = file.filename or "sample.png"

    arr = np.frombuffer(content, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(400, "无法解析图片")

    h, w = img.shape[:2]
    return {"width": w, "height": h, "filename": file.filename}


@app.get("/api/sample-image")
async def get_sample_image():
    if not SAMPLE_IMAGE_PATH.exists():
        raise HTTPException(404, "尚未上传样图")
    return FileResponse(str(SAMPLE_IMAGE_PATH))


@app.post("/api/check-iopaint")
async def check_iopaint():
    """检查 IOPaint 是否已安装（通过 Python 模块检测，不依赖系统 PATH）"""
    import importlib.util
    spec = importlib.util.find_spec("iopaint")
    if spec is not None:
        return {"installed": True, "version": "1.6.0"}
    return {"installed": False, "version": ""}


@app.post("/api/process-folder")
async def process_folder(req: ProcessRequest):
    """批量处理文件夹 / 单图处理（未填路径时仅处理上传的样图）"""
    if req.folder_path.strip():
        folder = Path(req.folder_path.strip())
        if not folder.exists() or not folder.is_dir():
            raise HTTPException(400, f"文件夹不存在: {req.folder_path}")
    else:
        # 未填文件夹路径：仅处理上传的样图
        if not SAMPLE_IMAGE_PATH.exists():
            raise HTTPException(400, "请先上传样图")
        folder = ensure_single_input_folder()

    images = [f for f in folder.iterdir() if f.is_file() and is_image(f.name)]
    if not images:
        raise HTTPException(400, "未找到支持的图片文件")

    if not SAMPLE_IMAGE_PATH.exists():
        raise HTTPException(400, "请先上传样图并标注水印区域")
    if not req.regions:
        raise HTTPException(400, "水印区域为空，请先标注")

    # 读取样图尺寸
    sample_img = read_image_unicode(SAMPLE_IMAGE_PATH)
    ref_h, ref_w = sample_img.shape[:2]
    mask = build_mask(ref_w, ref_h, req.regions)
    if mask.sum() == 0:
        raise HTTPException(400, "水印区域为空")

    # 保存 mask
    mask_path = MASK_DIR / "watermark_mask.png"
    save_mask_image(mask, mask_path)

    # ---- LaMa 模型处理 ----
    if req.algorithm == "lama":
        # 检测设备：优先 CUDA
        device = "cuda"
        try:
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
        except ImportError:
            device = "cpu"

        result = run_lama_batch(folder, mask_path, OUTPUT_DIR, device=device)

        if result["failed"] == -1:
            # IOPaint 不可用，返回错误信息
            raise HTTPException(500, result["message"])

        return {
            "total": len(images),
            "success": result["success"],
            "failed": result["failed"],
            "results": [],
            "algorithm": "lama",
            "device": device,
            "message": result["message"]
        }

    # ---- OpenCV 备用方案 ----
    results = run_opencv_batch(folder, mask, OUTPUT_DIR,
                              req.algorithm, req.inpaint_radius)
    ok = sum(1 for r in results if r["status"] == "ok")
    return {
        "total": len(results),
        "success": ok,
        "failed": len(results) - ok,
        "results": results,
        "algorithm": req.algorithm,
        "device": "cpu"
    }


@app.get("/api/mask-preview")
async def get_mask_preview():
    """预览生成的 mask"""
    mask_path = MASK_DIR / "watermark_mask.png"
    if not mask_path.exists():
        raise HTTPException(404, "尚未生成 mask")
    return FileResponse(str(mask_path))


@app.get("/api/results")
async def list_results():
    files = []
    for f in OUTPUT_DIR.iterdir():
        if f.is_file() and is_image(f.name):
            files.append({"filename": f.name})
    files.sort(key=lambda x: x["filename"])
    return {"files": files}


@app.get("/api/result-image/{filename}")
async def get_result_image(filename: str):
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(404, "结果不存在")
    return FileResponse(str(path))


@app.get("/api/download/{filename}")
async def download_result(filename: str):
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(404, "结果不存在")
    return FileResponse(str(path), filename=filename,
                        media_type="application/octet-stream")


@app.get("/api/download-all")
async def download_all():
    import zipfile
    if not any(OUTPUT_DIR.iterdir()):
        raise HTTPException(404, "没有可下载的结果")

    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in OUTPUT_DIR.iterdir():
            if f.is_file() and is_image(f.name):
                zf.write(f, f.name)
    mem.seek(0)
    return StreamingResponse(mem, media_type="application/zip",
                             headers={"Content-Disposition":
                                      "attachment; filename=results.zip"})


@app.delete("/api/clear")
async def clear_results():
    for f in OUTPUT_DIR.iterdir():
        if f.is_file():
            f.unlink()
    return {"message": "已清空"}
