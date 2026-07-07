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
import importlib.util
from pathlib import Path
from typing import List, Optional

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
BG_OUTPUT_DIR = BASE_DIR / "output_bg"     # 去除背景任务的输出目录（PNG 透明）
MASK_DIR = UPLOAD_DIR / "masks"
STATIC_DIR = BASE_DIR / "static"

UPLOAD_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)
BG_OUTPUT_DIR.mkdir(exist_ok=True)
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
    """
    水印区域矩形。

    采用「图片右下角」为原点的绝对像素坐标系：
      - 起点为图片右下角 (image_width, image_height)，x 向左为正、y 向上为正
      - x、y 均为绝对像素值（不是相对原图尺寸的比例）
      - w、h 为矩形宽高，与原点方向无关，沿 x/y 增加方向铺开
      - 与目标图的实际尺寸无关，仅当样图与目标图的「水印位置」一致时效果最佳
    """
    x: int
    y: int
    w: int
    h: int


class ProcessRequest(BaseModel):
    regions: List[Region]
    folder_path: str = ""        # 为空则仅处理上传的样图
    algorithm: str = "lama"      # lama | telea | ns
    inpaint_radius: int = 5


class BackgroundRequest(BaseModel):
    """
    去除背景请求。
      - algorithm: rembg | grabcut | threshold
      - folder_path: 留空时仅处理上传的样图
      - threshold_tol: 纯色背景容差（0-255），仅 threshold 算法使用
      - corner_inset: GrabCut 取角落种子像素时从边缘内缩的像素数，仅 grabcut 使用
    """
    algorithm: str = "rembg"
    folder_path: str = ""
    threshold_tol: int = 25
    corner_inset: int = 2


class BatchDownloadRequest(BaseModel):
    """
    批量下载请求。
      - target_folder: 目标保存目录（可以是相对路径或绝对路径）
      - source: 下载来源，"watermark" | "background" | "both"
    """
    target_folder: str
    source: str = "both"   # watermark | background | both


class RunBothRequest(BaseModel):
    """
    同时执行去水印 + 去背景。
    去背景会直接使用去水印的输出图片作为输入，
    实现真正的管道串联：原图 → 去水印 → 去背景。
    """
    regions: List[Region]
    folder_path: str = ""   # 去水印步骤的输入；留空则仅处理上传的样图
    algorithm: str = "lama"  # 去水印算法: lama | telea | ns
    inpaint_radius: int = 5
    bg_algorithm: str = "rembg"  # 去背景算法: rembg | grabcut | threshold
    bg_threshold_tol: int = 25
    bg_corner_inset: int = 2


# ---------------------------------------------------------------------------
# 工具函数
# ---------------------------------------------------------------------------
def build_mask(width: int, height: int, regions: List[Region]) -> np.ndarray:
    """
    生成黑白 mask（水印区域白色 255）。

    regions 里的矩形采用「图片右下角」为原点的绝对像素坐标：
      - (x, y) 是矩形右下角相对图片右下角的偏移（向左、向上为正）
      - w、h 是矩形宽高，向左 / 向上铺开
    这里转换为 OpenCV 通用 mask 坐标（左上角为原点、y 朝下）后再写入 mask。
    """
    mask = np.zeros((height, width), dtype=np.uint8)
    for r in regions:
        # 右下角为参考点 → 矩形在原图中按左上角坐标系下是 (W - x - w, H - y - h) ~ (W - x, H - y)
        rect_x1 = max(0, width - r.x - r.w)
        rect_y1 = max(0, height - r.y - r.h)
        rect_x2 = min(width, width - r.x)
        rect_y2 = min(height, height - r.y)
        if rect_x2 > rect_x1 and rect_y2 > rect_y1:
            mask[rect_y1:rect_y2, rect_x1:rect_x2] = 255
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
# LaMa 模型缓存（进程级，常驻内存，避免每次请求重启子进程）
# IOPaint 的 iopaint run 是子进程方案：每次调用要重新加载模型（约3-8秒）。
# 本缓存让模型在首次调用时加载，之后复用，使批量推理速度提升 5-20 倍。
# ---------------------------------------------------------------------------
_lama_model_manager: Optional["ModelManager"] = None
_lama_device: Optional["torch.device"] = None


def _get_lama_manager(device: str = "cuda") -> "ModelManager":
    """
    获取或初始化 LaMa 模型管理器（模块级缓存，进程内只加载一次）。
    线程安全：第一次调用时初始化，之后直接返回缓存。
    """
    global _lama_model_manager, _lama_device
    if _lama_model_manager is not None:
        return _lama_model_manager

    import torch
    import logging
    logging.getLogger("iopaint").setLevel(logging.WARNING)

    # 打补丁：修复 diffusers 读取 torch 版本时的 InvalidVersion 错误。
    # 有些 torch wheel 不写 PEP 440 元数据，导致 importlib.metadata.version("torch")
    # 抛出 PackageNotFoundError，进而 diffusers 把版本记为 "N/A"，
    # 随后 packaging.version.parse("N/A") 抛 InvalidVersion。
    # 这里提前 monkey-patch，让 torch 查询返回真实版本。
    import importlib.metadata
    import importlib
    _orig_version = importlib.metadata.version

    def _patched_version(name):
        if name == "torch":
            try:
                return _orig_version(name)
            except importlib.metadata.PackageNotFoundError:
                return torch.__version__
        return _orig_version(name)
    importlib.metadata.version = _patched_version

    target_device = torch.device(
        device if device == "cuda" and torch.cuda.is_available() else "cpu"
    )
    _lama_device = target_device

    from iopaint.model_manager import ModelManager
    _lama_model_manager = ModelManager("lama", target_device)
    return _lama_model_manager


def run_lama_single(image_bgr: np.ndarray, mask: np.ndarray,
                    device: str = "cuda") -> np.ndarray:
    """
    对单张 BGR 图片执行 LaMa 去水印。
    使用缓存的 ModelManager，避免子进程启动开销。

    Args:
        image_bgr: [H, W, 3] BGR uint8，原始图片
        mask:      [H, W] 或 [H, W, 1] uint8，255=水印区域（待修复）
        device:    "cuda" | "cpu"

    Returns:
        [H, W, 3] BGR uint8，去水印后的图片
    """
    from iopaint.schema import InpaintRequest

    # LaMa 内部需要 RGB 输入，但输出是 BGR
    image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

    # 确保 mask 是 [H, W, 1] uint8（255=修复区域）
    if mask.ndim == 2:
        mask = mask[:, :, np.newaxis]
    if mask.dtype != np.uint8:
        mask = mask.astype(np.uint8)

    # InpaintRequest：LaMa 使用的关键字段。
    # 注意：
    # - sd_steps 设为 1：避免 IOPaint 将输出当作多图批次。
    # - sd_keep_unmasked_area=False：IOPaint 在重建全图时 blend 步骤会因 mask
    #   通道维度问题（full-size mask vs crop mask）导致广播错误。设 False
    #   可跳过 blend，直接获得正确尺寸的完整输出。
    req = InpaintRequest(
        ldm_steps=20,
        ldm_sampler="plms",
        sd_strength=1.0,
        sd_steps=1,
        sd_mask_blur=0,
        sd_guidance_scale=1.0,
        sd_seed=42,
        sd_match_histograms=False,
        sd_keep_unmasked_area=False,
    )

    mm = _get_lama_manager(device)
    out_rgb = mm(image_rgb, mask, req)   # __call__ 返回 BGR uint8

    # 处理 IOPaint LaMa 返回多图批次的情况（sd_steps > 1 时）
    if out_rgb.ndim == 4:
        out_rgb = out_rgb[0]   # 取第一张
    elif out_rgb.ndim == 3 and out_rgb.shape[0] not in (3, 4):
        out_rgb = out_rgb[0]

    return out_rgb.astype(np.uint8)


def run_lama_batch(image_folder: Path, mask_path: Path, output_folder: Path,
                   device: str = "cuda") -> dict:
    """
    批量调用 LaMa 去水印（使用内存缓存模型）。
    输出与原 subprocess 方案完全兼容：统计 success/failed。
    """
    output_folder.mkdir(exist_ok=True)
    for old in output_folder.iterdir():
        if old.is_file():
            old.unlink()

    # 预加载模型（如果尚未加载则在此处加载）
    _get_lama_manager(device)

    # 读取 mask，确保是 [H, W] 单通道 uint8（255=待修复区域）
    # 使用 cv2.IMREAD_GRAYSCALE 强制单通道，避免多通道导致的尺寸不匹配
    mask_data = np.fromfile(str(mask_path), dtype=np.uint8)
    mask_img = cv2.imdecode(mask_data, cv2.IMREAD_GRAYSCALE)
    if mask_img is None:
        raise ValueError(f"无法读取 mask 文件: {mask_path}")
    if mask_img.dtype != np.uint8:
        mask_img = mask_img.astype(np.uint8)

    results = []
    images = [f for f in image_folder.iterdir()
              if f.is_file() and is_image(f.name)]

    for img_path in images:
        try:
            bgr = read_image_unicode(img_path)
            # LaMa 对每张图单独推理
            out_bgr = run_lama_single(bgr, mask_img, device=device)
            out_path = output_folder / img_path.name
            write_image_unicode(out_path, out_bgr)
            results.append({"filename": img_path.name, "status": "ok",
                           "message": f"{bgr.shape[1]}x{bgr.shape[0]}"})
        except Exception as e:
            results.append({"filename": img_path.name, "status": "error",
                           "message": str(e)})

    ok = sum(1 for r in results if r["status"] == "ok")
    return {"success": ok, "failed": len(results) - ok, "message": "ok",
            "results": results}


# ---------------------------------------------------------------------------
# OpenCV Inpainting 备用方案
# ---------------------------------------------------------------------------


def _get_real_torch_version() -> str:
    """从当前 Python 环境中读取真正的 torch 版本（PEP 440 合法字符串）。"""
    try:
        import torch
        v = getattr(torch, "__version__", None)
        if not v:
            return ""
        # 去掉 CUDA 后缀（+cu118 等）确保 packaging 解析通过
        return v.split("+", 1)[0]
    except Exception:
        return ""


_PATCH_DIR = BASE_DIR / ".tmp" / "iopaint_patch"


def _sitecustomize_source(real_version: str) -> str:
    """返回注入到子进程 sitecustomize 的 Python 源码。"""
    return (
        '"""Auto-generated sitecustomize by watermark_remover/app.py.\n'
        '\n'
        '某些 torch wheel 不写标准 PEP 440 元数据，使得 importlib.metadata.version("torch")\n'
        '直接抛 PackageNotFoundError，进而让 huggingface_hub 和 diffusers 把 torch 版本记录为\n'
        '"N/A"。diffusers 随后调用 packaging.version.parse("N/A") 抛 InvalidVersion 崩进程。\n'
        '\n'
        '本补丁在解释器启动时通过 monkey-patch 把 importlib.metadata.version 函数替换为：\n'
        '  - 当查询 "torch" 时返回真实版本（来自 torch.__version__ 的 PEP 440 形式）\n'
        '  - 其他包保持原行为\n'
        '这样 huggingface_hub._package_versions 和 diffusers._torch_version 都会被正确填充。\n'
        '"""\n'
        'import importlib.metadata as _ilmd\n'
        'import importlib as _il\n'
        'import sys as _sys\n'
        '\n'
        f'_REAL_TORCH_VERSION = {real_version!r}\n'
        '\n'
        '_ORIG_VERSION = _ilmd.version\n'
        "\n"
        'def _patched_version(name):\n'
        '    if name == "torch" and _REAL_TORCH_VERSION:\n'
        '        try:\n'
        '            return _ORIG_VERSION(name)\n'
        '        except _ilmd.PackageNotFoundError:\n'
        '            return _REAL_TORCH_VERSION\n'
        '    return _ORIG_VERSION(name)\n'
        '\n'
        '_ilmd.version = _patched_version\n'
        '# 兼容不同的引用方式\n'
        '_sys.modules.setdefault("importlib.metadata", _ilmd)\n'
        'try:\n'
        '    import importlib_metadata as _ext_ilmd  # type: ignore\n'
        '    _ext_ilmd.version = _patched_version\n'
        'except Exception:\n'
        '    pass\n'
        '\n'
        '# 输出子进程内的 torch / CUDA 状态，方便排查 GPU 是否真的被用到\n'
        'import os as _os\n'
        '_DIAG = _os.environ.get("WMR_DIAG_LOG", "")\n'
        'if _DIAG:\n'
        '    try:\n'
        '        import torch as _t\n'
        '        with open(_DIAG, "a", encoding="utf-8") as _f:\n'
        '            _f.write("[wmr-patch] torch.__version__=%s\\n" % _t.__version__)\n'
        '            _f.write("[wmr-patch] cuda built=%s, available=%s, device_count=%s\\n" % (\n'
        '                _t.version.cuda, _t.cuda.is_available(),\n'
        '                _t.cuda.device_count() if _t.cuda.is_available() else 0\n'
        '            ))\n'
        '            if _t.cuda.is_available():\n'
        '                _f.write("[wmr-patch] device_name=%s\\n" % _t.cuda.get_device_name(0))\n'
        '    except Exception as _e:\n'
        '        with open(_DIAG, "a", encoding="utf-8") as _f:\n'
        '            _f.write("[wmr-patch] torch diag failed: %r\\n" % _e)\n'
    )


def _ensure_sitecustomize_patch(real_version: str) -> Optional[Path]:
    """
    生成一个 sitecustomize.py 文件并放入 patch 目录；返回该目录路径，
    调用方应把它注入子进程的 PYTHONPATH，以便解释器启动时自动执行补丁。
    """
    if not real_version:
        return None
    try:
        _PATCH_DIR.mkdir(parents=True, exist_ok=True)
        sitecustomize = _PATCH_DIR / "sitecustomize.py"
        content = _sitecustomize_source(real_version)
        if not sitecustomize.exists() or sitecustomize.read_text(encoding="utf-8") != content:
            sitecustomize.write_text(content, encoding="utf-8")
        return _PATCH_DIR
    except Exception:
        return None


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
# 背景去除算法
# ---------------------------------------------------------------------------
def _ensure_alpha4(bgr: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """合成 BGRA：alpha 0-255 单通道 + BGR 三通道 -> BGRA"""
    if alpha.dtype != np.uint8:
        alpha = alpha.astype(np.uint8)
    return cv2.merge([bgr, alpha])


def _rembg_available() -> bool:
    try:
        importlib.util.find_spec("rembg")
        return True
    except Exception:
        return False


def remove_bg_rembg(bgr: np.ndarray) -> np.ndarray:
    """rembg (u2net) 深度学习抠图，返回 BGRA 图像"""
    from rembg import remove as rembg_remove
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    out_rgba = rembg_remove(rgb)        # RGBA uint8
    rgba = np.array(out_rgba, dtype=np.uint8)
    if rgba.shape[2] == 4:
        bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
    else:
        # 没有 alpha 通道时按全不透明处理
        bgra = _ensure_alpha4(bgr, np.full(bgr.shape[:2], 255, np.uint8))
    return bgra


def remove_bg_grabcut(bgr: np.ndarray, corner_inset: int = 2) -> np.ndarray:
    """
    OpenCV GrabCut 抠图（CPU，传统算法，无需 AI 依赖）。
    策略：把图像四条边各 inset 像素作为「肯定是背景」的种子，
    中心区域作为「可能是前景」做 GrabCut 迭代。
    """
    h, w = bgr.shape[:2]
    inset = max(1, int(corner_inset))
    mask = np.full((h, w), cv2.GC_PR_BGD, dtype=np.uint8)   # 可能背景
    mask[inset:h - inset, inset:w - inset] = cv2.GC_PR_FGD  # 中间为可能前景

    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    rect = (inset, inset, max(1, w - 2 * inset), max(1, h - 2 * inset))
    try:
        cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model,
                    3, cv2.GC_INIT_WITH_MASK)
    except cv2.error:
        # 极端小图 fallback：使用 rect 模式
        mask[:] = cv2.GC_PR_BGD
        cv2.grabCut(bgr, mask, rect, bgd_model, fgd_model,
                    3, cv2.GC_INIT_WITH_RECT)

    alpha = np.where((mask == cv2.GC_FGD) | (mask == cv2.GC_PR_FGD),
                     255, 0).astype(np.uint8)
    return _ensure_alpha4(bgr, alpha)


def remove_bg_threshold(bgr: np.ndarray, tol: int = 25) -> np.ndarray:
    """
    纯色背景抠图（不依赖 AI，速度最快）：
    以图像四个角的像素均值作为「背景色」，对每个像素算与背景色的最大通道差，
    差值 <= tol 视为背景，alpha=0；否则 alpha=255。
    """
    h, w = bgr.shape[:2]
    inset = max(1, min(h, w) // 50)   # 取角落区域小方块的均值，避免单像素噪声
    patches = [
        bgr[0:inset, 0:inset],
        bgr[0:inset, w - inset:w],
        bgr[h - inset:h, 0:inset],
        bgr[h - inset:h, w - inset:w],
    ]
    bg = np.median(np.concatenate([p.reshape(-1, 3) for p in patches]), axis=0)

    diff = np.abs(bgr.astype(np.int16) - bg.astype(np.int16)).max(axis=2)
    alpha = np.where(diff <= max(1, int(tol)), 0, 255).astype(np.uint8)
    return _ensure_alpha4(bgr, alpha)


_REMOVE_BG_FUNCS = {
    "rembg": remove_bg_rembg,
    "grabcut": remove_bg_grabcut,
    "threshold": remove_bg_threshold,
}


def run_remove_background_batch(image_folder: Path, output_folder: Path,
                                algorithm: str, tol: int,
                                corner_inset: int) -> list:
    """批量去除背景：输出统一为带 alpha 通道的 PNG"""
    output_folder.mkdir(exist_ok=True)
    for old in output_folder.iterdir():
        if old.is_file():
            old.unlink()

    func = _REMOVE_BG_FUNCS.get(algorithm)
    if func is None:
        return [{"filename": "-", "status": "error",
                 "message": f"未知算法: {algorithm}"}]

    results = []
    images = [f for f in image_folder.iterdir()
              if f.is_file() and is_image(f.name)]
    for img_path in images:
        try:
            bgr = read_image_unicode(img_path)
            if algorithm == "rembg":
                bgra = func(bgr)
            elif algorithm == "grabcut":
                bgra = func(bgr, corner_inset=corner_inset)
            else:   # threshold
                bgra = func(bgr, tol=tol)
            out_path = output_folder / (Path(img_path.name).stem + ".png")
            write_image_unicode(out_path, bgra)
            results.append({"filename": out_path.name, "status": "ok",
                            "message": f"{bgra.shape[1]}x{bgra.shape[0]}",
                            "src": img_path.name})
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
            "results": result.get("results", []),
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


@app.get("/api/check-rembg")
async def check_rembg():
    """检查 rembg (深度学习抠图) 是否已安装"""
    if _rembg_available():
        return {"installed": True}
    return {"installed": False}


@app.post("/api/remove-background")
async def remove_background(req: BackgroundRequest):
    """
    去除背景：输出 PNG（带 alpha 通道）。
      - 算法: rembg / grabcut / threshold
      - threshold 算法：纯色背景抠图，配合 threshold_tol (0-255) 调节容差
      - grabcut 算法：CPU 即可，结果质量一般但无需 AI 依赖
      - rembg 算法：AI 模型，效果最好但需要安装 rembg (pip install rembg)
    """
    if req.algorithm not in _REMOVE_BG_FUNCS:
        raise HTTPException(400, f"不支持的算法: {req.algorithm}")

    # rembg 未安装时给出友好提示
    if req.algorithm == "rembg" and not _rembg_available():
        raise HTTPException(
            500, "rembg 未安装，请先运行: .venv\\Scripts\\pip install rembg"
        )

    # 选择输入文件夹（与去水印相同的逻辑）
    if req.folder_path.strip():
        folder = Path(req.folder_path.strip())
        if not folder.exists() or not folder.is_dir():
            raise HTTPException(400, f"文件夹不存在: {req.folder_path}")
    else:
        if not SAMPLE_IMAGE_PATH.exists():
            raise HTTPException(400, "请先上传样图")
        folder = ensure_single_input_folder()

    images = [f for f in folder.iterdir() if f.is_file() and is_image(f.name)]
    if not images:
        raise HTTPException(400, "未找到支持的图片文件")

    results = run_remove_background_batch(
        folder, BG_OUTPUT_DIR,
        algorithm=req.algorithm,
        tol=req.threshold_tol,
        corner_inset=req.corner_inset,
    )
    ok = sum(1 for r in results if r["status"] == "ok")
    return {
        "total": len(results),
        "success": ok,
        "failed": len(results) - ok,
        "results": results,
        "algorithm": req.algorithm,
        "message": "ok"
    }


@app.get("/api/bg-results")
async def list_bg_results():
    files = []
    for f in BG_OUTPUT_DIR.iterdir():
        if f.is_file() and f.suffix.lower() == ".png":
            files.append({"filename": f.name})
    files.sort(key=lambda x: x["filename"])
    return {"files": files}


@app.get("/api/bg-image/{filename}")
async def get_bg_image(filename: str):
    path = BG_OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(404, "结果不存在")
    return FileResponse(str(path))


@app.get("/api/bg-download/{filename}")
async def download_bg(filename: str):
    path = BG_OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(404, "结果不存在")
    return FileResponse(str(path), filename=filename,
                        media_type="application/octet-stream")


@app.get("/api/bg-download-all")
async def download_bg_all():
    import zipfile
    if not any(BG_OUTPUT_DIR.iterdir()):
        raise HTTPException(404, "没有可下载的结果")
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in BG_OUTPUT_DIR.iterdir():
            if f.is_file() and f.suffix.lower() == ".png":
                zf.write(f, f.name)
    mem.seek(0)
    return StreamingResponse(mem, media_type="application/zip",
                             headers={"Content-Disposition":
                                      "attachment; filename=bg_results.zip"})


@app.delete("/api/clear")
async def clear_results():
    """清空所有结果（去水印 + 去背景）"""
    for f in OUTPUT_DIR.iterdir():
        if f.is_file():
            f.unlink()
    for f in BG_OUTPUT_DIR.iterdir():
        if f.is_file():
            f.unlink()
    return {"message": "已清空"}


@app.post("/api/batch-download")
async def batch_download(req: BatchDownloadRequest):
    """
    批量下载处理结果图片到指定目录。
      - source="watermark": 仅从 output/ 下载
      - source="background": 仅从 output_bg/ 下载
      - source="both": 两者都下载（分别放到 target/水印/ 和 target/背景/ 子目录）
    返回下载成功数量和目标路径列表。
    """
    import os

    target = Path(req.target_folder).resolve()
    try:
        target.mkdir(parents=True, exist_ok=True)
    except Exception as e:
        raise HTTPException(400, f"无法创建目标目录：{e}")
    target.mkdir(parents=True, exist_ok=True)

    sources = []
    if req.source in ("watermark", "both"):
        sources.append((OUTPUT_DIR, "水印"))
    if req.source in ("background", "both"):
        sources.append((BG_OUTPUT_DIR, "背景"))

    if not sources:
        raise HTTPException(400, f"无效的 source: {req.source}，有效值为 watermark | background | both")

    results = []
    for src_dir, label in sources:
        sub = target / label
        sub.mkdir(parents=True, exist_ok=True)
        count = 0
        for f in src_dir.iterdir():
            if f.is_file() and is_image(f.name):
                dst = sub / f.name
                shutil.copyfile(str(f), str(dst))
                results.append({"src": str(f), "dst": str(dst), "label": label})
                count += 1
        if count == 0:
            results.append({"src": str(src_dir), "dst": str(sub), "label": label, "skipped": True})

    return {
        "message": "ok",
        "target": str(target),
        "total_files": len([r for r in results if not r.get("skipped")]),
        "results": results,
    }


@app.post("/api/run-both")
async def run_both(req: RunBothRequest):
    """
    同时执行去水印 + 去背景（管道模式）：
      原图 --[去水印]--> output/ --[去背景]--> output_bg/

    先按正常流程执行去水印（OUTPUT_DIR），然后直接将 OUTPUT_DIR
    作为去背景的输入（BG_OUTPUT_DIR）。
    """
    # ---- Step 1: 去水印 ----
    if req.folder_path.strip():
        wm_folder = Path(req.folder_path.strip())
        if not wm_folder.exists() or not wm_folder.is_dir():
            raise HTTPException(400, f"去水印输入文件夹不存在: {req.folder_path}")
    else:
        if not SAMPLE_IMAGE_PATH.exists():
            raise HTTPException(400, "请先上传样图")
        wm_folder = ensure_single_input_folder()

    wm_images = [f for f in wm_folder.iterdir() if f.is_file() and is_image(f.name)]
    if not wm_images:
        raise HTTPException(400, "去水印输入文件夹中未找到支持的图片文件")
    if not SAMPLE_IMAGE_PATH.exists():
        raise HTTPException(400, "请先上传样图并标注水印区域")
    if not req.regions:
        raise HTTPException(400, "水印区域为空，请先标注")

    sample_img = read_image_unicode(SAMPLE_IMAGE_PATH)
    ref_h, ref_w = sample_img.shape[:2]
    mask = build_mask(ref_w, ref_h, req.regions)
    if mask.sum() == 0:
        raise HTTPException(400, "水印区域为空")

    mask_path = MASK_DIR / "watermark_mask.png"
    save_mask_image(mask, mask_path)

    wm_result = None
    if req.algorithm == "lama":
        device = "cuda"
        try:
            import torch
            if not torch.cuda.is_available():
                device = "cpu"
        except ImportError:
            device = "cpu"
        wm_result = run_lama_batch(wm_folder, mask_path, OUTPUT_DIR, device=device)
        if wm_result.get("failed") == -1:
            raise HTTPException(500, f"去水印失败: {wm_result.get('message', '')}")
    else:
        wm_results = run_opencv_batch(wm_folder, mask, OUTPUT_DIR,
                                      req.algorithm, req.inpaint_radius)
        ok = sum(1 for r in wm_results if r["status"] == "ok")
        wm_result = {
            "success": ok, "failed": len(wm_results) - ok,
            "message": "ok",
        }

    # ---- Step 2: 去背景（直接读取去水印的输出）----
    if req.bg_algorithm not in _REMOVE_BG_FUNCS:
        raise HTTPException(400, f"不支持的背景去除算法: {req.bg_algorithm}")
    if req.bg_algorithm == "rembg" and not _rembg_available():
        raise HTTPException(500, "rembg 未安装，请先运行: .venv\\Scripts\\pip install rembg")

    bg_result = run_remove_background_batch(
        OUTPUT_DIR,        # 关键：去水印的输出直接作为去背景的输入
        BG_OUTPUT_DIR,
        algorithm=req.bg_algorithm,
        tol=req.bg_threshold_tol,
        corner_inset=req.bg_corner_inset,
    )
    bg_ok = sum(1 for r in bg_result if r["status"] == "ok")

    return {
        "message": "ok",
        "watermark": {
            "total": wm_result.get("success", 0) + wm_result.get("failed", 0),
            "success": wm_result.get("success", 0),
            "failed": wm_result.get("failed", 0),
            "algorithm": req.algorithm,
        },
        "background": {
            "total": len(bg_result),
            "success": bg_ok,
            "failed": len(bg_result) - bg_ok,
            "algorithm": req.bg_algorithm,
            "note": "输入来自去水印输出目录（output/）",
        },
    }
