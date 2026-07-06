# 水印批量去除工具 v2.0

基于 **LaMa AI 模型** 的批量去水印网页应用。LaMa（Large Mask Inpainting with Fourier Convolutions）是当前 SOTA 的深度学习图像修复模型，效果远超传统 OpenCV 算法。

## 算法对比

| 算法 | 质量 | 速度 | 显存 | 说明 |
|------|------|------|------|------|
| **LaMa (推荐)** | ⭐⭐⭐⭐⭐ | 中（GPU快/CPU慢） | 2-4G | SOTA 深度学习模型，大面积水印效果好 |
| OpenCV TELEA | ⭐⭐ | 极快 | <1G | 传统算法，适合小区域 |
| OpenCV NS | ⭐⭐⭐ | 快 | <1G | 传统算法，质量略好 |

## 快速开始

### 1. 安装并启动

双击 `start.bat`，或手动执行：

```bash
cd e:/CODE/视频生成/watermark_remover
python -m venv .venv

# 安装依赖（含 IOPaint）
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install iopaint

# 启动
.venv\Scripts\python -m uvicorn app:app --host 0.0.0.0 --port 8000
```

### 2. GPU 加速（可选，强烈推荐）

LaMa 模型在 GPU 上比 CPU 快 10-50 倍。如你有 NVIDIA 显卡：

```bash
.venv\Scripts\pip install torch==2.1.2 torchvision==0.16.2 --index-url https://download.pytorch.org/whl/cu118
```

### 3. 打开网页

浏览器访问 `http://localhost:8000`

## 使用流程

```
① 上传样图 → ② 拖拽框选水印区域 → ③（可选）填入图片文件夹路径 → ④ 选择 LaMa 算法 → 点击开始
```

### 单图模式

**图片文件夹路径留空**时，工具会仅对上方上传的那张样图去水印，无需额外准备文件夹。填入文件夹路径则批量处理该文件夹下的所有图片（水印位置需与样图基本一致）。

## 首次运行说明

- **LaMa 模型自动下载**：首次使用 LaMa 算法时，IOPaint 会自动下载模型文件（约 200MB），下载后缓存到本地，后续使用无需再下载
- **CPU 模式较慢**：如果没有 GPU，LaMa 处理每张图约 10-30 秒（取决于图片大小和 CPU 性能）
- **GPU 模式快**：有 NVIDIA 显卡时，每张图约 1-3 秒

## 技术架构

```
前端: HTML5 + Canvas（拖拽标注） + 原生 JS
后端: FastAPI
AI模型: LaMa (通过 IOPaint CLI 调用)
备用: OpenCV Inpainting (TELEA / NS)
```

## 工作原理

```
1. 用户上传样图，在 Canvas 上拖拽标注水印区域（可多个）
2. 后端根据标注生成黑白 mask 图片
3. 调用 iopaint run --model=lama 命令：
   - 输入：图片文件夹 + mask 图片
   - 模型：LaMa（Fourier Convolutions 大遮罩修复）
   - 输出：处理后的图片到 output/ 目录
4. 前端展示结果，支持预览/下载
```

## 目录结构

```
watermark_remover/
├── app.py              # FastAPI 后端
├── start.bat           # 一键启动
├── requirements.txt    # 依赖
├── .gitignore          # Git 忽略规则
├── static/
│   ├── index.html      # 前端页面
│   ├── style.css       # 样式
│   └── script.js       # 前端逻辑
├── uploads/
│   ├── sample.png      # 上传的样图
│   └── masks/          # 生成的 mask
└── output/             # 处理结果
```

## LaMa 模型说明

**LaMa** (Large Mask Inpainting with Fourier Convolutions) 特点：
- 使用傅里叶卷积，对大区域遮罩修复效果好
- 分辨率鲁棒，能处理不同尺寸图片
- Places2 数据集 SOTA 模型
- GitHub: https://github.com/saic-mdal/lama
- 论文: https://arxiv.org/abs/2109.07161

## 注意事项

- 水印位置应与样图基本一致
- LaMa 对大面积、半透明水印效果显著优于 OpenCV
- 处理大量图片时请耐心等待
- GPU 模式需要 NVIDIA 显卡 + CUDA 版 PyTorch

## 版本管理

本项目使用 Git 进行版本管理。仓库已在项目根目录初始化（默认分支 `main`）。

- `.gitignore` 已排除虚拟环境（`.venv/`）、打包产物（`dist/`、`build/`、`portable_build/`）、运行时数据（`uploads/`、`output/`）等无需入库的内容
- 常用命令：

```bash
git add .                       # 暂存改动
git commit -m "描述本次改动"     # 提交
git log --oneline               # 查看历史
git status                      # 查看状态
```
