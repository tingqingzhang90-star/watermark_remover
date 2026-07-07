/* =========================================================================
 * 水印批量去除工具 - 前端逻辑
 * 功能：样图上传、Canvas 拖拽标注、批量处理调用、结果预览
 * ======================================================================== */
(function () {
  'use strict';

  // ---- DOM ----
  const $ = id => document.getElementById(id);
  const uploadZone = $('uploadZone');
  const fileInput = $('fileInput');
  const canvasContainer = $('canvasContainer');
  const canvasPlaceholder = $('canvasPlaceholder');
  const regionList = $('regionList');
  const clearRegionsBtn = $('clearRegionsBtn');
  const folderPath = $('folderPath');
  const algorithm = $('algorithm');
  const radius = $('radius');
  const radiusVal = $('radiusVal');
  const processBtn = $('processBtn');
  const progressWrap = $('progressWrap');
  const progressFill = $('progressFill');
  const progressText = $('progressText');
  const resultCard = $('resultCard');
  const resultGrid = $('resultGrid');
  const toastEl = $('toast');

  // ---- 状态 ----
  let regions = [];        // 已标注的水印区域
  let imgWidth = 0;        // 样图原始宽度
  let imgHeight = 0;       // 样图原始高度
  let canvas = null;
  let ctx = null;
  let img = null;          // Image 对象
  let scale = 1;            // Canvas 显示缩放比例
  let isDrawing = false;
  let startX = 0, startY = 0;
  let workMode = 'watermark';  // 当前工作模式: watermark | background | both

  // ---- Toast ----
  function toast(msg, type) {
    toastEl.textContent = msg;
    toastEl.className = 'toast show toast-' + (type || 'success');
    setTimeout(() => { toastEl.className = 'toast'; }, 3500);
  }

  // ---- Step 1: 上传样图 ----
  uploadZone.addEventListener('click', () => fileInput.click());
  uploadZone.addEventListener('dragover', e => {
    e.preventDefault(); uploadZone.style.borderColor = '#3b82f6';
  });
  uploadZone.addEventListener('dragleave', () => {
    uploadZone.style.borderColor = '#475569';
  });
  uploadZone.addEventListener('drop', e => {
    e.preventDefault();
    uploadZone.style.borderColor = '#475569';
    const f = e.dataTransfer.files[0];
    if (f) uploadSample(f);
  });
  fileInput.addEventListener('change', e => {
    const f = e.target.files[0];
    if (f) uploadSample(f);
  });

  async function uploadSample(file) {
    const fd = new FormData();
    fd.append('file', file);
    try {
      const res = await fetch('/api/upload-sample', { method: 'POST', body: fd });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || '上传失败');
      }
      const data = await res.json();
      imgWidth = data.width;
      imgHeight = data.height;
      regions = [];
      loadSampleImage();
      toast('样图上传成功：' + data.width + '×' + data.height, 'success');
    } catch (e) {
      toast('上传失败：' + e.message, 'error');
    }
  }

  // ---- Step 2: 加载样图并初始化 Canvas ----
  function loadSampleImage() {
    if (canvasPlaceholder) canvasPlaceholder.style.display = 'none';
    canvasContainer.innerHTML = '';

    canvas = document.createElement('canvas');
    ctx = canvas.getContext('2d');

    img = new Image();
    img.onload = function () {
      // 计算 Canvas 显示尺寸（最大宽度 800）
      const maxW = 800;
      scale = Math.min(1, maxW / imgWidth);
      canvas.width = imgWidth * scale;
      canvas.height = imgHeight * scale;
      canvas.id = 'annotateCanvas';
      canvasContainer.appendChild(canvas);
      drawAll();
      bindCanvasEvents();
      updateRegionList();
    };
    img.src = '/api/sample-image?t=' + Date.now();
  }

  function bindCanvasEvents() {
    canvas.onmousedown = onMouseDown;
    canvas.onmousemove = onMouseMove;
    canvas.onmouseup = onMouseUp;
    canvas.onmouseleave = onMouseUp;
  }

  function getMousePos(e) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: Math.round((e.clientX - rect.left) * (canvas.width / rect.width)),
      y: Math.round((e.clientY - rect.top) * (canvas.height / rect.height))
    };
  }

  function onMouseDown(e) {
    isDrawing = true;
    const p = getMousePos(e);
    startX = p.x;
    startY = p.y;
  }

  function onMouseMove(e) {
    if (!isDrawing) return;
    const p = getMousePos(e);
    drawAll();
    // 画当前拖拽中的框
    ctx.strokeStyle = '#3b82f6';
    ctx.lineWidth = 2;
    ctx.setLineDash([6, 4]);
    ctx.strokeRect(Math.min(startX, p.x), Math.min(startY, p.y),
                   Math.abs(p.x - startX), Math.abs(p.y - startY));
    ctx.setLineDash([]);
  }

  function onMouseUp(e) {
    if (!isDrawing) return;
    isDrawing = false;
    const p = getMousePos(e);
    const canvasW = Math.abs(p.x - startX);
    const canvasH = Math.abs(p.y - startY);
    // 最小区域 5x5 (Canvas 显示坐标)
    if (canvasW > 5 && canvasH > 5) {
      // 先换算到原图像素（左上角坐标系）
      const rectLeft = Math.round(Math.min(startX, p.x) / scale);
      const rectTop = Math.round(Math.min(startY, p.y) / scale);
      const w = Math.round(canvasW / scale);
      const h = Math.round(canvasH / scale);
      // 再换算到「图片右下角」为原点的坐标：
      //   x = 原图宽  - (rect_left + w)
      //   y = 原图高  - (rect_top + h)
      const region = {
        x: imgWidth - rectLeft - w,
        y: imgHeight - rectTop - h,
        w: w,
        h: h
      };
      regions.push(region);
      updateRegionList();
    }
    drawAll();
  }

  function drawAll() {
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
    // 画已标注区域（region 存的是「图片右下角」为原点的坐标）
    regions.forEach((r, i) => {
      // rect 在原图坐标（左上角系）下的位置
      const rectLeft = imgWidth - r.x - r.w;
      const rectTop = imgHeight - r.y - r.h;
      const x = rectLeft * scale;
      const y = rectTop * scale;
      const w = r.w * scale;
      const h = r.h * scale;
      // 半透明红色遮罩
      ctx.fillStyle = 'rgba(220, 38, 38, 0.35)';
      ctx.fillRect(x, y, w, h);
      // 红色边框
      ctx.strokeStyle = '#ef4444';
      ctx.lineWidth = 2;
      ctx.strokeRect(x, y, w, h);
      // 编号
      ctx.fillStyle = '#fff';
      ctx.font = 'bold 14px sans-serif';
      ctx.fillText('#' + (i + 1), x + 4, y + 16);
    });
  }

  function updateRegionList() {
    if (regions.length === 0) {
      regionList.innerHTML =
        '<p style="font-size:12px;color:#64748b;padding:8px 0;">暂无标注</p>' +
        '<p style="font-size:11px;color:#475569;padding:4px 0;">坐标以图片右下角为原点，x/y 为矩形右下角相对图片右下角的像素偏移（左 / 上为正）。</p>';
      return;
    }
    regionList.innerHTML =
      '<p style="font-size:11px;color:#94a3b8;padding:0 0 6px;">坐标以图片右下角为原点（左 / 上为正）</p>' +
      regions.map((r, i) => `
        <div class="region-item">
          <span>#${i + 1} &nbsp; x:${r.x} y:${r.y} w:${r.w} h:${r.h}</span>
          <button class="del" onclick="removeRegion(${i})" title="删除">×</button>
        </div>
      `).join('');
  }

  window.removeRegion = function (idx) {
    regions.splice(idx, 1);
    updateRegionList();
    drawAll();
  };

  clearRegionsBtn.onclick = function () {
    regions = [];
    updateRegionList();
    if (canvas) drawAll();
  };

  // ---- Step 3: 批量处理 ----
  radius.oninput = () => { radiusVal.textContent = radius.value; };

  // 算法切换时显示/隐藏半径设置
  const algorithmEl = $('algorithm');
  const radiusGroup = $('radiusGroup');
  const algoHint = $('algoHint');
  algorithmEl.onchange = function () {
    if (this.value === 'lama') {
      radiusGroup.style.display = 'none';
      algoHint.textContent = 'LaMa 是 SOTA 深度学习模型，效果远超传统算法。首次运行会自动下载模型（约200MB）';
    } else {
      radiusGroup.style.display = 'block';
      algoHint.textContent = '传统算法速度快，适合简单小水印区域';
    }
  };

  // 页面加载时检查 IOPaint 是否安装
  async function checkIopaint() {
    const statusEl = $('iopaintStatus');
    const msgEl = $('iopaintMsg');
    try {
      const res = await fetch('/api/check-iopaint', { method: 'POST' });
      const data = await res.json();
      statusEl.style.display = 'block';
      if (data.installed) {
        msgEl.style.background = '#14532d';
        msgEl.style.color = '#4ade80';
        msgEl.innerHTML = '✅ IOPaint 已安装 (v' + data.version + ') - LaMa 可用';
      } else {
        msgEl.style.background = '#78350f';
        msgEl.style.color = '#fbbf24';
        msgEl.innerHTML = '⚠ IOPaint 未安装，LaMa 不可用。请运行: <code style="background:#0f172a;padding:2px 6px;border-radius:3px;">pip install iopaint</code>，或使用 OpenCV 模式';
      }
    } catch (e) {
      // 忽略
    }
  }
  checkIopaint();

  processBtn.onclick = async function () {
    if (regions.length === 0) { toast('请先标注水印区域', 'error'); return; }
    const fp = folderPath.value.trim();
    // 未填文件夹路径时，仅处理上传的样图

    const algo = algorithmEl.value;
    processBtn.disabled = true;
    progressWrap.style.display = 'block';
    progressFill.style.width = '20%';

    if (algo === 'lama') {
      progressText.textContent = '正在运行 LaMa AI 模型（首次会下载模型，请耐心等待）...';
    } else {
      progressText.textContent = '正在处理...';
    }
    progressFill.style.width = '40%';

    try {
      const res = await fetch('/api/process-folder', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          regions: regions,
          folder_path: fp,
          algorithm: algo,
          inpaint_radius: parseInt(radius.value)
        })
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || '处理失败');
      }
      const data = await res.json();
      progressFill.style.width = '100%';
      const dev = data.device ? ` [${data.device.toUpperCase()}]` : '';
      progressText.textContent = `完成！成功 ${data.success}/${data.total} 张${dev}`;
      toast(`处理完成：成功 ${data.success} 张${dev}`, 'success');
      loadResults();
    } catch (e) {
      progressText.textContent = '处理失败';
      toast('处理失败：' + e.message, 'error');
    } finally {
      processBtn.disabled = false;
    }
  };

  // ---- Step 4: 结果预览 ----
  async function loadResults() {
    try {
      const res = await fetch('/api/results');
      const data = await res.json();
      resultCard.style.display = 'block';
      if (data.files.length === 0) {
        resultGrid.innerHTML = '<p style="color:#64748b;font-size:13px;">暂无结果</p>';
        return;
      }
      resultGrid.innerHTML = data.files.map(f => `
        <div class="result-card">
          <img src="/api/result-image/${encodeURIComponent(f.filename)}?t=${Date.now()}"
               onclick="window.open(this.src)" title="点击查看大图">
          <div class="info">
            <span class="name" title="${f.filename}">${f.filename}</span>
            <div class="actions">
              <a href="/api/download/${encodeURIComponent(f.filename)}" title="下载">⬇</a>
            </div>
          </div>
        </div>
      `).join('');
    } catch (e) {
      toast('加载结果失败：' + e.message, 'error');
    }
  }

  window.loadResults = loadResults;

  // ==========================================================================
  // 顶部「工作模式」切换
  // ==========================================================================
  const modeSwitch = $('modeSwitch');
  const modeHint = $('modeHint');
  const bothActions = $('bothActions');
  const bothProcessBtn = $('bothProcessBtn');
  const bothProgressWrap = $('bothProgressWrap');
  const bothProgressFill = $('bothProgressFill');
  const bothProgressText = $('bothProgressText');

  const MODE_LABEL = {
    watermark: '仅去水印',
    background: '仅去背景',
    both: '同时去水印+去背景',
  };

  function applyWorkMode() {
    // 显示/隐藏三个按钮：根据模式决定哪个是「主操作按钮」
    // - watermark: 显示 processBtn（去水印），隐藏 bgProcessBtn
    // - background: 隐藏 processBtn，显示 bgProcessBtn
    // - both: 隐藏两者，显示 bothActions 一键按钮
    if (workMode === 'watermark') {
      processBtn.style.display = '';
      $('bgProcessBtn').style.display = 'none';
      bothActions.style.display = 'none';
    } else if (workMode === 'background') {
      processBtn.style.display = 'none';
      $('bgProcessBtn').style.display = '';
      bothActions.style.display = 'none';
    } else {
      processBtn.style.display = 'none';
      $('bgProcessBtn').style.display = 'none';
      bothActions.style.display = 'block';
    }
    modeHint.innerHTML = '当前模式：<strong>' + MODE_LABEL[workMode] + '</strong>。' +
      (workMode === 'both'
        ? '点击下方按钮即可同时执行两个任务。'
        : (workMode === 'background'
            ? '请在下方「去除背景」卡片中设置参数后点击对应按钮。'
            : '所有图片仅执行去水印。'));
  }

  if (modeSwitch) {
    modeSwitch.addEventListener('change', e => {
      if (e.target && e.target.name === 'workMode') {
        workMode = e.target.value;
        applyWorkMode();
      }
    });
  }

  // ==========================================================================
  // ⑤ 去除背景（独立功能，与去水印互不影响）
  // ==========================================================================
  const bgAlgorithm = $('bgAlgorithm');
  const bgAlgoHint = $('bgAlgoHint');
  const bgTol = $('bgTol');
  const bgTolVal = $('bgTolVal');
  const bgTolHint = $('bgTolHint');
  const bgProcessBtn = $('bgProcessBtn');
  const bgProgressWrap = $('bgProgressWrap');
  const bgProgressFill = $('bgProgressFill');
  const bgProgressText = $('bgProgressText');
  const bgResultCard = $('bgResultCard');
  const bgResultGrid = $('bgResultGrid');
  const bgFolderPath = $('bgFolderPath');

  bgTol.oninput = () => { bgTolVal.textContent = bgTol.value; };

  function updateBgAlgoUI() {
    const algo = bgAlgorithm.value;
    if (algo === 'threshold') {
      bgTolHint.textContent = '纯色背景容差 (0-255)。值越大保留的边缘像素越多。';
      bgTol.max = 120;
    } else if (algo === 'grabcut') {
      bgTolHint.textContent = 'GrabCut 取边缘背景种子时的内缩像素数（用于去掉主体边界的颜色泄漏）。';
      bgTol.max = 30;
    } else {
      bgTolHint.textContent = 'rembg 使用内置 alpha 模型，无可调参数。';
      bgTol.max = 120;
    }
    bgTolVal.textContent = bgTol.value;
  }
  bgAlgorithm.onchange = updateBgAlgoUI;
  updateBgAlgoUI();

  // 检查 rembg 是否安装
  async function checkRembg() {
    const statusEl = $('bgIopaintStatus');
    const msgEl = $('bgIopaintMsg');
    try {
      const res = await fetch('/api/check-rembg');
      const data = await res.json();
      statusEl.style.display = 'block';
      if (data.installed) {
        msgEl.style.background = '#14532d';
        msgEl.style.color = '#4ade80';
        msgEl.innerHTML = '✅ rembg 已安装 - AI 去背景可用';
      } else {
        msgEl.style.background = '#78350f';
        msgEl.style.color = '#fbbf24';
        msgEl.innerHTML = '⚠ rembg 未安装，AI 去背景不可用。请运行: <code style="background:#0f172a;padding:2px 6px;border-radius:3px;">pip install rembg</code>，或使用 GrabCut / 纯色阈值模式';
      }
    } catch (e) { /* ignore */ }
  }
  checkRembg();

  bgProcessBtn.onclick = async function () {
    const fp = bgFolderPath.value.trim();   // 使用去背景独立的文件夹路径
    const algo = bgAlgorithm.value;

    bgProcessBtn.disabled = true;
    bgProgressWrap.style.display = 'block';
    bgProgressFill.style.width = '20%';
    bgProgressText.textContent = '正在去除背景...';
    bgProgressFill.style.width = '40%';

    try {
      const res = await fetch('/api/remove-background', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          algorithm: algo,
          folder_path: fp,
          threshold_tol: parseInt(bgTol.value),
          corner_inset: parseInt(bgTol.value)
        })
      });
      if (!res.ok) {
        const err = await res.json();
        throw new Error(err.detail || '去除背景失败');
      }
      const data = await res.json();
      bgProgressFill.style.width = '100%';
      bgProgressText.textContent = `完成！成功 ${data.success}/${data.total} 张`;
      toast(`背景去除完成：成功 ${data.success} 张`, 'success');
      loadBgResults();
    } catch (e) {
      bgProgressText.textContent = '去除背景失败';
      toast('去除背景失败：' + e.message, 'error');
    } finally {
      bgProcessBtn.disabled = false;
    }
  };

  async function loadBgResults() {
    try {
      const res = await fetch('/api/bg-results');
      const data = await res.json();
      bgResultCard.style.display = 'block';
      if (data.files.length === 0) {
        bgResultGrid.innerHTML = '<p style="color:#64748b;font-size:13px;">暂无结果</p>';
        return;
      }
      bgResultGrid.innerHTML = data.files.map(f => `
        <div class="result-card" style="background:repeating-conic-gradient(#475569 0 25%, #334155 0 50%) 50% / 14px 14px;">
          <img src="/api/bg-image/${encodeURIComponent(f.filename)}?t=${Date.now()}"
               onclick="window.open(this.src)" title="点击查看大图">
          <div class="info">
            <span class="name" title="${f.filename}">${f.filename}</span>
            <div class="actions">
              <a href="/api/bg-download/${encodeURIComponent(f.filename)}" title="下载">⬇</a>
            </div>
          </div>
        </div>
      `).join('');
    } catch (e) {
      toast('加载结果失败：' + e.message, 'error');
    }
  }

  window.loadBgResults = loadBgResults;

  // ==========================================================================
  // 「同时去水印+去背景」一键执行（串行调用两个 API）
  // ==========================================================================
  async function callApi(path, body) {
    const res = await fetch(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) {
      let detail = '请求失败';
      try { detail = (await res.json()).detail || detail; } catch (e) {}
      throw new Error(detail);
    }
    return res.json();
  }

  if (bothProcessBtn) {
    bothProcessBtn.onclick = async function () {
      if (regions.length === 0) {
        toast('请先标注水印区域', 'error');
        return;
      }
      const fpWm = folderPath.value.trim();
      const fpBg = bgFolderPath.value.trim();

      bothProcessBtn.disabled = true;
      bothProgressWrap.style.display = 'block';
      bothProgressFill.style.width = '5%';
      bothProgressText.textContent = '▶ 第 1/2 步：去水印...';
      bothProgressFill.style.width = '15%';

      let wmResult = null;
      let bgResult = null;
      try {
        wmResult = await callApi('/api/process-folder', {
          regions: regions,
          folder_path: fpWm,
          algorithm: algorithmEl.value,
          inpaint_radius: parseInt(radius.value),
        });
        bothProgressFill.style.width = '55%';
        bothProgressText.textContent =
          `✔ 第 1 步完成（${wmResult.success}/${wmResult.total}）。▶ 第 2/2 步：去背景...`;

        bgResult = await callApi('/api/remove-background', {
          algorithm: bgAlgorithm.value,
          folder_path: fpBg,
          threshold_tol: parseInt(bgTol.value),
          corner_inset: parseInt(bgTol.value),
        });
        bothProgressFill.style.width = '100%';
        bothProgressText.textContent =
          `✔ 全部完成！去水印 ${wmResult.success}/${wmResult.total} 张 + 去背景 ${bgResult.success}/${bgResult.total} 张`;
        toast(
          `同时执行完成：去水印 ${wmResult.success} 张，去背景 ${bgResult.success} 张`,
          'success'
        );
        // 刷新两边的结果预览
        loadResults();
        loadBgResults();
      } catch (e) {
        bothProgressText.textContent = '执行失败：' + e.message;
        toast('同时执行失败：' + e.message, 'error');
        // 部分完成时也刷新一下
        if (wmResult) loadResults();
        if (bgResult) loadBgResults();
      } finally {
        bothProcessBtn.disabled = false;
      }
    };
  }

  // 页面加载时初始化模式 UI（防御性：即使 DOMContentLoaded 已过也手动调一次）
  document.addEventListener('DOMContentLoaded', applyWorkMode);
  applyWorkMode();

  // ==========================================================================
  // 批量下载：处理结果图片到指定目录
  // ==========================================================================
  const batchDownloadFolder = $('batchDownloadFolder');
  const batchDownloadText = $('batchDownloadText');
  const batchDownloadWm = $('batchDownloadWm');
  const batchDownloadBg = $('batchDownloadBg');
  const batchDownloadBoth = $('batchDownloadBoth');

  function doBatchDownload(source, btnEl) {
    const folder = batchDownloadFolder.value.trim();
    if (!folder) {
      toast('请先输入目标保存目录', 'error');
      return;
    }
    const origText = btnEl.textContent;
    btnEl.disabled = true;
    batchDownloadText.style.display = 'block';
    batchDownloadText.textContent = '正在下载...';

    fetch('/api/batch-download', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ target_folder: folder, source: source }),
    })
      .then(r => r.json())
      .then(data => {
        if (data.message !== 'ok') {
          throw new Error(data.detail || data.message);
        }
        batchDownloadText.textContent =
          `✅ 已下载 ${data.total_files} 个文件到：${data.target}`;
        toast(`批量下载完成：${data.total_files} 个文件 → ${data.target}`, 'success');
      })
      .catch(e => {
        batchDownloadText.textContent = '下载失败：' + e.message;
        toast('批量下载失败：' + e.message, 'error');
      })
      .finally(() => { btnEl.disabled = false; });
  }

  if (batchDownloadWm) {
    batchDownloadWm.onclick = () => doBatchDownload('watermark', batchDownloadWm);
    batchDownloadBg.onclick = () => doBatchDownload('background', batchDownloadBg);
    batchDownloadBoth.onclick = () => doBatchDownload('both', batchDownloadBoth);
  }

})();
