let canvas, ctx;
let originalImage = null;
let maskCanvas = null;
let rects = [];        // 已确认的框选区域 [{x1, y1, x2, y2}]
let startPoint = null; // 当前拖拽起点
let dragRect = null;   // 正在拖拽的预览矩形

let inputDir = '';     // 已选图片目录
let selectMode = false; // 框选模式
let slideTimer = null;  // 轮播定时器

const OUTPUT_SUBDIR = 'WM-free'; // 输出目录固定为图片目录下的子目录

document.addEventListener('DOMContentLoaded', () => {
    canvas = document.getElementById('canvas');
    ctx = canvas.getContext('2d');

    // 初始化掩码画布
    maskCanvas = document.createElement('canvas');

    // 事件监听
    canvas.addEventListener('mousedown', startDrag);
    canvas.addEventListener('mousemove', drag);
    canvas.addEventListener('mouseup', endDrag);
    canvas.addEventListener('mouseout', cancelDrag);

    document.getElementById('pickInputDirBtn').addEventListener('click', pickInputDir);
    document.getElementById('selectModeBtn').addEventListener('click', enableSelectMode);
    document.getElementById('cancelSelectBtn').addEventListener('click', cancelSelect);
    document.getElementById('processBtn').addEventListener('click', processBatch);
    document.getElementById('refreshBtn').addEventListener('click', () => location.reload());
});

// 选择图片目录：弹原生对话框，并自动取出一张样例显示在画布上
async function pickInputDir() {
    const btn = document.getElementById('pickInputDirBtn');
    btn.disabled = true;
    btn.textContent = '等待选择...';
    try {
        const resp = await fetch('/api/pick-dir');
        const data = await resp.json();
        if (!resp.ok) {
            throw new Error(data.detail || '无法打开目录选择器');
        }
        if (!data.path) return; // 用户取消

        inputDir = data.path;
        await loadSample();
        enableSelectMode();
        updateButtonStates();
    } catch (error) {
        alert('选择目录失败：' + error.message);
    } finally {
        btn.disabled = false;
        btn.textContent = '选择图片目录';
    }
}

// 从图片目录自动加载一张样例图
async function loadSample() {
    const resp = await fetch('/api/sample-image?dir=' + encodeURIComponent(inputDir));
    if (!resp.ok) {
        const data = await resp.json().catch(() => ({}));
        throw new Error(data.detail || '目录中没有图片文件');
    }
    const blob = await resp.blob();
    const url = URL.createObjectURL(blob);

    const img = new Image();
    await new Promise((resolve, reject) => {
        img.onload = resolve;
        img.onerror = () => reject(new Error('样例图片加载失败'));
        img.src = url;
    });

    canvas.width = img.width;
    canvas.height = img.height;
    maskCanvas.width = img.width;
    maskCanvas.height = img.height;

    originalImage = img;
    rects = [];
    dragRect = null;
    startPoint = null;

    document.getElementById('canvasPanel').style.display = 'block';
    stopSlideshow();
    redrawCanvas();
}

// ===== 框选模式 =====
function enableSelectMode() {
    if (!originalImage) return;
    stopSlideshow();
    selectMode = true;
    document.getElementById('canvasPanel').style.display = 'block';
    updateButtonStates();
}

function cancelSelect() {
    if (!originalImage) return;
    stopSlideshow();
    rects = [];
    dragRect = null;
    startPoint = null;
    selectMode = false;
    redrawCanvas();
    updateButtonStates();
}

function updateButtonStates() {
    document.getElementById('selectModeBtn').disabled = !originalImage;
    document.getElementById('selectModeBtn').classList.toggle('active', selectMode);
    document.getElementById('cancelSelectBtn').disabled = !originalImage;
    document.getElementById('processBtn').disabled = !(originalImage && rects.length > 0);
}

// ===== 画布框选交互 =====
function startDrag(e) {
    if (!originalImage || !selectMode) return;
    e.preventDefault();
    const [x, y] = getCanvasCoordinates(e);
    startPoint = [x, y];
    dragRect = { x1: x, y1: y, x2: x, y2: y };
}

function drag(e) {
    if (!startPoint || !originalImage) return;

    const [x, y] = getCanvasCoordinates(e);
    dragRect = {
        x1: startPoint[0], y1: startPoint[1],
        x2: x, y2: y
    };
    redrawCanvas();
}

function endDrag() {
    if (!dragRect || !originalImage) return;

    const rect = normalizeRect(dragRect);
    dragRect = null;
    startPoint = null;

    // 忽略过小的误触框选
    if (rect.width >= 3 && rect.height >= 3) {
        rects.push(rect);
    }
    redrawCanvas();
    updateButtonStates();
}

function cancelDrag() {
    if (dragRect) {
        dragRect = null;
        startPoint = null;
        redrawCanvas();
    }
}

function normalizeRect(rect) {
    const x1 = Math.max(0, Math.min(rect.x1, rect.x2));
    const y1 = Math.max(0, Math.min(rect.y1, rect.y2));
    const x2 = Math.min(canvas.width, Math.max(rect.x1, rect.x2));
    const y2 = Math.min(canvas.height, Math.max(rect.y1, rect.y2));
    return { x1, y1, x2, y2, width: x2 - x1, height: y2 - y1 };
}

function redrawCanvas() {
    // 重绘原图
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(originalImage, 0, 0);

    // 绘制已确认的框选区域
    for (const rect of rects) {
        drawRect(rect);
    }

    // 绘制正在拖拽的预览框
    if (dragRect) {
        drawRect(dragRect);
    }

    // 同步重建掩码画布
    rebuildMask();
}

function drawRect(rect) {
    const n = normalizeRect(rect);
    ctx.fillStyle = 'rgba(255, 60, 60, 0.35)';
    ctx.fillRect(n.x1, n.y1, n.width, n.height);
    ctx.strokeStyle = 'rgba(255, 80, 80, 0.95)';
    ctx.lineWidth = 2;
    ctx.strokeRect(n.x1, n.y1, n.width, n.height);
}

function rebuildMask() {
    const maskCtx = maskCanvas.getContext('2d');
    maskCtx.fillStyle = 'black';
    maskCtx.fillRect(0, 0, maskCanvas.width, maskCanvas.height);

    maskCtx.fillStyle = 'white';
    for (const rect of rects) {
        const n = normalizeRect(rect);
        maskCtx.fillRect(n.x1, n.y1, n.width, n.height);
    }
}

function getCanvasCoordinates(e) {
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return [
        (e.clientX - rect.left) * scaleX,
        (e.clientY - rect.top) * scaleY
    ];
}

// ===== 批量去水印 =====
async function processBatch() {
    if (!originalImage) {
        alert('请先选择图片目录');
        return;
    }
    if (rects.length === 0) {
        alert('请先框选至少一个水印区域');
        return;
    }

    const processBtn = document.getElementById('processBtn');
    processBtn.disabled = true;
    processBtn.textContent = '批量处理中...';

    try {
        const maskBlob = await canvasToBlob(maskCanvas);
        const outputDir = inputDir + '/' + OUTPUT_SUBDIR;

        const formData = new FormData();
        formData.append('mask', maskBlob, 'mask.png');
        formData.append('input_dir', inputDir);
        formData.append('output_dir', outputDir);

        const response = await fetch('/api/batch', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();
        if (!response.ok) {
            throw new Error(data.detail || '批量处理失败');
        }

        document.getElementById('batchResultSection').style.display = 'block';
        document.getElementById('batchResultText').textContent =
            `成功 ${data.success}/${data.total} 张，已保存到 ${data.output_dir}`;

        const failedList = document.getElementById('batchFailedList');
        failedList.innerHTML = '';
        if (data.failed && data.failed.length > 0) {
            data.failed.forEach(item => {
                const li = document.createElement('li');
                li.textContent = `${item.file}：${item.error}`;
                failedList.appendChild(li);
            });
        }

        // 完成后自动开始结果轮播
        await startSlideshow(outputDir, data.success);
    } catch (error) {
        alert('批量处理失败：' + error.message);
    } finally {
        updateButtonStates();
        processBtn.textContent = '去水印';
    }
}

// ===== 结果轮播：左边原图，右边去水印结果，3秒切换 =====
async function startSlideshow(outputDir, count) {
    stopSlideshow();

    // 以输出目录的成功文件为准，原图按同名文件配对
    const resp = await fetch('/api/list-images?dir=' + encodeURIComponent(outputDir));
    const data = await resp.json();
    if (!resp.ok || !data.images || data.images.length === 0) return;

    const names = data.images;
    let idx = 0;

    document.getElementById('canvasPanel').style.display = 'none';
    document.getElementById('slideshow').style.display = 'block';

    function show() {
        const name = names[idx];
        document.getElementById('slideOriginal').src =
            '/api/image-file?dir=' + encodeURIComponent(inputDir) + '&name=' + encodeURIComponent(name);
        document.getElementById('slideCleaned').src =
            '/api/image-file?dir=' + encodeURIComponent(outputDir) + '&name=' + encodeURIComponent(name);
        document.getElementById('slideCounter').textContent = `第 ${idx + 1} / ${names.length} 张`;

        idx += 1;
        if (idx >= names.length) {
            document.getElementById('slideCounter').textContent =
                `完成，共 ${names.length} 张（可点击「框选」调整水印区域后重新处理）`;
            slideTimer = null;
            return;
        }
        slideTimer = setTimeout(show, 3000);
    }

    show();
}

function stopSlideshow() {
    if (slideTimer) {
        clearTimeout(slideTimer);
        slideTimer = null;
    }
    document.getElementById('slideshow').style.display = 'none';
}

function canvasToBlob(canvas) {
    return new Promise((resolve) => {
        canvas.toBlob(resolve, 'image/png');
    });
}
