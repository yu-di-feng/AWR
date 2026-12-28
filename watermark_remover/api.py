from pathlib import Path
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, HTMLResponse
from starlette.background import BackgroundTask
import os
import platform
import subprocess
import tempfile
from PIL import Image
from .processor import WatermarkRemover

app = FastAPI(title="AWR - AI Watermark Remover API", version="1.0.0")

# Web 静态资源目录（相对本包定位，不依赖启动时的工作目录）
WEB_DIR = Path(__file__).resolve().parent.parent / "web"

# 挂载静态文件
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")

# 初始化处理器
remover = WatermarkRemover()


@app.get("/", response_class=HTMLResponse)
async def root():
    """返回Web界面"""
    return FileResponse(WEB_DIR / "index.html")


def _cleanup_temp(*paths):
    """删除存在的临时文件"""
    for p in paths:
        if p and os.path.exists(p):
            try:
                os.unlink(p)
            except OSError:
                pass


@app.post("/api/inpaint")
async def inpaint(
        image: UploadFile = File(...),
        mask: UploadFile = File(...)
):
    """
    图片修复API
    上传原始图片和掩码图片，返回修复后的图片
    """
    img_path = mask_path = output_path = None
    try:
        # 保存临时文件
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as img_tmp:
            img_tmp.write(await image.read())
            img_path = img_tmp.name

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as mask_tmp:
            mask_tmp.write(await mask.read())
            mask_path = mask_tmp.name

        fd, output_path = tempfile.mkstemp(suffix=".png")
        os.close(fd)

        # 执行修复
        remover.remove_watermark(img_path, output_path, mask_path)

        # 响应发送完毕后清理全部临时文件
        return FileResponse(output_path, media_type="image/png",
                            background=BackgroundTask(_cleanup_temp, img_path, mask_path, output_path))

    except Exception as e:
        _cleanup_temp(img_path, mask_path, output_path)
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/api/batch")
async def batch_inpaint(
        input_dir: str = Form(...),
        output_dir: str = Form(...),
        mask: UploadFile = File(...)
):
    """
    批量修复API
    上传固定位置水印的掩码图片，指定输入/输出目录，一次性处理目录中全部图片
    """
    if not os.path.isdir(input_dir):
        raise HTTPException(status_code=400, detail=f"输入目录不存在：{input_dir}")

    if os.path.abspath(input_dir) == os.path.abspath(output_dir):
        raise HTTPException(status_code=400, detail="输出目录不能与输入目录相同，否则会覆盖原图")

    # 保存掩码临时文件
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as mask_tmp:
        mask_tmp.write(await mask.read())
        mask_path = mask_tmp.name

    try:
        stats = remover.batch_remove(input_dir, output_dir, mask_path)
        return {"status": "ok", "output_dir": output_dir, **stats}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    finally:
        os.unlink(mask_path)


@app.get("/api/pick-dir")
def pick_dir():
    """
    弹出系统原生目录选择对话框，返回选中的绝对路径
    支持 macOS（osascript）、Windows（PowerShell）、Linux（zenity）
    用户取消时返回 path 为 null
    """
    system = platform.system()
    try:
        if system == "Darwin":
            result = subprocess.run(
                ["osascript", "-e",
                 'POSIX path of (choose folder with prompt "请选择目录")'],
                capture_output=True, text=True, timeout=300
            )
            if result.returncode != 0:
                return {"path": None, "message": "未选择目录"}
            return {"path": result.stdout.strip().rstrip("/")}

        if system == "Windows":
            script = (
                "Add-Type -AssemblyName System.Windows.Forms; "
                "$f = New-Object System.Windows.Forms.FolderBrowserDialog; "
                "$f.Description = '请选择图片目录'; "
                "if ($f.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) "
                "{ Write-Output $f.SelectedPath }"
            )
            result = subprocess.run(
                ["powershell", "-NoProfile", "-STA", "-Command", script],
                capture_output=True, text=True, timeout=300
            )
            path = result.stdout.strip()
            return {"path": path if path else None, "message": None if path else "未选择目录"}

        if system == "Linux":
            result = subprocess.run(
                ["zenity", "--file-selection", "--directory", "--title=请选择目录"],
                capture_output=True, text=True, timeout=300
            )
            path = result.stdout.strip()
            return {"path": path if path else None, "message": None if path else "未选择目录"}

        raise HTTPException(status_code=500, detail=f"暂不支持 {system} 系统的原生目录选择")
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="未找到系统目录选择组件，请手动输入路径")
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


IMAGE_EXTENSIONS = ["jpg", "jpeg", "png", "webp", "bmp"]


def _list_image_files(directory: str):
    """按文件名排序列出目录中的图片文件"""
    return sorted(
        f for f in os.listdir(directory)
        if f.lower().endswith(tuple(f".{ext}" for ext in IMAGE_EXTENSIONS))
    )


@app.get("/api/sample-image")
def sample_image(dir: str):
    """返回目录中的第一张图片，作为框选水印的样例"""
    if not os.path.isdir(dir):
        raise HTTPException(status_code=400, detail=f"目录不存在：{dir}")
    images = _list_image_files(dir)
    if not images:
        raise HTTPException(status_code=404, detail="目录中没有图片文件")
    path = os.path.join(dir, images[0])
    return FileResponse(path)


@app.get("/api/list-images")
def list_images(dir: str):
    """列出目录中的所有图片文件名"""
    if not os.path.isdir(dir):
        raise HTTPException(status_code=400, detail=f"目录不存在：{dir}")
    return {"images": _list_image_files(dir)}


@app.get("/api/image-file")
def image_file(dir: str, name: str):
    """返回目录中的指定图片文件"""
    if "/" in name or "\\" in name or ".." in name:
        raise HTTPException(status_code=400, detail="非法文件名")
    path = os.path.join(dir, name)
    if not os.path.isfile(path):
        raise HTTPException(status_code=404, detail=f"文件不存在：{name}")
    return FileResponse(path)


@app.get("/api/health")
async def health_check():
    """健康检查接口"""
    return {"status": "ok", "device": remover.model._device}