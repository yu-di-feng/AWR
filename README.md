
```markdown
# AWR - AI Watermark Remover 🚀

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/pytorch-2.0+-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/pe1ace/ai-watermark-remover.svg)](https://github.com/pe1ace/ai-watermark-remover/stargazers)

**AWR（AI Watermark Remover）** 是一个**生产级、开箱即用**的AI图片去水印工具，基于LaMa深度学习模型，提供**Web界面、命令行、Python API**三种使用方式。**完全绕过HuggingFace**，直接从GitHub下载模型，解决国内用户无法访问HuggingFace的痛点。

## ⚠️ 重要法律声明
**本工具仅可用于处理您自己拥有版权或已获得明确授权的图片**。未经许可去除他人版权图片的水印并用于商业用途或二次分发，可能违反《著作权法》及相关国际公约，需承担相应的法律责任。

## ✨ 核心特性
- 🎯 **效果出色**：使用LaMa深度学习模型，修复效果自然，几乎无痕迹
- 🌐 **国内友好**：完全绕过HuggingFace，模型直接从GitHub下载
- 🖥️ **多种接口**：Web界面、命令行、Python API全覆盖
- 📦 **批量处理**：框选一次水印位置，自动批量清除整个目录的固定位置水印，结果保存到 `WM-free` 子目录
- 🔍 **纹理移植**：修复区域自动移植相邻区域的真实纹理（颗粒、雨丝、雾气），消除"过于平滑"的模糊感
- 🧩 **智能掩码**：框选区域自动闭运算填空隙、外扩边缘，保证水印完整覆盖无残留
- ⚡ **GPU加速**：自动选择 CUDA / MPS（Apple Silicon）/ CPU，Mac 上免配置直接 GPU 加速
- 🌙 **暗黑界面**：现代暗黑风格 Web UI，鼠标框选多区域、撤销、结果自动轮播对比
- 🔒 **隐私安全**：所有处理都在本地完成，图片不会上传到任何服务器

## 🚀 快速开始

### 安装

```bash
# 1. 克隆仓库
git clone https://github.com/pe1ace/ai-watermark-remover.git
cd ai-watermark-remover

# 2. 创建虚拟环境（推荐）
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 3. 安装依赖（清华镜像）
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 4. 安装本工具
pip install -e . -i https://pypi.tuna.tsinghua.edu.cn/simple
```

**国内 pip 镜像**（任选其一替换上面的 `-i` 参数）：

| 镜像源 | 地址 |
|--------|------|
| 清华 TUNA | `https://pypi.tuna.tsinghua.edu.cn/simple` |
| 阿里云 | `https://mirrors.aliyun.com/pypi/simple/` |
| 腾讯云 | `https://mirrors.cloud.tencent.com/pypi/simple/` |
| 中科大 | `https://pypi.mirrors.ustc.edu.cn/simple/` |

> 💡 也可以设为默认镜像，之后无需每次加 `-i`：
> ```bash
> pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
> ```

**模型下载**：首次运行会自动从 GitHub 下载 LaMa 模型（约 196MB）到 `~/.cache/torch/hub/checkpoints/big-lama.pt`。如果 GitHub 访问慢或失败，可手动下载该文件放入上述目录（用代理/镜像站均可），程序检测到文件存在会直接使用。

### 跨平台与 GPU 支持

| 系统 | GPU 加速 | 说明 |
|------|----------|------|
| **Windows / Linux**（NVIDIA 显卡） | ✅ CUDA | 需安装 CUDA 版 torch：`pip install torch --index-url https://download.pytorch.org/whl/cu124` |
| **macOS**（Apple Silicon M1/M2/M3/M4） | ✅ MPS | 无需任何配置，自动加速 |
| Intel 老 Mac / 无独显机器 | ⬜ CPU | 自动回退，功能完整仅速度较慢 |

程序启动时自动检测设备（优先级 CUDA > MPS > CPU），无需手动配置。

**Web 界面的「选择图片目录」按钮**在三大系统上均可用：macOS（osascript）、Windows（PowerShell）、Linux（zenity，需安装 `zenity` 包）。

### 使用Web界面（推荐）
```bash
watermark-remover web --port 8080
```
然后打开浏览器访问 `http://localhost:8080`

**Web 界面操作流程**（按右侧边栏按钮自上而下）：

1. **选择图片目录** — 弹出系统原生目录选择框，选中后自动取出目录中一张样例图显示在左侧画布
2. **框选 / 取消框选** — 在样例图上用鼠标拖拽框选水印区域，可框选多个；框选区域自动外扩覆盖水印边缘
3. **去水印** — 批量处理目录中全部图片，结果自动保存到 `图片目录/WM-free/` 子目录
4. **刷新** — 重置流程重新开始

批量完成后自动开始**结果轮播**：左边原图（带水印）、右边去水印后的图，每 3 秒切换下一对。

图片显示会自适应窗口：小图按原始尺寸完整展开，大图自动等比缩放到窗口内完整显示。

### 使用命令行
```bash
# 单张图片处理（使用掩码）
watermark-remover single input.jpg output.jpg --mask mask.png

# 单张图片处理（自动检测白色水印）
watermark-remover single input.jpg output.jpg --auto-white

# 批量处理固定位置水印
watermark-remover batch ./input_dir ./output_dir ./mask.png
```

### 使用Python API
```python
from watermark_remover import WatermarkRemover

# 初始化处理器
remover = WatermarkRemover()

# 单张图片处理
remover.remove_watermark("input.jpg", "output.jpg", mask_path="mask.png")

# 批量处理
remover.batch_remove("./input_dir", "./output_dir", "./mask.png")
```

## 🔬 修复质量优化
针对实际场景打磨的图像处理管线：

- **掩码外保留原图**：修复只影响框选区域，不引入全局色调偏移
- **反射填充**：掩码贴边时反射补充 32px 边界上下文，消除边角噪点伪影
- **智能掩码整理**：闭运算填充框选空隙 + 逐连通域外接矩形实心填充 + 外扩 25px，确保水印无残留、模型无"顺着残留重建"的机会
- **纹理移植**：从掩码相邻区域提取真实高频纹理（颗粒、雨丝、雾气）叠加到修复区，消除修复结果的"平滑感"
- **掩码自适应**：掩码自动适配每张图片尺寸，不同尺寸图片的水印位置精确对齐

## 🛠️ 技术栈
| 模块 | 技术选择 | 说明 |
|------|----------|------|
| 核心模型 | LaMa (Large Mask Inpainting) | 效果远超传统算法，开源且商业友好 |
| 深度学习框架 | PyTorch | 模型加载与推理 |
| 图像处理 | OpenCV + Pillow | 图像读写、预处理、掩码生成 |
| Web后端 | FastAPI | 高性能异步API，自动生成接口文档 |
| Web前端 | 原生HTML/CSS/JS | 轻量无依赖，无需额外构建工具 |
| 命令行 | Click | 优雅的命令行参数解析 |
| 进度显示 | tqdm | 批量处理进度条 |



## 📁 项目结构
```
ai-watermark-remover/
├── README.md               # 项目主文档
├── requirements.txt        # 依赖列表
├── setup.py                # 项目安装配置
├── .gitignore              # Git忽略文件
├── LICENSE                 # 许可证文件
├── watermark_remover/      # 核心代码包
│   ├── __init__.py
│   ├── model.py            # 模型加载与推理（TorchScript版本）
│   ├── processor.py        # 图像处理逻辑
│   ├── cli.py              # 命令行接口
│   └── api.py              # FastAPI接口
├── web/                    # Web前端文件
│   ├── index.html
│   ├── style.css
│   └── script.js
├── examples/               # 示例图片
│   ├── watermarked.jpg
│   └── mask.png
└── tests/                  # 测试用例
    └── test_processor.py
```

## 🤝 贡献
欢迎提交Issue和Pull Request！

1. Fork本仓库
2. 创建你的特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交你的修改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 打开一个Pull Request

## 📄 许可证
MIT License - 详情请见 [LICENSE](LICENSE) 文件
```

---

# 如何上传README到GitHub
## 第一步：修改个人信息
在上面的README中，把以下内容换成你自己的：
1. 第3行的GitHub仓库地址：`https://github.com/pe1ace/ai-watermark-remover`
2. 作者信息（如果需要的话）

## 第二步：添加示例图片（可选但推荐）
1. 找一张带水印的图片，命名为`watermarked.jpg`，放到`examples`文件夹
2. 用你的工具处理这张图片，得到`cleaned.jpg`，也放到`examples`文件夹
3. 这样别人打开你的GitHub就能直接看到效果了

## 第三步：提交并推送
在Git Bash终端（就是你之前用的那个MINGW64窗口），依次执行以下命令：

```bash
# 确保你在项目根目录
cd C:\Users\pe1ace\PyCharmMiscProject\ai-watermark-remover

# 添加所有修改
git add .

# 提交
git commit -m "添加完整的README文档和示例图片"

# 推送到GitHub（你已经配置了SSH，直接推送即可）
git push origin main
```

## 第四步：验证是否成功
打开你的GitHub仓库页面：https://github.com/pe1ace/ai-watermark-remover

刷新一下，你会看到页面底部已经显示出了完整的README文档，包括标题、徽章、特性、使用方法和效果展示。

---