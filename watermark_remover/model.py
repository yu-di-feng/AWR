import os
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter
import numpy as np
from typing import Optional
import requests
from tqdm import tqdm


class LaMaModel:
    """LaMa模型单例类，直接加载TorchScript格式模型，完全绕过HuggingFace"""
    _instance: Optional["LaMaModel"] = None
    _model: Optional[torch.jit.ScriptModule] = None

    @staticmethod
    def _select_device() -> str:
        """按优先级选择设备：CUDA > MPS(Apple Silicon) > CPU"""
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    # 模型下载地址（GitHub官方发布，永久可用）
    MODEL_URL = "https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"
    # 本地缓存路径
    CACHE_DIR = os.path.join(os.path.expanduser("~"), ".cache", "torch", "hub", "checkpoints")
    MODEL_FILENAME = "big-lama.pt"

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_model()
        return cls._instance

    def _download_model(self):
        """从GitHub下载模型文件，带进度条"""
        os.makedirs(self.CACHE_DIR, exist_ok=True)
        model_path = os.path.join(self.CACHE_DIR, self.MODEL_FILENAME)

        if os.path.exists(model_path):
            print(f"模型已存在于本地缓存：{model_path}")
            return model_path

        print(f"正在从GitHub下载LaMa模型（约196MB）...")
        tmp_path = model_path + ".part"
        try:
            response = requests.get(self.MODEL_URL, stream=True, timeout=(10, 60))
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0))

            with open(tmp_path, "wb") as f, tqdm(
                    desc="下载进度",
                    total=total_size,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
            ) as bar:
                for data in response.iter_content(chunk_size=64 * 1024):
                    size = f.write(data)
                    bar.update(size)

            # 下载完整后才落入正式缓存路径，避免残缺文件污染缓存
            os.replace(tmp_path, model_path)
        except Exception as e:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise RuntimeError(
                f"模型下载失败：{e}\n"
                f"可手动下载 {self.MODEL_URL} 并保存到 {model_path}"
            )

        print(f"模型下载完成，已保存到：{model_path}")
        return model_path

    def _load_model(self):
        """加载TorchScript格式的LaMa模型"""
        self._device = self._select_device()
        print(f"正在加载LaMa模型到 {self._device}...")

        # 下载或获取本地模型路径
        model_path = self._download_model()

        # 加载模型
        self._model = torch.jit.load(model_path, map_location=self._device)
        self._model.eval()

        print("模型加载完成！")

    def inpaint(self, image: Image.Image, mask: Image.Image) -> Image.Image:
        """
        执行图像修复
        :param image: 原始图片（RGB）
        :param mask: 掩码图片（L模式，白色为需要修复的区域）
        :return: 修复后的图片
        """
        if self._model is None:
            raise RuntimeError("模型未加载")

        # 掩码与图片尺寸不一致时对齐，避免张量错配
        if mask.size != image.size:
            mask = mask.resize(image.size, Image.Resampling.NEAREST)

        # 保存原始尺寸与原图（用于掩码外像素合成）
        original_size = image.size
        original_image = image

        img_arr = np.array(image)
        mask_arr = np.array(mask)

        # 反射填充：给模型提供边界上下文，消除贴边掩码的边角伪影；
        # 掩码用零填充（填充区域不参与修复）
        PAD = 32
        img_arr = np.pad(img_arr, ((PAD, PAD), (PAD, PAD), (0, 0)), mode="reflect")
        mask_arr = np.pad(mask_arr, ((PAD, PAD), (PAD, PAD)), mode="constant")

        # LaMa要求尺寸为8的倍数：右/下侧反射补齐，避免整图缩放的画质损失
        h, w = mask_arr.shape
        rh = (8 - h % 8) % 8
        rw = (8 - w % 8) % 8
        if rh:
            img_arr = np.pad(img_arr, ((0, rh), (0, 0), (0, 0)), mode="reflect")
            mask_arr = np.pad(mask_arr, ((0, rh), (0, 0)), mode="constant")
        if rw:
            img_arr = np.pad(img_arr, ((0, 0), (0, rw), (0, 0)), mode="reflect")
            mask_arr = np.pad(mask_arr, ((0, 0), (0, rw)), mode="constant")

        # 转换为张量
        img_tensor = torch.from_numpy(img_arr).permute(2, 0, 1).float() / 255.0
        mask_tensor = torch.from_numpy(mask_arr).float() / 255.0
        mask_tensor = mask_tensor.unsqueeze(0)

        # 扩展批次维度
        img_tensor = img_tensor.unsqueeze(0).to(self._device)
        mask_tensor = mask_tensor.unsqueeze(0).to(self._device)

        # 执行推理
        with torch.no_grad():
            result = self._model(img_tensor, mask_tensor)

        # 后处理
        result = torch.clamp(result, 0, 1)
        result = result.squeeze(0).permute(1, 2, 0).cpu().numpy()
        result = (result * 255).astype(np.uint8)

        # 裁掉填充，恢复原始尺寸
        result_image = Image.fromarray(result[PAD:PAD + original_size[1], PAD:PAD + original_size[0]])

        # 模型输出往往比原图更平滑：轻度锐化修复区域，恢复微纹理
        result_image = result_image.filter(ImageFilter.UnsharpMask(radius=2, percent=45, threshold=2))

        # 羽化融合：掩码外严格保留原图像素，避免修复引入的全局色调偏移
        alpha = mask.filter(ImageFilter.GaussianBlur(2))
        alpha = np.array(alpha).astype(np.float32) / 255.0
        alpha = alpha[..., np.newaxis]

        final = np.array(result_image).astype(np.float32) * alpha \
            + np.array(original_image).astype(np.float32) * (1.0 - alpha)

        # 纹理移植：模型输出比原图平滑，从掩码相邻区域复制真实高频纹理
        # （颗粒、雨丝、雾气纹理等）叠加到修复区，消除"过于平滑"的模糊感
        orig_arr = np.array(original_image).astype(np.float32)
        ys, xs = np.where(alpha[..., 0] > 0.05)
        if len(ys) > 0:
            by1, by2 = int(ys.min()), int(ys.max()) + 1
            bx1, bx2 = int(xs.min()), int(xs.max()) + 1
            bh, bw = by2 - by1, bx2 - bx1
            H, W = orig_arr.shape[:2]

            # 优先从掩码正下方取纹理，其次上方、右侧、左侧
            src_box = None
            if by2 + bh <= H:
                src_box = (bx1, by2, bx2, by2 + bh)
            elif by1 - bh >= 0:
                src_box = (bx1, by1 - bh, bx2, by1)
            elif bx2 + bw <= W:
                src_box = (bx2, by1, bx2 + bw, by2)
            elif bx1 - bw >= 0:
                src_box = (bx1 - bw, by1, bx1, by2)

            if src_box:
                sx1, sy1, sx2, sy2 = src_box
                src = original_image.crop((sx1, sy1, sx2, sy2))
                hp_src = np.array(src).astype(np.float32) \
                    - np.array(src.filter(ImageFilter.GaussianBlur(2))).astype(np.float32)
                hp_src = hp_src[::-1]  # 翻转，降低与源区域的重复感
                final[by1:by2, bx1:bx2] += hp_src * alpha[by1:by2, bx1:bx2]

        return Image.fromarray(np.clip(final, 0, 255).astype(np.uint8))