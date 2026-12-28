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

        # 颗粒还原：LaMa 填充比原图平滑，呈现"磨砂感"。
        # 测量掩码周边环带的真实噪声强度（分块自适应，海面颗粒强、天空颗粒弱），
        # 生成无方向性的随机颗粒按强度加回填充区——
        # 只还原细颗粒，不复制方向性纹理，避免条纹伪影
        final = self._add_matched_grain(final, original_image, alpha)

        return Image.fromarray(np.clip(final, 0, 255).astype(np.uint8))

    def _add_matched_grain(self, final: np.ndarray,
                           original_image: Image.Image,
                           alpha: np.ndarray) -> np.ndarray:
        """
        按周边真实噪声水平给填充区叠加随机颗粒：
        1. 环带 = 掩码外扩41px 与 外扩15px 之差（紧邻填充区的真实背景）
        2. 按64px分块统计环带高频残差（原图减高斯模糊）的每通道标准差，
          无环带覆盖的块用最近覆盖块的距离变换补齐
        3. 生成与强度匹配的高斯颗粒，乘羽化 alpha 淡出边缘
        """
        import cv2

        orig = np.array(original_image).astype(np.float32)
        mask_bin = (alpha[..., 0] > 0.02).astype(np.uint8) * 255

        # 高频残差：原图减去模糊版本，剩余即颗粒/噪声
        blur = np.array(Image.fromarray(orig.astype(np.uint8))
                        .filter(ImageFilter.GaussianBlur(2))).astype(np.float32)
        hp = orig - blur

        # 环带
        outer = cv2.dilate(mask_bin, np.ones((41, 41), np.uint8))
        inner = cv2.dilate(mask_bin, np.ones((15, 15), np.uint8))
        ring = (outer > 0) & (inner == 0)

        H, W = hp.shape[:2]
        block = 64
        gh, gw = (H + block - 1) // block, (W + block - 1) // block
        std_grid = np.zeros((gh, gw), np.float32)
        covered = np.zeros((gh, gw), np.uint8)
        for gy in range(gh):
            for gx in range(gw):
                y0, x0 = gy * block, gx * block
                sub = ring[y0:y0 + block, x0:x0 + block]
                if sub.sum() < 0.3 * sub.size:
                    continue
                s = max(float(hp[y0:y0 + block, x0:x0 + block, c][sub].std())
                        for c in range(3))
                std_grid[gy, gx] = min(s, 10.0)
                covered[gy, gx] = 1

        if not covered.any():
            return final

        # 无覆盖块用相邻覆盖块的均值逐步扩散补齐
        if not covered.all():
            vals = np.where(covered > 0, std_grid, 0).astype(np.float32)
            known = covered.astype(bool)
            for _ in range(gh + gw):
                if known.all():
                    break
                cnt = cv2.blur(known.astype(np.float32), (3, 3))
                s = cv2.blur(vals, (3, 3))
                fill = (~known) & (cnt > 0)
                vals[fill] = s[fill] / cnt[fill]
                known |= fill
            std_grid = vals

        std_map = cv2.resize(std_grid, (W, H), interpolation=cv2.INTER_NEAREST)
        strength = np.clip(std_map * 0.85, 0.3, 10.0)[..., np.newaxis]

        rng = np.random.default_rng()
        noise = rng.standard_normal((H, W, 3), dtype=np.float32) * strength
        return final + noise * alpha