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

        # 纹理还原：LaMa 填充比原图平滑，呈现"磨砂感"——
        # 既缺细颗粒，也缺波纹等中频结构。
        # 优先从掩码正下/上方的同宽度条带取样（同水深、波形同为横向），
        # 按64px块随机翻转+随机取样+振幅匹配拼缀中频纹理；
        # 找不到合适条带时退化为纯随机颗粒
        final = self._restore_texture(final, original_image, alpha)

        return Image.fromarray(np.clip(final, 0, 255).astype(np.uint8))

    def _ring_std_map(self, orig: np.ndarray, mask_bin: np.ndarray,
                      blur_radius: int = 2, clip: float = 10.0) -> Optional[np.ndarray]:
        """
        掩码周边环带（外扩45px减外扩25px，避开掩码边缘的模糊渗色）
        的真实噪声强度图，按64px分块统计（原图减高斯模糊blur_radius的
        残差std，覆盖率≥15%即可），无覆盖块由相邻块扩散补齐。
        blur_radius=2 测细颗粒强度；blur_radius=6 测含波纹的中频强度。
        """
        import cv2

        blur = np.array(Image.fromarray(orig.astype(np.uint8))
                        .filter(ImageFilter.GaussianBlur(blur_radius))).astype(np.float32)
        hp = orig - blur

        outer = cv2.dilate(mask_bin, np.ones((45, 45), np.uint8))
        inner = cv2.dilate(mask_bin, np.ones((25, 25), np.uint8))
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
                if sub.sum() < 0.15 * sub.size:
                    continue
                s = max(float(hp[y0:y0 + block, x0:x0 + block, c][sub].std())
                        for c in range(3))
                std_grid[gy, gx] = min(s, clip)
                covered[gy, gx] = 1

        if not covered.any():
            return None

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

        return cv2.resize(std_grid, (W, H), interpolation=cv2.INTER_NEAREST)

    def _restore_texture(self, final: np.ndarray,
                         original_image: Image.Image,
                         alpha: np.ndarray) -> np.ndarray:
        """
        消除填充区的"磨砂感"（LaMa 输出偏平滑，缺局部对比和颗粒）。
        从周边拷贝纹理的方案（块拼缀/行重采样）在海面高光密布的场景下
        会产生克隆重复、幽灵雨滴或块状接缝，故弃用；
        改为无拷贝的两步：
        1. 中频对比增强：放大 LaMa 自身渲染出的柔和起伏（局部对比），
          不引入任何外部内容
        2. 细颗粒：按环带真实噪声强度（分块自适应）叠加白噪声
        """
        import cv2

        orig = np.array(original_image).astype(np.float32)
        H, W = orig.shape[:2]
        mask_bin = (alpha[..., 0] > 0.02).astype(np.uint8) * 255
        std_fine = self._ring_std_map(orig, mask_bin, blur_radius=2, clip=10.0)
        if std_fine is None:
            return final

        # 中频对比增强：在加颗粒之前做，避免放大颗粒
        fill_blur = cv2.GaussianBlur(final, (0, 0), 14)
        final = final + (final - fill_blur) * 0.9 * alpha

        # 细颗粒：按环带真实噪声强度（半径2残差）匹配
        strength = np.clip(std_fine * 0.85, 0.3, 10.0)[..., np.newaxis]
        rng = np.random.default_rng()
        noise = rng.standard_normal((H, W, 3), dtype=np.float32) * strength
        return final + noise * alpha