import cv2
import numpy as np
from PIL import Image
import os
from typing import Optional, Tuple
from .model import LaMaModel


class WatermarkRemover:
    def __init__(self):
        self.model = LaMaModel()

    def _refine_mask_to_content(self, img: Image.Image, mask: Image.Image) -> Image.Image:
        """
        在涂抹/框选范围内把掩码收紧到实际白色水印笔画上：
        1. 按涂抹区块逐块收紧——每块用自己的亮度自适应阈值（P95-25，最低170），
           多处水印亮度不同时互不干扰，都不会被全局阈值滤掉
        2. 块内所有白色笔画均保留（用户已手工定位，无需再做孤立亮斑过滤）
        3. 某块收紧结果占比异常（<2% 或 >80%）时视为非白色水印，
           该块原样保留涂抹掩码，保证深色/半透明水印仍按原逻辑处理
        """
        rgb = np.array(img)
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        region = (np.array(mask) > 0).astype(np.uint8)
        if not np.any(region):
            return mask

        kernel31 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))
        # 涂抹块之间用较大闭运算合并（同一水印的多笔涂抹归为一块），
        # 不同水印的涂抹块保持独立，各自取阈值
        blobs, blob_ids = cv2.connectedComponents(
            cv2.morphologyEx(region * 255, cv2.MORPH_CLOSE,
                             cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))),
            connectivity=8)

        allowed = cv2.dilate(region * 255, kernel31)
        refined_total = np.zeros_like(region)
        for b in range(1, blobs):
            blob = (blob_ids == b).astype(np.uint8) & region
            area = int(blob.sum())
            if area == 0:
                continue

            vals = gray[blob > 0]
            thr = max(170, int(np.percentile(vals, 95)) - 25)
            bright = ((gray >= thr) & (blob > 0)).astype(np.uint8) * 255
            bright = cv2.morphologyEx(
                bright, cv2.MORPH_CLOSE,
                cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

            if not np.any(bright):
                refined_total |= blob
                continue
            ratio = (bright > 0).sum() / area
            if ratio < 0.02 or ratio > 0.8:
                # 非白色水印：该块保留涂抹原样
                refined_total |= blob
                continue

            # 外扩覆盖字形边缘、抗锯齿晕圈和深色描边（黑边最宽约15px），
            # 但不越出涂抹范围太远
            refined = cv2.bitwise_and(cv2.dilate(bright, kernel31), allowed)
            refined_total |= (refined > 0).astype(np.uint8)

        if not np.any(refined_total):
            return mask
        return Image.fromarray(refined_total * 255)

    def _dilate_mask(self, mask: Image.Image, px: int = 14) -> Image.Image:
        """
        整理涂抹掩码，确保笔触覆盖范围内的水印被完整遮盖：
        1. 闭运算填充笔触间的小空隙
        2. 每个连通区域按轮廓实心填充——填实字形/笔触内部的空洞，
           避免水印残留导致模型"顺着残留重建"，同时不扩散成大矩形
           （大矩形会迫使模型合成整片区域，产生灰白雾状伪影）
        3. 向外扩展 px 像素，覆盖水印抗锯齿边缘
        """
        arr = np.array(mask)

        # 闭运算：填充笔触之间的空隙
        close_px = 21
        kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * close_px + 1, 2 * close_px + 1))
        arr = cv2.morphologyEx(arr, cv2.MORPH_CLOSE, kernel_close)

        # 逐连通域按外轮廓实心填充（保留原始形状，仅填补内部孔洞）
        binary = (arr > 0).astype(np.uint8)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        solid = np.zeros(arr.shape, dtype=np.uint8)
        cv2.drawContours(solid, contours, -1, 255, -1)

        # 外扩边缘
        if px > 0:
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * px + 1, 2 * px + 1))
            solid = cv2.dilate(solid, kernel)

        return Image.fromarray(solid)

    def remove_watermark(
            self,
            input_path: str,
            output_path: str,
            mask_path: Optional[str] = None,
            roi: Optional[Tuple[int, int, int, int]] = None,
            auto_detect_white: bool = False,
            white_threshold: int = 220
    ) -> None:
        """
        去除图片水印
        :param input_path: 输入图片路径
        :param output_path: 输出图片路径
        :param mask_path: 掩码图片路径（黑白图，白色为水印）
        :param roi: 手动框选的区域 (x, y, w, h)
        :param auto_detect_white: 是否自动检测白色水印
        :param white_threshold: 白色水印检测阈值（0-255）
        """
        # 读取图片
        img = Image.open(input_path).convert("RGB")

        # 确保输出目录存在
        out_dir = os.path.dirname(os.path.abspath(output_path))
        os.makedirs(out_dir, exist_ok=True)

        # 生成掩码
        if mask_path is not None:
            mask = Image.open(mask_path).convert("L")
        elif roi is not None:
            mask = self._create_mask_from_roi(img.size, roi)
        elif auto_detect_white:
            mask = self._detect_white_watermark(input_path, white_threshold)
        else:
            raise ValueError("必须提供mask_path、roi或启用auto_detect_white")

        # 手刷/框选的掩码往往比水印本身宽：在涂抹范围内收紧到实际白色笔画，
        # 避免大面积空洞迫使模型合成整片区域产生雾状伪影
        if mask_path is not None or roi is not None:
            mask = self._refine_mask_to_content(img, mask)

        # 统一外扩掩码，覆盖水印抗锯齿边缘
        mask = self._dilate_mask(mask)

        # 执行修复
        result = self.model.inpaint(img, mask)

        # 保存结果
        result.save(output_path, quality=95)
        print(f"处理完成：{output_path}")

    def _create_mask_from_roi(self, size: Tuple[int, int], roi: Tuple[int, int, int, int]) -> Image.Image:
        """从ROI区域创建掩码"""
        width, height = size
        x, y, w, h = roi

        mask = np.zeros((height, width), dtype=np.uint8)
        mask[y:y + h, x:x + w] = 255

        # 膨胀掩码，覆盖水印边缘
        kernel = np.ones((3, 3), np.uint8)
        mask = cv2.dilate(mask, kernel, iterations=1)

        return Image.fromarray(mask)

    def _detect_white_watermark(self, image_path: str, threshold: int) -> Image.Image:
        """
        自动检测白色水印（文字）：
        1. 高阈值提取白色核心，避免把偏灰的天空/雾气误检为水印
        2. 小亮斑（雨滴高光、噪点）只有邻近大笔画部件时才保留，
           孤立的亮斑直接丢弃
        3. 闭运算合并断裂笔画，外扩覆盖字形边缘和阴影圈
        """
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"无法读取图片文件：{image_path}")
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        _, bw = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
        bw = cv2.morphologyEx(
            bw, cv2.MORPH_CLOSE,
            cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))

        n, labels, stats, _ = cv2.connectedComponentsWithStats(bw, connectivity=8)
        if n <= 1:
            raise ValueError("未检测到白色水印，请降低阈值或改用手动掩码")

        # 亮斑按邻域聚簇：成簇（多个部件或总笔画量大）的是文字水印，
        # 孤立单个小亮斑（雨滴高光、噪点）丢弃。
        # 直接以笔画为基本单位聚类，多处水印相距再远也各自成簇、互不影响
        cluster_num, cluster_map = cv2.connectedComponents(
            cv2.dilate(bw, np.ones((121, 121), np.uint8)), connectivity=8)
        comp_area = {i: stats[i, 4] for i in range(1, n)}
        comp_cluster = {}
        for i in range(1, n):
            x, y, w, h = stats[i, 0], stats[i, 1], stats[i, 2], stats[i, 3]
            sub = labels[y:y + h, x:x + w] == i
            ys, xs = np.where(sub)
            comp_cluster[i] = cluster_map[y + ys[0], x + xs[0]]
        cluster_stats = {}
        for i, c in comp_cluster.items():
            total, cnt = cluster_stats.get(c, (0, 0))
            cluster_stats[c] = (total + comp_area[i], cnt + 1)

        comps = [i for i in range(1, n)
                 if cluster_stats[comp_cluster[i]][0] >= 1500
                 or cluster_stats[comp_cluster[i]][1] >= 2]
        if not comps:
            raise ValueError("未检测到白色水印，请降低阈值或改用手动掩码")

        mask = (np.isin(labels, comps) * 255).astype(np.uint8)
        # 外扩覆盖抗锯齿边缘和阴影圈（后续 _dilate_mask 还会统一整理）
        mask = cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21)))

        return Image.fromarray(mask)

    def batch_remove(
            self,
            input_dir: str,
            output_dir: str,
            mask_path: str,
            extensions: list = ["jpg", "jpeg", "png", "webp", "bmp"]
    ) -> dict:
        """
        批量去除固定位置水印
        :param input_dir: 输入文件夹
        :param output_dir: 输出文件夹
        :param mask_path: 统一的掩码图片路径（白色为水印区域）
        :return: 处理统计 {"total", "success", "failed"}
        """
        from tqdm import tqdm

        if not os.path.isdir(input_dir):
            raise ValueError(f"输入目录不存在：{input_dir}")

        os.makedirs(output_dir, exist_ok=True)

        # 获取所有图片文件
        image_files = []
        for ext in extensions:
            image_files.extend([f for f in os.listdir(input_dir) if f.lower().endswith(f".{ext}")])

        if not image_files:
            print("未找到任何图片文件")
            return {"total": 0, "success": 0, "failed": []}

        print(f"找到 {len(image_files)} 张图片，开始批量处理...")

        # 加载掩码
        mask = Image.open(mask_path).convert("L")

        success = 0
        failed = []
        for filename in tqdm(image_files):
            input_path = os.path.join(input_dir, filename)
            output_path = os.path.join(output_dir, filename)

            try:
                img = Image.open(input_path).convert("RGB")
                # 掩码自适应图片尺寸，保证固定位置水印对齐
                if mask.size != img.size:
                    current_mask = mask.resize(img.size, Image.Resampling.NEAREST)
                else:
                    current_mask = mask
                current_mask = self._refine_mask_to_content(img, current_mask)
                current_mask = self._dilate_mask(current_mask)
                result = self.model.inpaint(img, current_mask)
                result.save(output_path, quality=95)
                success += 1
            except Exception as e:
                failed.append({"file": filename, "error": str(e)})
                print(f"处理失败 {filename}: {str(e)}")

        print(f"批量处理完成：成功 {success}/{len(image_files)}，失败 {len(failed)}")
        return {"total": len(image_files), "success": success, "failed": failed}