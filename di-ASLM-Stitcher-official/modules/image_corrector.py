"""
图像暗区矫正模块 - 基于列方向背景校正

功能：
1. 计算图像质量量化指标（Roughness, MRD, ICV）
2. 执行列方向背景校正（去条纹）

输入输出：
- 输入: numpy数组 (单通道, uint8/uint16)
- 输出: 相同大小和数据类型的numpy数组

作者: 基于MATLAB代码转换
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple


@dataclass
class Metrics:
    """量化指标结构体"""
    ro_raw: float = 0.0          # 原始图像粗糙度
    ro_corr: float = 0.0         # 矫正后图像粗糙度
    ro_reduction: float = 0.0    # 粗糙度降低百分比
    
    icv_bot_raw: float = 0.0     # 原始图像底部ICV
    icv_bot_corr: float = 0.0    # 矫正后图像底部ICV
    icv_bot_gain: float = 0.0    # ICV提升百分比
    
    mrd_mean: float = 0.0        # 平均相对差异
    score: float = 0.0           # 综合评分


class ImageCorrector:
    """
    图像暗区矫正类
    
    使用方法:
        corrector = ImageCorrector(bg_per_side=5000)
        corrected = corrector.correct_image(img, img)  # 单图模式
        
        # 或批量处理
        corrector.compute_correction_factor(reference_img)
        corrected1 = corrector.apply_correction(img1)
        corrected2 = corrector.apply_correction(img2)
    """
    
    EPSILON = 1e-6
    
    def __init__(self, bg_per_side: int = 5000, 
                 top_offset: int = 0, 
                 bottom_offset: int = 0,
                 black_threshold: int = 0):
        """
        初始化矫正器
        
        Args:
            bg_per_side: 背景区域行数（从顶部和底部各取该行数）
            top_offset: 顶部偏移量（跳过顶部荧光信号区域）
            bottom_offset: 底部偏移量（跳过底部荧光信号区域）
            black_threshold: 黑色边缘阈值（像素值<=此值视为黑色边缘，默认0）
        """
        if bg_per_side <= 0:
            raise ValueError("bg_per_side must be positive")
        if top_offset < 0:
            raise ValueError("top_offset must be non-negative")
        if bottom_offset < 0:
            raise ValueError("bottom_offset must be non-negative")
        
        self.bg_per_side = bg_per_side
        self.top_offset = top_offset
        self.bottom_offset = bottom_offset
        self.black_threshold = black_threshold
        self.correction_factor: Optional[np.ndarray] = None
        self._content_bbox: Optional[Tuple[int, int, int, int]] = None
    
    def _validate_image(self, img: np.ndarray, name: str = "image") -> None:
        """验证图像有效性"""
        if img is None or img.size == 0:
            raise ValueError(f"{name} is empty")
        if img.ndim != 2:
            raise ValueError(f"{name} must be 2D (single channel), got {img.ndim}D")
        if img.dtype not in (np.uint8, np.uint16, np.float32, np.float64):
            raise ValueError(f"{name} must be uint8, uint16, float32 or float64, got {img.dtype}")
    
    def _percentile_normalize(self, img: np.ndarray, high_percent: float = 99.0) -> np.ndarray:
        """对图像进行百分位归一化，限制高值以减少极端值影响"""
        img_f = img.astype(np.float64)
        p_high = np.percentile(img_f, high_percent)
        img_f = np.clip(img_f, 0, p_high)
        return img_f

    def _detect_content_bbox(self, img: np.ndarray) -> Tuple[int, int, int, int]:
        """
        检测图像中非黑色内容的边界框
        
        Args:
            img: 输入图像
            
        Returns:
            (row_start, row_end, col_start, col_end) 非黑色区域的边界
        """
        h, w = img.shape
        threshold = self.black_threshold
        
        row_mask = np.any(img > threshold, axis=1)
        col_mask = np.any(img > threshold, axis=0)
        
        if not np.any(row_mask):
            # 整张图都是黑的，返回完整范围
            return (0, h, 0, w)
        
        row_indices = np.where(row_mask)[0]
        col_indices = np.where(col_mask)[0]
        
        return (int(row_indices[0]), int(row_indices[-1] + 1),
                int(col_indices[0]), int(col_indices[-1] + 1))
    
    def _get_max_value(self, dtype: np.dtype) -> float:
        """获取数据类型的最大值"""
        if dtype == np.uint8:
            return 255.0
        elif dtype == np.uint16:
            return 65535.0
        elif dtype in (np.float32, np.float64):
            return 1.0
        else:
            raise ValueError(f"Unsupported dtype: {dtype}")
    
    def _normalize(self, img: np.ndarray) -> np.ndarray:
        """归一化图像到 [0, 1]"""
        max_val = self._get_max_value(img.dtype)
        return img.astype(np.float64) / max_val
    
    def _denormalize(self, img_norm: np.ndarray, target_dtype: np.dtype) -> np.ndarray:
        """反归一化图像到目标类型"""
        max_val = self._get_max_value(target_dtype)
        result = np.clip(img_norm * max_val + 0.5, 0, max_val)
        return result.astype(target_dtype)
    
    def calculate_roughness(self, img: np.ndarray) -> float:
        """
        计算图像粗糙度（水平方向梯度的平均绝对值）
        
        Args:
            img: 输入图像
            
        Returns:
            粗糙度值
        """
        self._validate_image(img, "img")
        img_norm = self._normalize(img)
        
        # 计算水平差分
        diff = np.diff(img_norm, axis=1)
        
        # 计算绝对值的平均
        return np.mean(np.abs(diff))
    
    def calculate_mrd(self, img_raw: np.ndarray, img_corr: np.ndarray) -> float:
        """
        计算平均相对差异 (Mean Relative Difference)
        
        Args:
            img_raw: 原始图像
            img_corr: 矫正后图像
            
        Returns:
            MRD值
        """
        self._validate_image(img_raw, "img_raw")
        self._validate_image(img_corr, "img_corr")
        
        if img_raw.shape != img_corr.shape:
            raise ValueError("Image sizes must match for MRD calculation")
        
        raw_norm = self._normalize(img_raw)
        corr_norm = self._normalize(img_corr)
        
        # MRD = mean(abs(I1 - I0) / (I0 + eps))
        # 使用与原始像素值等效的 epsilon (MATLAB 中 eps=1e-6 是相对原始值)
        max_val = self._get_max_value(img_raw.dtype)
        eps_scaled = self.EPSILON / max_val  # 归一化后的等效 epsilon
        diff = np.abs(corr_norm - raw_norm)
        denominator = raw_norm + eps_scaled
        mrd_map = diff / denominator
        
        return np.mean(mrd_map)
    
    def calculate_icv(self, img: np.ndarray, roi_rows: Optional[int] = None) -> float:
        """
        计算图像变异系数 (Inverse Coefficient of Variation)
        
        Args:
            img: 输入图像
            roi_rows: 底部ROI行数（默认使用bg_per_side）
            
        Returns:
            ICV值 (mean/std)
        """
        self._validate_image(img, "img")
        img_norm = self._normalize(img)
        
        h, w = img_norm.shape
        
        if roi_rows is None:
            roi_rows = self.bg_per_side
        roi_rows = min(roi_rows, h)
        
        # 底部ROI
        roi_start = max(0, h - roi_rows)
        roi = img_norm[roi_start:h, :]
        
        mean_val = np.mean(roi)
        std_val = np.std(roi)
        
        if std_val < self.EPSILON:
            return 0.0
        
        return mean_val / std_val
    
    def calculate_metrics(self, img_raw: np.ndarray, 
                         img_corrected: np.ndarray) -> Metrics:
        """
        计算图像质量量化指标
        
        Args:
            img_raw: 原始图像
            img_corrected: 矫正后图像
            
        Returns:
            Metrics对象，包含各项指标
        """
        self._validate_image(img_raw, "img_raw")
        self._validate_image(img_corrected, "img_corrected")
        
        if img_raw.shape != img_corrected.shape:
            raise ValueError("Image sizes must match")
        
        metrics = Metrics()
        
        # 计算Roughness
        metrics.ro_raw = self.calculate_roughness(img_raw)
        metrics.ro_corr = self.calculate_roughness(img_corrected)
        if metrics.ro_raw > self.EPSILON:
            metrics.ro_reduction = 100.0 * (1.0 - metrics.ro_corr / metrics.ro_raw)
        
        # 计算MRD
        metrics.mrd_mean = self.calculate_mrd(img_raw, img_corrected)
        
        # 计算ICV
        roi_rows = min(self.bg_per_side, img_raw.shape[0])
        metrics.icv_bot_raw = self.calculate_icv(img_raw, roi_rows)
        metrics.icv_bot_corr = self.calculate_icv(img_corrected, roi_rows)
        if metrics.icv_bot_raw > self.EPSILON:
            metrics.icv_bot_gain = 100.0 * (metrics.icv_bot_corr / metrics.icv_bot_raw - 1.0)
        
        # 综合评分
        metrics.score = metrics.ro_reduction + 0.5 * metrics.icv_bot_gain
        
        return metrics
    
    def compute_correction_factor(self, reference_img: np.ndarray) -> np.ndarray:
        """
        从参考图像计算列校正因子
        
        Args:
            reference_img: 参考图像（从其顶部+底部背景区域计算校正因子）
            
        Returns:
            校正因子数组 (1D, 长度为图像宽度)
        """
        self._validate_image(reference_img, "reference_img")
        
        # 检测并记录黑色边缘，裁剪到内容区域
        self._content_bbox = self._detect_content_bbox(reference_img)
        r0, r1, c0, c1 = self._content_bbox
        ref_cropped = reference_img[r0:r1, c0:c1]

        # 计算校正矩阵之前做百分比归一化
        
        h, w = ref_cropped.shape
        max_val = self._get_max_value(reference_img.dtype)
        
        # 计算背景区域范围
        available_height = h - self.top_offset - self.bottom_offset
        if available_height <= 0:
            raise ValueError("Image height too small for given offsets")
        
        bg_rows = min(self.bg_per_side, available_height // 2)
        
        # 累加每列的值 (col_sum 用 float64 保证求和精度, region 用 float32 节省内存)
        col_sum = np.zeros(w, dtype=np.float64)
        total_bg_rows = 0
        
        # 顶部区域
        if bg_rows > 0:
            top_start = self.top_offset
            top_end = self.top_offset + bg_rows
            top_region = ref_cropped[top_start:top_end, :].astype(np.float32) / max_val
            col_sum += np.sum(top_region, axis=0, dtype=np.float64)
            del top_region
            total_bg_rows += bg_rows
        
        # 底部区域
        if bg_rows > 0 and available_height > bg_rows:
            bottom_start = h - self.bottom_offset - bg_rows
            bottom_end = h - self.bottom_offset
            bottom_region = ref_cropped[bottom_start:bottom_end, :].astype(np.float32) / max_val
            col_sum += np.sum(bottom_region, axis=0, dtype=np.float64)
            del bottom_region
            total_bg_rows += bg_rows
        
        if total_bg_rows == 0:
            raise RuntimeError("No background rows available")
        
        # 计算每列平均值
        col_mean = col_sum / total_bg_rows
        
        # 计算全局平均值
        global_mean = np.mean(col_mean)
        
        # 计算校正因子（列平均值 / 全局平均值）
        self.correction_factor = col_mean / (global_mean + self.EPSILON)
        self.correction_factor = np.maximum(self.correction_factor, self.EPSILON)
        
        return self.correction_factor
    
    def apply_correction(self, img: np.ndarray) -> np.ndarray:
        """
        使用已计算的校正因子矫正图像
        
        Args:
            img: 待矫正图像
            
        Returns:
            矫正后图像（与输入类型和大小一致，黑色边缘保留）
        """
        if self.correction_factor is None:
            raise RuntimeError("Correction factor not computed. Call compute_correction_factor() first.")
        
        self._validate_image(img, "img")
        
        original_shape = img.shape
        original_dtype = img.dtype
        
        # 裁剪黑色边缘区域
        if self._content_bbox is not None:
            r0, r1, c0, c1 = self._content_bbox
            content = img[r0:r1, c0:c1]
        else:
            content = img

        # 百分比归一化并应用校正因子
        
        
        h, w = content.shape
        
        if w != len(self.correction_factor):
            raise ValueError(f"Content width ({w}) must match correction factor width ({len(self.correction_factor)})")
        
        max_val = self._get_max_value(original_dtype)
        
        # 整数类型用 float32 节省内存 (uint16 仅 65536 级, float32 精度足够)
        work_dtype = np.float32 if original_dtype in (np.uint8, np.uint16) else np.float64
        factor_row = self.correction_factor.astype(work_dtype)[np.newaxis, :]
        
        # 归一化 → 校正 → clip  (就地操作减少临时数组)
        img_norm = content.astype(work_dtype)
        img_norm /= work_dtype(max_val)
        img_norm /= factor_row
        np.clip(img_norm, 0.0, 1.0, out=img_norm)
        
        # 转回原始类型
        if original_dtype in (np.float32, np.float64):
            corrected_content = img_norm.astype(original_dtype)
        else:
            img_norm *= work_dtype(max_val)
            np.round(img_norm, out=img_norm)
            corrected_content = img_norm.astype(original_dtype)
        
        # 恢复到原始大小（黑色边缘保持为0）
        if self._content_bbox is not None and \
           (r0 > 0 or r1 < original_shape[0] or c0 > 0 or c1 < original_shape[1]):
            result = np.zeros(original_shape, dtype=original_dtype)
            result[r0:r1, c0:c1] = corrected_content
            return result
        return corrected_content
    
    def correct_image(self, img_to_correct: np.ndarray, 
                     reference_img: np.ndarray) -> np.ndarray:
        """
        矫正图像（使用reference_img计算校正因子，应用到img_to_correct）
        
        Args:
            img_to_correct: 待矫正图像
            reference_img: 参考图像（用于计算校正因子）
            
        Returns:
            矫正后图像（与img_to_correct类型和大小一致）
        """
        self._validate_image(img_to_correct, "img_to_correct")
        self._validate_image(reference_img, "reference_img")
        
        if img_to_correct.shape[1] != reference_img.shape[1]:
            raise ValueError(f"Image widths must match. img_to_correct: {img_to_correct.shape[1]}, "
                           f"reference_img: {reference_img.shape[1]}")
        
        # 计算校正因子
        self.compute_correction_factor(reference_img)
        
        # 应用校正
        return self.apply_correction(img_to_correct)


def correct_stripe(img: np.ndarray, 
                   bg_per_side: int = 5000,
                   top_offset: int = 0,
                   bottom_offset: int = 0,
                   black_threshold: int = 0) -> np.ndarray:
    """
    快捷函数：去条纹处理
    
    使用图像自身计算校正因子并应用
    
    Args:
        img: 输入numpy数组 (2D, uint8/uint16/float)
        bg_per_side: 背景区域行数
        top_offset: 顶部偏移（跳过荧光信号区域）
        bottom_offset: 底部偏移（跳过荧光信号区域）
        
    Returns:
        去条纹后的numpy数组（与输入大小和类型一致）
        
    Example:
        >>> import numpy as np
        >>> from image_corrector import correct_stripe
        >>> img = np.random.randint(0, 65535, (38000, 81024), dtype=np.uint16)
        >>> corrected = correct_stripe(img, bg_per_side=5000)
        >>> print(corrected.shape, corrected.dtype)
        (38000, 81024) uint16
    """
    corrector = ImageCorrector(bg_per_side, top_offset, bottom_offset, black_threshold)
    return corrector.correct_image(img, img)


def correct_stripe_with_reference(img: np.ndarray,
                                  reference: np.ndarray,
                                  bg_per_side: int = 5000,
                                  top_offset: int = 0,
                                  bottom_offset: int = 0,
                                  black_threshold: int = 0) -> np.ndarray:
    """
    快捷函数：使用参考图像去条纹
    
    Args:
        img: 待矫正的numpy数组
        reference: 参考图像（用于计算校正因子）
        bg_per_side: 背景区域行数
        top_offset: 顶部偏移
        bottom_offset: 底部偏移
        black_threshold: 黑色边缘阈值
        
    Returns:
        去条纹后的numpy数组（与输入img大小和类型一致，黑色边缘保留）
    """
    corrector = ImageCorrector(bg_per_side, top_offset, bottom_offset, black_threshold)
    return corrector.correct_image(img, reference)


# 测试代码
if __name__ == "__main__":
    # 创建测试图像
    print("Creating test image...")
    h, w = 10000, 20000
    
    # 模拟条纹（每列有不同的偏置）
    col_bias = np.linspace(0.8, 1.2, w)
    base_img = np.random.randint(1000, 60000, (h, w), dtype=np.uint16)
    striped_img = (base_img * col_bias[np.newaxis, :]).astype(np.uint16)
    
    print(f"Input shape: {striped_img.shape}, dtype: {striped_img.dtype}")
    
    # 去条纹
    print("Correcting stripes...")
    corrector = ImageCorrector(bg_per_side=2000)
    corrected = corrector.correct_image(striped_img, striped_img)
    
    print(f"Output shape: {corrected.shape}, dtype: {corrected.dtype}")
    
    # 计算指标
    metrics = corrector.calculate_metrics(striped_img, corrected)
    print(f"\nMetrics:")
    print(f"  Roughness reduction: {metrics.ro_reduction:.2f}%")
    print(f"  ICV gain: {metrics.icv_bot_gain:.2f}%")
    print(f"  MRD: {metrics.mrd_mean:.6f}")
    print(f"  Score: {metrics.score:.2f}")
    
    # 验证输出
    assert corrected.shape == striped_img.shape, "Shape mismatch!"
    assert corrected.dtype == striped_img.dtype, "Dtype mismatch!"
    print("\n✓ All checks passed!")
