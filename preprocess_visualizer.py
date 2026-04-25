import os
import numpy as np
from typing import Dict, Tuple, Optional, Any
from pathlib import Path
from datetime import datetime
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.gridspec import GridSpec

import config


# ============================================================================
# matplotlib设置 - 使用非GUI后端，完全避免阻塞
# ============================================================================
import matplotlib
matplotlib.use('Agg')  # 强制使用非GUI后端，完全避免阻塞


class ImagePreprocessor:
    """
    图像预处理器 - 完整的图像预处理流程
    
    功能：
    1. 原始图像加载
    2. 等比缩放（保持宽高比）
    3. 中心裁剪
    4. 数据增强
    5. 归一化/标准化
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = config.IMAGE_SIZE,
        preprocess_function: str = 'mobilenet'
    ):
        """
        初始化图像预处理器
        
        Args:
            target_size: 目标尺寸 (height, width)
            preprocess_function: 预处理函数类型 ('mobilenet' 或 'resnet')
        """
        self.target_size = target_size
        self.preprocess_function = preprocess_function
        
        # 加载预处理函数
        if preprocess_function == 'mobilenet':
            from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
            self.preprocess_input = preprocess_input
        elif preprocess_function == 'resnet':
            from tensorflow.keras.applications.resnet50 import preprocess_input
            self.preprocess_input = preprocess_input
        else:
            raise ValueError(f"Unknown preprocess function: {preprocess_function}")
    
    def load_image(self, image_path: str) -> Dict[str, Any]:
        """
        加载原始图像
        
        Args:
            image_path: 图像路径
            
        Returns:
            包含原始图像信息的字典
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # 打开图像
        img = Image.open(image_path).convert('RGB')
        
        # 获取图像信息
        width, height = img.size
        mode = img.mode
        
        # 转换为 numpy 数组
        img_array = np.array(img)
        
        # 计算像素值统计
        pixel_stats = {
            'min': int(np.min(img_array)),
            'max': int(np.max(img_array)),
            'mean': float(np.mean(img_array)),
            'std': float(np.std(img_array)),
            'median': int(np.median(img_array))
        }
        
        # 计算像素值分布（用于直方图）
        hist_r, _ = np.histogram(img_array[:, :, 0], bins=256, range=(0, 256))
        hist_g, _ = np.histogram(img_array[:, :, 1], bins=256, range=(0, 256))
        hist_b, _ = np.histogram(img_array[:, :, 2], bins=256, range=(0, 256))
        
        return {
            'step': 'original',
            'step_name': '原始图像',
            'description': '加载原始RGB图像，保持原始尺寸和像素值范围 (0-255)',
            'image': img,
            'image_array': img_array,
            'width': width,
            'height': height,
            'mode': mode,
            'pixel_stats': pixel_stats,
            'histogram': {
                'r': hist_r,
                'g': hist_g,
                'b': hist_b
            }
        }
    
    def resize_with_aspect_ratio(
        self,
        img_data: Dict[str, Any],
        interpolation: str = 'lanczos'
    ) -> Dict[str, Any]:
        """
        等比缩放图像（保持宽高比）
        
        逻辑：
        1. 计算目标宽高比
        2. 计算缩放比例，使短边等于目标尺寸
        3. 计算缩放后的尺寸
        4. 计算裁剪区域（用于后续中心裁剪）
        
        Args:
            img_data: 原始图像数据
            interpolation: 插值方法 ('lanczos', 'bilinear', 'nearest')
            
        Returns:
            包含缩放后图像信息的字典
        """
        original_img = img_data['image']
        original_width = img_data['width']
        original_height = img_data['height']
        
        target_height, target_width = self.target_size
        
        # 计算宽高比
        original_aspect = original_width / original_height
        target_aspect = target_width / target_height
        
        # 计算缩放比例和缩放后的尺寸
        # 策略：保持短边等于目标尺寸，长边等比缩放
        if original_aspect > target_aspect:
            # 原图更宽，以高度为基准缩放
            scale_factor = target_height / original_height
            new_height = target_height
            new_width = int(original_width * scale_factor)
        else:
            # 原图更高，以宽度为基准缩放
            scale_factor = target_width / original_width
            new_width = target_width
            new_height = int(original_height * scale_factor)
        
        # 映射插值方法
        interpolation_map = {
            'lanczos': Image.Resampling.LANCZOS,
            'bilinear': Image.Resampling.BILINEAR,
            'nearest': Image.Resampling.NEAREST
        }
        resample_method = interpolation_map.get(interpolation, Image.Resampling.LANCZOS)
        
        # 执行缩放
        resized_img = original_img.resize((new_width, new_height), resample=resample_method)
        
        # 计算中心裁剪区域（用于后续步骤）
        crop_left = (new_width - target_width) // 2
        crop_top = (new_height - target_height) // 2
        crop_right = crop_left + target_width
        crop_bottom = crop_top + target_height
        
        # 转换为 numpy 数组
        img_array = np.array(resized_img)
        
        # 计算像素值统计
        pixel_stats = {
            'min': int(np.min(img_array)),
            'max': int(np.max(img_array)),
            'mean': float(np.mean(img_array)),
            'std': float(np.std(img_array)),
            'median': int(np.median(img_array))
        }
        
        # 计算像素值分布
        hist_r, _ = np.histogram(img_array[:, :, 0], bins=256, range=(0, 256))
        hist_g, _ = np.histogram(img_array[:, :, 1], bins=256, range=(0, 256))
        hist_b, _ = np.histogram(img_array[:, :, 2], bins=256, range=(0, 256))
        
        return {
            'step': 'resize',
            'step_name': '等比缩放',
            'description': f'保持宽高比缩放，使用 {interpolation} 插值\n'
                          f'原始尺寸: {original_width}x{original_height} → 缩放后: {new_width}x{new_height}\n'
                          f'缩放比例: {scale_factor:.4f}',
            'image': resized_img,
            'image_array': img_array,
            'width': new_width,
            'height': new_height,
            'original_width': original_width,
            'original_height': original_height,
            'scale_factor': scale_factor,
            'interpolation': interpolation,
            'crop_region': {
                'left': crop_left,
                'top': crop_top,
                'right': crop_right,
                'bottom': crop_bottom,
                'width': target_width,
                'height': target_height
            },
            'pixel_stats': pixel_stats,
            'histogram': {
                'r': hist_r,
                'g': hist_g,
                'b': hist_b
            }
        }
    
    def center_crop(self, img_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        中心裁剪图像到目标尺寸
        
        Args:
            img_data: 缩放后的图像数据（包含 crop_region）
            
        Returns:
            包含裁剪后图像信息的字典
        """
        resized_img = img_data['image']
        crop_region = img_data['crop_region']
        
        # 执行中心裁剪
        cropped_img = resized_img.crop((
            crop_region['left'],
            crop_region['top'],
            crop_region['right'],
            crop_region['bottom']
        ))
        
        # 转换为 numpy 数组
        img_array = np.array(cropped_img)
        
        # 计算像素值统计
        pixel_stats = {
            'min': int(np.min(img_array)),
            'max': int(np.max(img_array)),
            'mean': float(np.mean(img_array)),
            'std': float(np.std(img_array)),
            'median': int(np.median(img_array))
        }
        
        # 计算像素值分布
        hist_r, _ = np.histogram(img_array[:, :, 0], bins=256, range=(0, 256))
        hist_g, _ = np.histogram(img_array[:, :, 1], bins=256, range=(0, 256))
        hist_b, _ = np.histogram(img_array[:, :, 2], bins=256, range=(0, 256))
        
        return {
            'step': 'crop',
            'step_name': '中心裁剪',
            'description': f'从缩放后的图像中心裁剪到目标尺寸 {self.target_size[0]}x{self.target_size[1]}\n'
                          f'裁剪区域: 左={crop_region["left"]}, 上={crop_region["top"]}, '
                          f'右={crop_region["right"]}, 下={crop_region["bottom"]}',
            'image': cropped_img,
            'image_array': img_array,
            'width': self.target_size[1],
            'height': self.target_size[0],
            'original_resized_width': img_data['width'],
            'original_resized_height': img_data['height'],
            'crop_region': crop_region,
            'pixel_stats': pixel_stats,
            'histogram': {
                'r': hist_r,
                'g': hist_g,
                'b': hist_b
            }
        }
    
    def apply_augmentation(
        self,
        img_data: Dict[str, Any],
        augmentation_params: Dict[str, Any] = None
    ) -> Dict[str, Any]:
        """
        应用数据增强
        
        Args:
            img_data: 裁剪后的图像数据
            augmentation_params: 数据增强参数（使用 config.AUGMENTATION_PARAMS）
            
        Returns:
            包含增强后图像信息的字典
        """
        from tensorflow.keras.preprocessing.image import ImageDataGenerator
        
        if augmentation_params is None:
            augmentation_params = config.AUGMENTATION_PARAMS.copy()
        
        # 创建数据增强生成器
        datagen = ImageDataGenerator(**augmentation_params)
        
        # 转换为 batch 格式 (1, height, width, 3)
        img_array = img_data['image_array']
        img_batch = np.expand_dims(img_array, axis=0)
        
        # 应用数据增强
        # 使用 flow 来生成增强后的图像
        augmented_batch = next(datagen.flow(img_batch, batch_size=1, shuffle=False))
        
        # 转换回 PIL 图像（注意：数据增强后像素值仍然是 0-255）
        augmented_array = augmented_batch[0].astype(np.uint8)
        augmented_img = Image.fromarray(augmented_array)
        
        # 计算像素值统计
        pixel_stats = {
            'min': int(np.min(augmented_array)),
            'max': int(np.max(augmented_array)),
            'mean': float(np.mean(augmented_array)),
            'std': float(np.std(augmented_array)),
            'median': int(np.median(augmented_array))
        }
        
        # 计算像素值分布
        hist_r, _ = np.histogram(augmented_array[:, :, 0], bins=256, range=(0, 256))
        hist_g, _ = np.histogram(augmented_array[:, :, 1], bins=256, range=(0, 256))
        hist_b, _ = np.histogram(augmented_array[:, :, 2], bins=256, range=(0, 256))
        
        # 格式化增强参数说明
        params_desc = []
        for key, value in augmentation_params.items():
            params_desc.append(f"{key}: {value}")
        
        return {
            'step': 'augmentation',
            'step_name': '数据增强',
            'description': '应用随机数据增强，包括旋转、平移、缩放、翻转等\n'
                          '增强参数:\n' + '\n'.join(f'  {p}' for p in params_desc),
            'image': augmented_img,
            'image_array': augmented_array,
            'width': self.target_size[1],
            'height': self.target_size[0],
            'augmentation_params': augmentation_params,
            'pixel_stats': pixel_stats,
            'histogram': {
                'r': hist_r,
                'g': hist_g,
                'b': hist_b
            }
        }
    
    def normalize(self, img_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        应用归一化/标准化（使用模型专用的预处理函数）
        
        对于 MobileNetV2：
        - 将像素值从 [0, 255] 缩放到 [-1, 1]
        - 公式：x = (x / 127.5) - 1
        
        对于 ResNet50：
        - 减去 ImageNet 均值
        - 公式：x = x - [103.939, 116.779, 123.68]
        - 通道顺序：BGR
        
        Args:
            img_data: 图像数据（裁剪后或增强后）
            
        Returns:
            包含归一化后图像信息的字典
        """
        # 转换为 batch 格式
        img_array = img_data['image_array']
        img_batch = np.expand_dims(img_array, axis=0)
        
        # 应用预处理
        normalized_batch = self.preprocess_input(img_batch)
        
        # 获取归一化后的数组
        normalized_array = normalized_batch[0]
        
        # 计算像素值统计（归一化后）
        pixel_stats = {
            'min': float(np.min(normalized_array)),
            'max': float(np.max(normalized_array)),
            'mean': float(np.mean(normalized_array)),
            'std': float(np.std(normalized_array)),
            'median': float(np.median(normalized_array))
        }
        
        # 计算像素值分布（归一化后的范围）
        # 对于 MobileNetV2，范围是 [-1, 1]
        # 对于 ResNet，范围可能不同
        if self.preprocess_function == 'mobilenet':
            hist_range = (-1, 1)
            bins = 200
        else:
            # ResNet 使用的范围较宽
            hist_range = (np.min(normalized_array), np.max(normalized_array))
            bins = 200
        
        hist_r, _ = np.histogram(normalized_array[:, :, 0], bins=bins, range=hist_range)
        hist_g, _ = np.histogram(normalized_array[:, :, 1], bins=bins, range=hist_range)
        hist_b, _ = np.histogram(normalized_array[:, :, 2], bins=bins, range=hist_range)
        
        # 生成模型输入张量
        model_input_tensor = normalized_batch
        
        # 预处理说明
        if self.preprocess_function == 'mobilenet':
            preprocess_desc = (
                'MobileNetV2 预处理:\n'
                '  1. 将像素值从 [0, 255] 缩放到 [0, 1]\n'
                '  2. 中心化到 [-1, 1]: x = (x / 127.5) - 1\n'
                '  最终像素值范围: [-1, 1]'
            )
        else:
            preprocess_desc = (
                'ResNet50 预处理:\n'
                '  1. 转换为 BGR 通道顺序\n'
                '  2. 减去 ImageNet 均值: [103.939, 116.779, 123.68]\n'
                '  最终像素值范围: 以 0 为中心'
            )
        
        return {
            'step': 'normalize',
            'step_name': '归一化/标准化',
            'description': preprocess_desc,
            'image': None,  # 归一化后无法直接显示为图像
            'image_array': normalized_array,
            'model_input_tensor': model_input_tensor,
            'width': self.target_size[1],
            'height': self.target_size[0],
            'preprocess_function': self.preprocess_function,
            'pixel_stats': pixel_stats,
            'histogram': {
                'r': hist_r,
                'g': hist_g,
                'b': hist_b,
                'range': hist_range,
                'bins': bins
            }
        }
    
    def process_full_pipeline(
        self,
        image_path: str,
        apply_augmentation: bool = False
    ) -> Dict[str, Dict[str, Any]]:
        """
        执行完整的预处理流程
        
        Args:
            image_path: 图像路径
            apply_augmentation: 是否应用数据增强
            
        Returns:
            包含所有步骤数据的字典
        """
        steps = {}
        
        # Step 1: 原始图像
        original = self.load_image(image_path)
        steps['original'] = original
        
        # Step 2: 等比缩放
        resized = self.resize_with_aspect_ratio(original)
        steps['resize'] = resized
        
        # Step 3: 中心裁剪
        cropped = self.center_crop(resized)
        steps['crop'] = cropped
        
        # Step 4: 数据增强（可选）
        if apply_augmentation:
            augmented = self.apply_augmentation(cropped)
            steps['augmentation'] = augmented
            # 归一化使用增强后的数据
            normalize_input = augmented
        else:
            normalize_input = cropped
        
        # Step 5: 归一化/标准化
        normalized = self.normalize(normalize_input)
        steps['normalize'] = normalized
        
        return steps


class PreprocessVisualizer:
    """
    预处理可视化器 - 可视化完整的预处理流程
    
    功能：
    1. 可视化各步骤的图像
    2. 在原图上标注缩放区域与裁剪框
    3. 显示像素值分布变化
    4. 生成模型输入张量的可视化
    """
    
    def __init__(
        self,
        target_size: Tuple[int, int] = config.IMAGE_SIZE,
        preprocess_function: str = 'mobilenet'
    ):
        """
        初始化预处理可视化器
        
        Args:
            target_size: 目标尺寸
            preprocess_function: 预处理函数类型
        """
        self.preprocessor = ImagePreprocessor(
            target_size=target_size,
            preprocess_function=preprocess_function
        )
        self.target_size = target_size
        self.preprocess_function = preprocess_function
    
    def visualize_pipeline(
        self,
        image_path: str,
        apply_augmentation: bool = False,
        save_path: str = None
    ) -> str:
        """
        可视化完整的预处理流程
        
        Args:
            image_path: 图像路径
            apply_augmentation: 是否应用数据增强
            save_path: 保存路径（如果未指定，自动生成）
            
        Returns:
            保存的图像路径
        """
        # 执行完整预处理流程
        steps = self.preprocessor.process_full_pipeline(
            image_path=image_path,
            apply_augmentation=apply_augmentation
        )
        
        # 确定要显示的步骤
        step_order = ['original', 'resize', 'crop']
        if apply_augmentation:
            step_order.append('augmentation')
        step_order.append('normalize')
        
        # 创建大图
        n_cols = 3  # 每行列数
        n_rows = (len(step_order) + n_cols - 1) // n_cols
        
        # 增加行数以容纳标注图和直方图
        total_rows = n_rows + 2  # 增加2行：标注图 + 直方图对比
        
        fig = plt.figure(figsize=(18, 6 * total_rows))
        gs = GridSpec(total_rows, n_cols, figure=fig, hspace=0.3, wspace=0.2)
        
        # 绘制各步骤的图像
        for i, step_name in enumerate(step_order):
            row = i // n_cols
            col = i % n_cols
            step_data = steps[step_name]
            
            ax = fig.add_subplot(gs[row, col])
            
            if step_name == 'normalize':
                # 归一化后的图像需要特殊处理
                # 重新缩放到 [0, 1] 以显示
                img_array = step_data['image_array']
                # 对于 MobileNetV2，从 [-1, 1] 缩放到 [0, 1]
                if self.preprocess_function == 'mobilenet':
                    display_array = (img_array + 1) / 2
                else:
                    # 对于其他预处理，使用 min-max 缩放
                    display_array = (img_array - np.min(img_array)) / (np.max(img_array) - np.min(img_array) + 1e-8)
                
                ax.imshow(np.clip(display_array, 0, 1))
            else:
                # 其他步骤直接显示图像
                ax.imshow(step_data['image'])
            
            # 添加标题和信息
            ax.set_title(
                f'{step_data["step_name"]}\n'
                f'{step_data["width"]}x{step_data["height"]}',
                fontsize=12,
                fontweight='bold'
            )
            ax.axis('off')
            
            # 添加像素值统计信息
            stats = step_data['pixel_stats']
            stats_text = (
                f'Pixel Stats:\n'
                f'Min: {stats["min"]:.2f}\n'
                f'Max: {stats["max"]:.2f}\n'
                f'Mean: {stats["mean"]:.2f}\n'
                f'Std: {stats["std"]:.2f}'
            )
            
            ax.text(
                0.02, 0.02, stats_text,
                transform=ax.transAxes,
                fontsize=9,
                verticalalignment='bottom',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8)
            )
        
        # 绘制标注图（在原图上标注缩放区域与裁剪框）
        ax_annotated = fig.add_subplot(gs[n_rows, :])
        self._draw_annotated_original(ax_annotated, steps)
        
        # 绘制像素值分布对比
        ax_hist = fig.add_subplot(gs[n_rows + 1, :])
        self._draw_histogram_comparison(ax_hist, steps)
        
        # 添加主标题
        fig.suptitle(
            f'Image Preprocessing Pipeline Visualization\n'
            f'Target Size: {self.target_size[0]}x{self.target_size[1]}, '
            f'Preprocess: {self.preprocess_function}',
            fontsize=16,
            fontweight='bold',
            y=0.99
        )
        
        # 保存图像
        if save_path is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(
                config.MODEL_DIR,
                f'preprocess_viz_{timestamp}.png'
            )
        
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        
        print(f"\n📊 Preprocessing visualization saved to: {save_path}")
        print("   (No window will pop up - using non-GUI backend)")
        
        return save_path
    
    def _draw_annotated_original(
        self,
        ax: plt.Axes,
        steps: Dict[str, Dict[str, Any]]
    ):
        """
        在原图上标注缩放区域与裁剪框
        
        Args:
            ax: matplotlib Axes
            steps: 预处理步骤数据
        """
        original = steps['original']
        resized = steps['resize']
        cropped = steps['crop']
        
        # 显示原始图像
        ax.imshow(original['image'])
        ax.set_title(
            'Original Image with Annotations\n'
            f'Blue: Target Aspect Ratio (Scaled Region), '
            f'Red: Center Crop Region (After Scaling)',
            fontsize=12,
            fontweight='bold'
        )
        
        original_width = original['width']
        original_height = original['height']
        target_height, target_width = self.target_size
        
        # 计算目标宽高比矩形（在原图上绘制）
        # 这个矩形表示保持目标宽高比的区域
        original_aspect = original_width / original_height
        target_aspect = target_width / target_height
        
        if original_aspect > target_aspect:
            # 原图更宽，以高度为基准
            rect_height = original_height
            rect_width = int(original_height * target_aspect)
            rect_left = (original_width - rect_width) // 2
            rect_top = 0
        else:
            # 原图更高，以宽度为基准
            rect_width = original_width
            rect_height = int(original_width / target_aspect)
            rect_top = (original_height - rect_height) // 2
            rect_left = 0
        
        # 绘制目标宽高比矩形（蓝色虚线）
        rect_aspect = patches.Rectangle(
            (rect_left, rect_top), rect_width, rect_height,
            linewidth=3, edgecolor='blue', facecolor='none',
            linestyle='--', alpha=0.8
        )
        ax.add_patch(rect_aspect)
        
        # 添加标注
        ax.text(
            rect_left + 10, rect_top + 10,
            f'Target Aspect Ratio\n{target_width}:{target_height}',
            color='blue', fontsize=10, fontweight='bold',
            bbox=dict(facecolor='white', alpha=0.7)
        )
        
        # 计算并绘制中心裁剪区域（在缩放宽高比后的区域内）
        # 这表示最终会被保留的区域
        # 在原图上按比例计算
        scale_x = rect_width / target_width
        scale_y = rect_height / target_height
        
        # 实际裁剪是在缩放后进行的，这里显示的是概念性的裁剪区域
        # 实际上，等比缩放后整个蓝色矩形都会被保留，只是缩放了
        # 然后中心裁剪会从缩放后的图像中心裁剪
        
        # 添加信息文本
        info_text = (
            f'Original Size: {original_width}x{original_height}\n'
            f'Target Size: {target_width}x{target_height}\n'
            f'Original Aspect Ratio: {original_aspect:.3f}\n'
            f'Target Aspect Ratio: {target_aspect:.3f}\n'
            f'Scale Factor: {resized["scale_factor"]:.4f}\n'
            f'After Resize: {resized["width"]}x{resized["height"]}\n'
            f'After Crop: {cropped["width"]}x{cropped["height"]}'
        )
        
        ax.text(
            0.02, 0.98, info_text,
            transform=ax.transAxes,
            fontsize=10,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.9)
        )
        
        ax.axis('on')
        ax.set_xlabel('Pixels')
        ax.set_ylabel('Pixels')
    
    def _draw_histogram_comparison(
        self,
        ax: plt.Axes,
        steps: Dict[str, Dict[str, Any]]
    ):
        """
        绘制像素值分布对比
        
        Args:
            ax: matplotlib Axes
            steps: 预处理步骤数据
        """
        # 选择要对比的步骤
        compare_steps = ['original', 'crop', 'normalize']
        colors = ['blue', 'green', 'red']
        
        ax.set_title(
            'Pixel Value Distribution Comparison\n'
            'Blue: Original, Green: After Crop, Red: After Normalization',
            fontsize=12,
            fontweight='bold'
        )
        
        # 绘制直方图
        # 对于原始和裁剪后的数据，使用 0-255 范围
        # 对于归一化后的数据，使用相应的范围
        
        # 先绘制原始和裁剪后的直方图（0-255范围）
        ax1 = ax
        ax1.set_xlabel('Pixel Value')
        ax1.set_ylabel('Frequency')
        
        for i, step_name in enumerate(compare_steps[:2]):  # original, crop
            step_data = steps[step_name]
            hist = step_data['histogram']
            
            # 绘制绿色通道作为代表
            bin_edges = np.linspace(0, 256, 257)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            
            ax1.plot(
                bin_centers, hist['g'],
                color=colors[i],
                alpha=0.7,
                linewidth=2,
                label=f'{step_name} (Green Channel)'
            )
        
        ax1.set_xlim(0, 255)
        ax1.legend(loc='upper left')
        ax1.grid(True, alpha=0.3)
        
        # 创建第二个 y 轴用于归一化后的数据
        ax2 = ax1.twinx()
        
        normalize_data = steps['normalize']
        norm_hist = normalize_data['histogram']
        norm_range = norm_hist['range']
        
        # 计算归一化后的 bin 中心
        norm_bins = norm_hist['bins']
        norm_bin_edges = np.linspace(norm_range[0], norm_range[1], norm_bins + 1)
        norm_bin_centers = (norm_bin_edges[:-1] + norm_bin_edges[1:]) / 2
        
        # 绘制归一化后的直方图
        ax2.plot(
            # 需要映射到 0-255 范围以便显示
            np.interp(
                norm_bin_centers,
                [norm_range[0], norm_range[1]],
                [0, 255]
            ),
            norm_hist['g'],
            color=colors[2],
            alpha=0.7,
            linewidth=2,
            label=f'normalize (Green Channel)\nRange: [{norm_range[0]:.2f}, {norm_range[1]:.2f}]'
        )
        
        ax2.set_ylabel('Frequency (Normalized)', color=colors[2])
        ax2.tick_params(axis='y', labelcolor=colors[2])
        ax2.legend(loc='upper right')
        
        # 添加说明文本
        if self.preprocess_function == 'mobilenet':
            norm_desc = (
                'Normalization (MobileNetV2):\n'
                'x = (x / 127.5) - 1\n'
                'Range: [-1, 1]'
            )
        else:
            norm_desc = (
                'Normalization (ResNet):\n'
                'Subtract ImageNet mean\n'
                'Centered around 0'
            )
        
        ax1.text(
            0.02, 0.98, norm_desc,
            transform=ax1.transAxes,
            fontsize=9,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9)
        )


# ========== 便捷函数 ==========

def visualize_preprocessing(
    image_path: str,
    target_size: Tuple[int, int] = config.IMAGE_SIZE,
    preprocess_function: str = 'mobilenet',
    apply_augmentation: bool = False,
    save_path: str = None
) -> str:
    """
    便捷函数：可视化图像预处理流程
    
    Args:
        image_path: 图像路径
        target_size: 目标尺寸
        preprocess_function: 预处理函数类型 ('mobilenet' 或 'resnet')
        apply_augmentation: 是否应用数据增强
        save_path: 保存路径
        
    Returns:
        保存的图像路径
    """
    visualizer = PreprocessVisualizer(
        target_size=target_size,
        preprocess_function=preprocess_function
    )
    
    return visualizer.visualize_pipeline(
        image_path=image_path,
        apply_augmentation=apply_augmentation,
        save_path=save_path
    )
