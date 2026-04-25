import os
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from pathlib import Path
from datetime import datetime

# ============================================================================
# matplotlib设置 - 使用非GUI后端，完全避免阻塞
# ============================================================================
# 重要：必须在导入pyplot之前设置后端
# 使用Agg后端（非GUI），这样plt.show()和plt.pause()都不会阻塞

import matplotlib
matplotlib.use('Agg')  # 强制使用非GUI后端，完全避免阻塞

# 现在可以安全导入pyplot和seaborn
import matplotlib.pyplot as plt
import seaborn as sns

import config
from data_loader import DataLoader
from model import DogBreedModel


class FeatureExtractor:
    """
    特征提取器 - 从模型中提取特征向量
    
    功能：
    1. 提取图像的特征向量（softmax之前的层）
    2. 计算特征向量之间的余弦相似度
    3. 找出最相似/最不相似的品种
    """
    
    def __init__(
        self,
        model_path: str = None,
        classes_file: str = None,
        image_size: Tuple[int, int] = config.IMAGE_SIZE
    ):
        """
        初始化特征提取器
        
        Args:
            model_path: 模型路径
            classes_file: 类别文件路径
            image_size: 图像尺寸
        """
        if model_path is None:
            model_path = config.BEST_MODEL_PATH
        
        if classes_file is None:
            classes_file = config.CLASSES_FILE
        
        self.image_size = image_size
        self.data_loader = DataLoader(image_size=image_size)
        
        # 加载模型和类别
        print(f"Loading model from: {model_path}")
        self.model = DogBreedModel.load_saved_model(model_path)
        
        print(f"Loading classes from: {classes_file}")
        self.classes = DataLoader.load_classes(classes_file)
        self.class_names = {v: k for k, v in self.classes.items()}
        self.num_classes = len(self.classes)
        print(f"Loaded {self.num_classes} classes")
        
        # 构建特征提取模型（去掉最后的softmax层）
        self.feature_model = self._build_feature_model()
        
    def _build_feature_model(self):
        """
        构建特征提取模型 - 去掉最后的softmax层
        
        Returns:
            只输出特征向量的模型
        """
        from tensorflow.keras.models import Model
        
        # 找到倒数第二层（softmax之前的Dense层）
        # 或者找到GlobalAveragePooling层
        layer_names = [layer.name for layer in self.model.layers]
        
        # 尝试找到合适的特征层
        feature_layer = None
        
        # 优先尝试找到最后的Dense层（除了softmax）
        for i, layer in enumerate(reversed(self.model.layers)):
            if layer.__class__.__name__ == 'Dense':
                # 检查是否是softmax层
                if hasattr(layer, 'activation'):
                    if layer.activation.__name__ != 'softmax':
                        feature_layer = layer
                        break
        
        # 如果没有找到，使用GlobalAveragePooling层
        if feature_layer is None:
            for layer in reversed(self.model.layers):
                if layer.__class__.__name__ == 'GlobalAveragePooling2D':
                    feature_layer = layer
                    break
        
        # 如果还是没有找到，使用倒数第二层
        if feature_layer is None and len(self.model.layers) >= 2:
            feature_layer = self.model.layers[-2]
        
        if feature_layer is None:
            raise ValueError("Could not find a suitable feature layer in the model")
        
        print(f"Using feature layer: {feature_layer.name}")
        
        # 构建特征提取模型
        feature_model = Model(
            inputs=self.model.input,
            outputs=feature_layer.output
        )
        
        return feature_model
    
    def extract_features(self, image_path: str) -> np.ndarray:
        """
        提取单张图像的特征向量
        
        Args:
            image_path: 图像路径
            
        Returns:
            特征向量 (1D numpy array)
        """
        # 加载和预处理图像
        img_array = self.data_loader.load_single_image(image_path, self.image_size)
        
        # 提取特征
        features = self.feature_model.predict(img_array, verbose=0)
        
        # 展平为1D向量
        features = features.flatten()
        
        return features
    
    def extract_features_batch(self, image_paths: List[str]) -> np.ndarray:
        """
        批量提取特征向量
        
        Args:
            image_paths: 图像路径列表
            
        Returns:
            特征向量矩阵 (n_samples, n_features)
        """
        features_list = []
        
        for image_path in image_paths:
            try:
                features = self.extract_features(image_path)
                features_list.append(features)
            except Exception as e:
                print(f"Warning: Failed to extract features from {image_path}: {e}")
        
        return np.array(features_list)
    
    @staticmethod
    def cosine_similarity(v1: np.ndarray, v2: np.ndarray) -> float:
        """
        计算两个特征向量的余弦相似度
        
        余弦相似度公式：
        cosθ = (v1 · v2) / (||v1|| * ||v2||)
        
        Args:
            v1: 特征向量1
            v2: 特征向量2
            
        Returns:
            余弦相似度 (0到1之间，1表示完全相同)
        """
        # 计算点积
        dot_product = np.dot(v1, v2)
        
        # 计算范数
        norm1 = np.linalg.norm(v1)
        norm2 = np.linalg.norm(v2)
        
        # 避免除以零
        if norm1 == 0 or norm2 == 0:
            return 0.0
        
        # 计算余弦相似度
        similarity = dot_product / (norm1 * norm2)
        
        # 确保在[0, 1]范围内
        return np.clip(similarity, 0.0, 1.0)
    
    @staticmethod
    def cosine_similarity_matrix(features: np.ndarray) -> np.ndarray:
        """
        计算特征矩阵的余弦相似度矩阵
        
        Args:
            features: 特征矩阵 (n_samples, n_features)
            
        Returns:
            相似度矩阵 (n_samples, n_samples)
        """
        n_samples = features.shape[0]
        similarity_matrix = np.zeros((n_samples, n_samples))
        
        for i in range(n_samples):
            for j in range(n_samples):
                similarity_matrix[i, j] = FeatureExtractor.cosine_similarity(
                    features[i], features[j]
                )
        
        return similarity_matrix
    
    def compare_two_images(self, image_path1: str, image_path2: str) -> Dict[str, Any]:
        """
        比较两张图像的相似度
        
        Args:
            image_path1: 图像1路径
            image_path2: 图像2路径
            
        Returns:
            包含相似度信息的字典
        """
        # 提取特征
        features1 = self.extract_features(image_path1)
        features2 = self.extract_features(image_path2)
        
        # 预测品种
        from predict import Predictor
        predictor = Predictor(
            model_path=None,  # 使用默认
            classes_file=None,
            enable_multi_dog=False
        )
        
        result1 = predictor.predict_single(image_path1)
        result2 = predictor.predict_single(image_path2)
        
        breed1 = result1['top_prediction']['breed'] if result1.get('top_prediction') else 'Unknown'
        breed2 = result2['top_prediction']['breed'] if result2.get('top_prediction') else 'Unknown'
        
        conf1 = result1['top_prediction']['confidence'] if result1.get('top_prediction') else 0
        conf2 = result2['top_prediction']['confidence'] if result2.get('top_prediction') else 0
        
        # 计算相似度
        similarity = self.cosine_similarity(features1, features2)
        
        return {
            'image1': {
                'path': image_path1,
                'predicted_breed': breed1,
                'confidence': conf1
            },
            'image2': {
                'path': image_path2,
                'predicted_breed': breed2,
                'confidence': conf2
            },
            'cosine_similarity': float(similarity),
            'similarity_level': self._get_similarity_level(similarity)
        }
    
    @staticmethod
    def _get_similarity_level(similarity: float) -> str:
        """
        根据相似度值获取相似度等级描述
        
        Args:
            similarity: 余弦相似度 (0-1)
            
        Returns:
            相似度等级描述
        """
        if similarity >= 0.9:
            return "非常相似（几乎相同）"
        elif similarity >= 0.7:
            return "高度相似"
        elif similarity >= 0.5:
            return "中等相似"
        elif similarity >= 0.3:
            return "轻微相似"
        else:
            return "不相似"


class BreedComparator:
    """
    品种对比器 - 分析不同品种之间的相似性
    
    功能：
    1. 计算品种之间的平均特征相似度
    2. 找出最容易混淆的品种对
    3. 可视化品种相似度矩阵
    """
    
    def __init__(self, feature_extractor: FeatureExtractor):
        """
        初始化品种对比器
        
        Args:
            feature_extractor: 特征提取器实例
        """
        self.feature_extractor = feature_extractor
        self.classes = feature_extractor.classes
        self.class_names = feature_extractor.class_names
        self.num_classes = feature_extractor.num_classes
        
        # 缓存：品种 -> 平均特征向量
        self.breed_features = {}
        self.similarity_matrix = None
        
    def compute_breed_average_features(
        self,
        data_dir: str,
        samples_per_breed: int = 5
    ) -> Dict[str, np.ndarray]:
        """
        计算每个品种的平均特征向量
        
        Args:
            data_dir: 数据目录（包含按品种分类的子目录）
            samples_per_breed: 每个品种采样的图片数量
            
        Returns:
            品种名 -> 平均特征向量 的字典
        """
        print(f"Computing average features for {self.num_classes} breeds...")
        print(f"Using up to {samples_per_breed} samples per breed")
        
        breed_features = {}
        
        # 遍历每个品种目录
        for breed_name, breed_idx in self.classes.items():
            breed_dir = os.path.join(data_dir, breed_name)
            
            if not os.path.exists(breed_dir):
                print(f"Warning: Directory not found for breed {breed_name}: {breed_dir}")
                continue
            
            # 获取该品种的图片文件
            image_files = []
            for ext in ['.jpg', '.jpeg', '.png', '.bmp']:
                image_files.extend(list(Path(breed_dir).glob(f'*{ext}')))
                image_files.extend(list(Path(breed_dir).glob(f'*{ext.upper()}')))
            
            if not image_files:
                print(f"Warning: No images found for breed {breed_name}")
                continue
            
            # 随机采样
            if len(image_files) > samples_per_breed:
                indices = np.random.choice(len(image_files), samples_per_breed, replace=False)
                image_files = [image_files[i] for i in indices]
            
            print(f"Processing breed: {breed_name} ({len(image_files)} images)")
            
            # 提取特征
            features_list = []
            for image_path in image_files:
                try:
                    features = self.feature_extractor.extract_features(str(image_path))
                    features_list.append(features)
                except Exception as e:
                    print(f"Warning: Failed to process {image_path}: {e}")
            
            if features_list:
                # 计算平均特征向量
                avg_features = np.mean(features_list, axis=0)
                breed_features[breed_name] = avg_features
        
        self.breed_features = breed_features
        print(f"\nComputed average features for {len(breed_features)} breeds")
        
        return breed_features
    
    def build_similarity_matrix(self) -> np.ndarray:
        """
        构建品种相似度矩阵
        
        Returns:
            相似度矩阵 (n_breeds, n_breeds)
        """
        if not self.breed_features:
            raise ValueError("No breed features computed. Call compute_breed_average_features first.")
        
        breed_names = list(self.breed_features.keys())
        n_breeds = len(breed_names)
        
        similarity_matrix = np.zeros((n_breeds, n_breeds))
        
        for i, breed1 in enumerate(breed_names):
            for j, breed2 in enumerate(breed_names):
                f1 = self.breed_features[breed1]
                f2 = self.breed_features[breed2]
                similarity_matrix[i, j] = FeatureExtractor.cosine_similarity(f1, f2)
        
        self.similarity_matrix = similarity_matrix
        self.breed_names_sorted = breed_names
        
        return similarity_matrix
    
    def find_most_confusing_pairs(
        self,
        top_n: int = 10,
        exclude_same_breed: bool = True
    ) -> List[Tuple[str, str, float]]:
        """
        找出最容易混淆的品种对（相似度最高的不同品种）
        
        Args:
            top_n: 返回前N个
            exclude_same_breed: 是否排除相同品种
            
        Returns:
            [(品种1, 品种2, 相似度), ...] 按相似度降序排列
        """
        if self.similarity_matrix is None:
            self.build_similarity_matrix()
        
        breed_names = self.breed_names_sorted
        n_breeds = len(breed_names)
        
        confusing_pairs = []
        
        for i in range(n_breeds):
            for j in range(i + 1, n_breeds):
                if exclude_same_breed and i == j:
                    continue
                
                similarity = self.similarity_matrix[i, j]
                confusing_pairs.append((breed_names[i], breed_names[j], similarity))
        
        # 按相似度降序排序
        confusing_pairs.sort(key=lambda x: x[2], reverse=True)
        
        return confusing_pairs[:top_n]
    
    def find_least_similar_pairs(
        self,
        top_n: int = 10
    ) -> List[Tuple[str, str, float]]:
        """
        找出最不相似的品种对
        
        Args:
            top_n: 返回前N个
            
        Returns:
            [(品种1, 品种2, 相似度), ...] 按相似度升序排列
        """
        if self.similarity_matrix is None:
            self.build_similarity_matrix()
        
        breed_names = self.breed_names_sorted
        n_breeds = len(breed_names)
        
        pairs = []
        
        for i in range(n_breeds):
            for j in range(i + 1, n_breeds):
                similarity = self.similarity_matrix[i, j]
                pairs.append((breed_names[i], breed_names[j], similarity))
        
        # 按相似度升序排序
        pairs.sort(key=lambda x: x[2])
        
        return pairs[:top_n]
    
    def get_similar_breeds(
        self,
        breed_name: str,
        top_n: int = 5
    ) -> List[Tuple[str, float]]:
        """
        找出与指定品种最相似的其他品种
        
        Args:
            breed_name: 品种名称
            top_n: 返回前N个
            
        Returns:
            [(相似品种, 相似度), ...]
        """
        if self.similarity_matrix is None:
            self.build_similarity_matrix()
        
        if breed_name not in self.breed_names_sorted:
            raise ValueError(f"Breed not found: {breed_name}")
        
        breed_idx = self.breed_names_sorted.index(breed_name)
        
        # 获取该品种与其他所有品种的相似度
        similarities = []
        for i, name in enumerate(self.breed_names_sorted):
            if i != breed_idx:
                similarities.append((name, self.similarity_matrix[breed_idx, i]))
        
        # 按相似度降序排序
        similarities.sort(key=lambda x: x[1], reverse=True)
        
        return similarities[:top_n]


class Visualizer:
    """
    可视化器 - 提供各种可视化功能
    
    功能：
    1. 训练曲线可视化（loss/accuracy随epoch变化）
    2. 品种相似度矩阵热力图
    3. 品种对比可视化
    """
    
    @staticmethod
    def plot_training_history_from_csv(
        csv_path: str,
        save_path: str = None
    ):
        """
        从CSV日志文件绘制训练曲线
        
        重要：使用Agg后端，不会弹出任何窗口
        
        Args:
            csv_path: CSV日志文件路径
            save_path: 保存路径（可选）
        """
        import pandas as pd
        
        # 读取CSV
        df = pd.read_csv(csv_path)
        
        # 创建图形
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        fig.suptitle('Training History', fontsize=14, fontweight='bold')
        
        # 1. Loss曲线
        ax = axes[0]
        if 'loss' in df.columns:
            ax.plot(df['epoch'], df['loss'], 'b-', label='Training Loss', linewidth=2)
        if 'val_loss' in df.columns:
            ax.plot(df['epoch'], df['val_loss'], 'r-', label='Validation Loss', linewidth=2)
        ax.set_title('Loss', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        # 2. Accuracy曲线
        ax = axes[1]
        if 'accuracy' in df.columns:
            ax.plot(df['epoch'], df['accuracy'], 'b-', label='Training Accuracy', linewidth=2)
        if 'val_accuracy' in df.columns:
            ax.plot(df['epoch'], df['val_accuracy'], 'r-', label='Validation Accuracy', linewidth=2)
        ax.set_title('Accuracy', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        # 3. Top-K Accuracy曲线
        ax = axes[2]
        if 'top_k_categorical_accuracy' in df.columns:
            ax.plot(df['epoch'], df['top_k_categorical_accuracy'], 'b-', 
                   label='Training Top-5', linewidth=2)
        if 'val_top_k_categorical_accuracy' in df.columns:
            ax.plot(df['epoch'], df['val_top_k_categorical_accuracy'], 'r-', 
                   label='Validation Top-5', linewidth=2)
        ax.set_title('Top-5 Accuracy', fontsize=12, fontweight='bold')
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Accuracy')
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 1)
        
        plt.tight_layout()
        
        # 如果没有指定保存路径，自动生成
        if save_path is None:
            save_path = os.path.join(
                os.path.dirname(csv_path),
                f'training_history_plot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
            )
        
        # 保存图像（使用Agg后端，不会弹出窗口）
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to: {save_path}")
        
        # 清理
        plt.close(fig)
    
    @staticmethod
    def plot_similarity_heatmap(
        similarity_matrix: np.ndarray,
        breed_names: List[str],
        save_path: str = None,
        title: str = 'Breed Similarity Matrix'
    ):
        """
        绘制品种相似度矩阵热力图
        
        重要：使用Agg后端，不会弹出任何窗口
        
        Args:
            similarity_matrix: 相似度矩阵
            breed_names: 品种名称列表
            save_path: 保存路径
            title: 图表标题
        """
        plt.figure(figsize=(max(12, len(breed_names) * 0.8), 
                              max(10, len(breed_names) * 0.7)))
        
        # 使用seaborn绘制热力图
        sns.heatmap(
            similarity_matrix,
            annot=True if len(breed_names) <= 20 else False,
            fmt='.2f',
            cmap='RdYlGn_r',  # 红色=高相似度，绿色=低相似度
            xticklabels=breed_names,
            yticklabels=breed_names,
            vmin=0,
            vmax=1,
            square=True,
            cbar_kws={'label': 'Cosine Similarity'}
        )
        
        plt.title(title, fontsize=14, fontweight='bold', pad=20)
        plt.xlabel('Breed', fontsize=11)
        plt.ylabel('Breed', fontsize=11)
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        
        # 保存图像（如果指定了路径；使用Agg后端，不会弹出窗口）
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Similarity heatmap saved to: {save_path}")
        
        # 清理
        plt.close()
    
    @staticmethod
    def plot_breed_comparison(
        breed1: str,
        breed2: str,
        similarity: float,
        image1_path: str = None,
        image2_path: str = None,
        save_path: str = None
    ):
        """
        绘制两个品种的对比图
        
        重要：使用Agg后端，不会弹出任何窗口
        
        Args:
            breed1: 品种1名称
            breed2: 品种2名称
            similarity: 相似度
            image1_path: 品种1的示例图片（可选）
            image2_path: 品种2的示例图片（可选）
            save_path: 保存路径
        """
        n_cols = 2 if image1_path and image2_path else 1
        fig, axes = plt.subplots(1, n_cols, figsize=(12, 6))
        fig.suptitle(f'Breed Comparison\n{breed1} vs {breed2}', 
                    fontsize=14, fontweight='bold')
        
        if n_cols == 2 and image1_path and image2_path:
            # 显示两张图片
            ax1, ax2 = axes
            
            # 图片1
            try:
                img1 = plt.imread(image1_path)
                ax1.imshow(img1)
            except:
                ax1.text(0.5, 0.5, 'Image not found', 
                        ha='center', va='center', fontsize=12)
            ax1.set_title(f'{breed1}', fontsize=12, fontweight='bold')
            ax1.axis('off')
            
            # 图片2
            try:
                img2 = plt.imread(image2_path)
                ax2.imshow(img2)
            except:
                ax2.text(0.5, 0.5, 'Image not found', 
                        ha='center', va='center', fontsize=12)
            ax2.set_title(f'{breed2}', fontsize=12, fontweight='bold')
            ax2.axis('off')
        else:
            # 只显示文字信息
            ax = axes if n_cols == 1 else axes[0]
            ax.text(0.5, 0.6, f'{breed1}', 
                   ha='center', va='center', fontsize=16, fontweight='bold')
            ax.text(0.5, 0.4, f'{breed2}', 
                   ha='center', va='center', fontsize=16, fontweight='bold')
            ax.axis('off')
        
        # 添加相似度信息
        similarity_level = FeatureExtractor._get_similarity_level(similarity)
        
        fig.text(0.5, 0.02, 
                f'Cosine Similarity: {similarity:.4f} ({similarity_level})',
                ha='center', fontsize=12, 
                bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5))
        
        plt.tight_layout()
        
        # 保存图像（如果指定了路径；使用Agg后端，不会弹出窗口）
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Breed comparison plot saved to: {save_path}")
        
        # 清理
        plt.close()
    
    @staticmethod
    def plot_confusing_pairs(
        confusing_pairs: List[Tuple[str, str, float]],
        save_path: str = None,
        title: str = 'Most Confusing Breed Pairs'
    ):
        """
        绘制最容易混淆的品种对柱状图
        
        重要：使用Agg后端，不会弹出任何窗口
        
        Args:
            confusing_pairs: [(品种1, 品种2, 相似度), ...]
            save_path: 保存路径
            title: 图表标题
        """
        if not confusing_pairs:
            print("No confusing pairs to plot")
            return
        
        n_pairs = len(confusing_pairs)
        pairs = [f"{p[0]}\nvs\n{p[1]}" for p in confusing_pairs]
        similarities = [p[2] for p in confusing_pairs]
        
        fig, ax = plt.subplots(figsize=(12, max(6, n_pairs * 0.8)))
        
        # 绘制水平柱状图
        colors = plt.cm.Reds(np.linspace(0.4, 0.8, n_pairs))
        bars = ax.barh(range(n_pairs), similarities, color=colors)
        
        # 配置
        ax.set_yticks(range(n_pairs))
        ax.set_yticklabels(pairs, fontsize=10)
        ax.invert_yaxis()
        ax.set_xlabel('Cosine Similarity', fontsize=11)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.3, axis='x')
        
        # 在柱状图上添加数值标签
        for i, (bar, sim) in enumerate(zip(bars, similarities)):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{sim:.4f}', va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存图像（如果指定了路径；使用Agg后端，不会弹出窗口）
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Confusing pairs plot saved to: {save_path}")
        
        # 清理
        plt.close()


# ========== 便捷函数 ==========

def compare_two_breeds(
    image_path1: str,
    image_path2: str,
    model_path: str = None,
    save_plot: str = None
) -> Dict[str, Any]:
    """
    便捷函数：比较两个品种的图片
    
    Args:
        image_path1: 图片1路径
        image_path2: 图片2路径
        model_path: 模型路径
        save_plot: 保存对比图的路径
        
    Returns:
        对比结果字典
    """
    # 创建特征提取器
    extractor = FeatureExtractor(model_path=model_path)
    
    # 比较图片
    result = extractor.compare_two_images(image_path1, image_path2)
    
    # 保存对比图（如果指定）
    if save_plot:
        Visualizer.plot_breed_comparison(
            breed1=result['image1']['predicted_breed'],
            breed2=result['image2']['predicted_breed'],
            similarity=result['cosine_similarity'],
            image1_path=image_path1,
            image2_path=image_path2,
            save_path=save_plot
        )
    
    return result


def analyze_breed_similarity(
    data_dir: str,
    model_path: str = None,
    samples_per_breed: int = 5,
    top_confusing: int = 10,
    save_dir: str = None
) -> Dict[str, Any]:
    """
    便捷函数：分析所有品种的相似性
    
    Args:
        data_dir: 数据目录（按品种分类的子目录）
        model_path: 模型路径
        samples_per_breed: 每个品种采样数量
        top_confusing: 显示前N个最混淆的品种对
        save_dir: 保存结果的目录
        
    Returns:
        分析结果字典
    """
    # 创建特征提取器
    extractor = FeatureExtractor(model_path=model_path)
    
    # 创建品种对比器
    comparator = BreedComparator(extractor)
    
    # 计算平均特征
    comparator.compute_breed_average_features(
        data_dir=data_dir,
        samples_per_breed=samples_per_breed
    )
    
    # 构建相似度矩阵
    similarity_matrix = comparator.build_similarity_matrix()
    
    # 找出最混淆的品种对
    confusing_pairs = comparator.find_most_confusing_pairs(top_n=top_confusing)
    
    # 准备结果
    result = {
        'breed_count': len(comparator.breed_features),
        'breed_names': comparator.breed_names_sorted,
        'similarity_matrix': similarity_matrix.tolist(),
        'most_confusing_pairs': confusing_pairs
    }
    
    # 保存可视化（如果指定目录）
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存相似度矩阵热力图
        heatmap_path = os.path.join(save_dir, 'breed_similarity_heatmap.png')
        Visualizer.plot_similarity_heatmap(
            similarity_matrix=similarity_matrix,
            breed_names=comparator.breed_names_sorted,
            save_path=heatmap_path
        )
        
        # 保存最混淆品种对柱状图
        pairs_path = os.path.join(save_dir, 'most_confusing_pairs.png')
        Visualizer.plot_confusing_pairs(
            confusing_pairs=confusing_pairs,
            save_path=pairs_path
        )
        
        result['saved_files'] = {
            'heatmap': heatmap_path,
            'confusing_pairs': pairs_path
        }
    
    return result


def plot_training_history(
    csv_path: str = None,
    model_dir: str = config.MODEL_DIR,
    save_path: str = None
):
    """
    便捷函数：绘制训练历史曲线
    
    Args:
        csv_path: CSV日志文件路径
        model_dir: 模型目录（自动查找最新的CSV）
        save_path: 保存路径
    """
    # 如果没有指定CSV路径，从模型目录查找最新的
    if csv_path is None:
        csv_files = list(Path(model_dir).glob('training_log_*.csv'))
        if not csv_files:
            raise FileNotFoundError(f"No training log CSV found in {model_dir}")
        
        # 按修改时间排序，取最新的
        csv_files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
        csv_path = str(csv_files[0])
        print(f"Using latest training log: {csv_path}")
    
    # 如果没有指定保存路径，使用默认
    if save_path is None:
        save_path = os.path.join(
            os.path.dirname(csv_path),
            f'training_history_plot_{datetime.now().strftime("%Y%m%d_%H%M%S")}.png'
        )
    
    # 绘制
    Visualizer.plot_training_history_from_csv(
        csv_path=csv_path,
        save_path=save_path
    )
    
    return save_path
