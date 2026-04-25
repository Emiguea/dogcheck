import os
import argparse
import numpy as np
from typing import List, Dict, Tuple, Optional
from PIL import Image
import cv2
from tqdm import tqdm

# ============================================================================
# matplotlib设置 - 使用非GUI后端，完全避免阻塞
# ============================================================================
# 重要：必须在导入pyplot之前设置后端
# 使用Agg后端（非GUI），这样plt.show()和plt.pause()都不会阻塞
# 而且即使其他模块已经导入了matplotlib，这里也不会冲突

import matplotlib
matplotlib.use('Agg')  # 强制使用非GUI后端，完全避免阻塞

# 现在可以安全导入pyplot
import matplotlib.pyplot as plt

import config
from data_loader import DataLoader
from model import DogBreedModel
from history_manager import save_prediction_to_history, get_db_manager


class DogDetector:
    """
    狗检测器类 - 使用YOLOv8检测图片中的多只狗
    """
    
    def __init__(self, 
                 model_name: str = config.YOLO_MODEL_NAME,
                 confidence_threshold: float = config.YOLO_CONFIDENCE_THRESHOLD,
                 iou_threshold: float = config.YOLO_IOU_THRESHOLD,
                 dog_class_ids: List[int] = None,
                 crop_padding: float = config.DETECTION_CROP_PADDING):
        """
        初始化狗检测器
        
        Args:
            model_name: YOLOv8模型名称
            confidence_threshold: 检测置信度阈值
            iou_threshold: NMS的IOU阈值
            dog_class_ids: 狗的类别ID列表（COCO数据集中狗是16）
            crop_padding: 裁剪区域的扩展比例
        """
        self.model_name = model_name
        self.confidence_threshold = confidence_threshold
        self.iou_threshold = iou_threshold
        self.dog_class_ids = dog_class_ids if dog_class_ids else config.DOG_CLASS_IDS
        self.crop_padding = crop_padding
        self.model = None
        
        # 延迟加载YOLO模型
        self._load_model()
    
    def _load_model(self):
        """
        加载YOLOv8模型（延迟加载）
        """
        try:
            from ultralytics import YOLO
            print(f"Loading YOLOv8 model: {self.model_name}")
            self.model = YOLO(self.model_name)
            print(f"YOLOv8 model loaded successfully")
        except ImportError:
            raise ImportError(
                "ultralytics library not found. "
                "Please install it with: pip install ultralytics"
            )
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLOv8 model: {e}")
    
    def detect_dogs(self, image_path: str) -> List[Dict]:
        """
        检测图片中的所有狗
        
        Args:
            image_path: 图片路径
            
        Returns:
            检测到的狗的列表，每个包含：
            - bbox: 边界框 [x1, y1, x2, y2]
            - confidence: 检测置信度
            - class_id: 类别ID
            - class_name: 类别名称
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # 运行YOLO检测
        results = self.model(
            image_path,
            conf=self.confidence_threshold,
            iou=self.iou_threshold,
            verbose=False
        )
        
        detected_dogs = []
        
        # 处理检测结果
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            
            # 获取检测信息
            for i, box in enumerate(boxes):
                class_id = int(box.cls[0].item())
                confidence = float(box.conf[0].item())
                
                # 只保留狗的检测结果
                if class_id in self.dog_class_ids:
                    # 获取边界框坐标
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    detected_dogs.append({
                        'bbox': [int(x1), int(y1), int(x2), int(y2)],
                        'confidence': confidence,
                        'class_id': class_id,
                        'class_name': result.names[class_id],
                        'detection_index': i
                    })
        
        # 按置信度排序
        detected_dogs.sort(key=lambda x: x['confidence'], reverse=True)
        
        return detected_dogs
    
    def crop_dog_regions(self, 
                          image_path: str, 
                          detected_dogs: List[Dict]) -> List[Tuple[np.ndarray, Dict]]:
        """
        从原图中裁剪出检测到的狗区域
        
        Args:
            image_path: 原图路径
            detected_dogs: 检测到的狗的列表
            
        Returns:
            裁剪后的图像和对应的检测信息的列表
        """
        # 读取原图
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to read image: {image_path}")
        
        # 转换为RGB
        img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_height, img_width = img_rgb.shape[:2]
        
        cropped_regions = []
        
        for dog_info in detected_dogs:
            x1, y1, x2, y2 = dog_info['bbox']
            
            # 应用padding扩展裁剪区域
            width = x2 - x1
            height = y2 - y1
            
            pad_x = int(width * self.crop_padding)
            pad_y = int(height * self.crop_padding)
            
            # 确保不超出图像边界
            x1_padded = max(0, x1 - pad_x)
            y1_padded = max(0, y1 - pad_y)
            x2_padded = min(img_width, x2 + pad_x)
            y2_padded = min(img_height, y2 + pad_y)
            
            # 裁剪区域
            cropped_img = img_rgb[y1_padded:y2_padded, x1_padded:x2_padded]
            
            # 保存扩展后的边界框信息
            dog_info['padded_bbox'] = [x1_padded, y1_padded, x2_padded, y2_padded]
            
            cropped_regions.append((cropped_img, dog_info))
        
        return cropped_regions


class Predictor:
    def __init__(self, 
                 model_path: str = None,
                 classes_file: str = None,
                 image_size: Tuple[int, int] = config.IMAGE_SIZE,
                 top_k: int = config.TOP_K,
                 enable_multi_dog: bool = False,
                 yolo_model_name: str = config.YOLO_MODEL_NAME,
                 confidence_threshold: float = config.YOLO_CONFIDENCE_THRESHOLD,
                 save_history: bool = True):
        """
        初始化预测器
        
        Args:
            model_path: 品种分类模型路径
            classes_file: 类别文件路径
            image_size: 图像尺寸
            top_k: Top-K预测数量
            enable_multi_dog: 是否启用多狗检测
            yolo_model_name: YOLO模型名称
            confidence_threshold: 检测置信度阈值
            save_history: 是否保存预测历史到数据库
        """
        if model_path is None:
            model_path = config.BEST_MODEL_PATH
        
        if classes_file is None:
            classes_file = config.CLASSES_FILE
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        if not os.path.exists(classes_file):
            raise FileNotFoundError(f"Classes file not found: {classes_file}")
        
        # 保存模型路径（用于历史记录）
        self.model_path = model_path
        self.save_history = save_history
        
        # 加载模型
        print(f"Loading model from: {model_path}")
        self.model = DogBreedModel.load_saved_model(model_path)
        
        # 加载类别
        print(f"Loading classes from: {classes_file}")
        self.classes = DataLoader.load_classes(classes_file)
        self.class_names = {v: k for k, v in self.classes.items()}
        self.num_classes = len(self.classes)
        print(f"Loaded {self.num_classes} classes")
        
        self.image_size = image_size
        self.top_k = top_k
        self.data_loader = DataLoader(image_size=image_size)
        
        # 多狗检测相关
        self.enable_multi_dog = enable_multi_dog
        self.dog_detector = None
        
        if enable_multi_dog:
            print("Initializing multi-dog detector...")
            self.dog_detector = DogDetector(
                model_name=yolo_model_name,
                confidence_threshold=confidence_threshold
            )
    
    def _preprocess_cropped_image(self, cropped_img: np.ndarray) -> np.ndarray:
        """
        预处理裁剪后的图像，用于品种分类
        
        Args:
            cropped_img: 裁剪后的RGB图像（numpy数组）
            
        Returns:
            预处理后的图像数组
        """
        from data_loader import get_preprocess_function
        
        preprocess_input = get_preprocess_function(config.PREPROCESSING_MODE)
        
        img_pil = Image.fromarray(cropped_img)
        img_pil = img_pil.resize(self.image_size)
        img_array = np.array(img_pil)
        
        img_array = np.expand_dims(img_array, axis=0)
        img_array = preprocess_input(img_array)
        
        return img_array
    
    def predict_single(self, image_path: str, multi_dog: bool = None) -> Dict:
        """
        预测单张图片中的狗品种
        
        Args:
            image_path: 图片路径
            multi_dog: 是否启用多狗检测（覆盖初始化时的设置）
            
        Returns:
            预测结果字典，包含prediction_id（如果保存了历史）
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # 决定是否使用多狗检测
        use_multi_dog = multi_dog if multi_dog is not None else self.enable_multi_dog
        
        # 执行预测
        if use_multi_dog and self.dog_detector is not None:
            result = self._predict_multi_dog(image_path)
        else:
            result = self._predict_single_dog(image_path)
        
        # 保存历史记录到数据库（如果启用）
        if self.save_history:
            prediction_id = self._save_to_history(result, use_multi_dog)
            if prediction_id:
                result['prediction_id'] = prediction_id
        
        return result
    
    def _save_to_history(self, result: Dict, multi_dog_enabled: bool) -> Optional[int]:
        """
        保存预测结果到历史记录数据库
        
        Args:
            result: 预测结果字典
            multi_dog_enabled: 是否启用了多狗检测
            
        Returns:
            prediction_id或None
        """
        try:
            # 准备狗预测结果的格式（用于数据库保存）
            dog_results = []
            
            for dog in result.get('dogs', []):
                # 转换边界框格式
                bbox = dog.get('bbox')
                bbox_dict = {}
                if bbox and isinstance(bbox, list) and len(bbox) == 4:
                    bbox_dict = {
                        'x1': float(bbox[0]),
                        'y1': float(bbox[1]),
                        'x2': float(bbox[2]),
                        'y2': float(bbox[3])
                    }
                
                # 获取Top预测
                top_pred = dog.get('top_prediction', {})
                
                dog_result = {
                    'predicted_breed': top_pred.get('breed', 'Unknown'),
                    'confidence': top_pred.get('confidence', 0.0),
                    'detection_confidence': dog.get('detection_confidence', 1.0),
                    'bbox': bbox_dict if bbox_dict else None,
                    'top_predictions': dog.get('predictions', [])
                }
                dog_results.append(dog_result)
            
            # 保存到数据库
            prediction_id = save_prediction_to_history(
                image_path=result['image_path'],
                model_used=self.model_path,
                multi_dog_enabled=multi_dog_enabled,
                dog_results=dog_results
            )
            
            if prediction_id:
                print(f"\n💾 Prediction saved to history (ID: {prediction_id})")
                print("   Use this ID to provide feedback if the prediction is wrong")
            
            return prediction_id
            
        except Exception as e:
            print(f"\n⚠️ Warning: Failed to save prediction to history: {e}")
            return None
    
    def _predict_single_dog(self, image_path: str) -> Dict:
        """
        单狗预测模式（传统方式，假设整张图是一只狗）
        
        Args:
            image_path: 图片路径
            
        Returns:
            预测结果字典
        """
        # 加载和预处理图像
        img_array = self.data_loader.load_single_image(image_path, self.image_size)
        
        # 预测
        predictions = self.model.predict(img_array, verbose=0)[0]
        
        # 获取Top-K预测结果
        top_k_indices = np.argsort(predictions)[-self.top_k:][::-1]
        
        # 构建结果
        result = {
            'image_path': image_path,
            'is_multi_dog': False,
            'num_dogs_detected': 1,
            'dogs': []
        }
        
        # 构建唯一的狗预测结果
        dog_predictions = []
        for idx in top_k_indices:
            confidence = float(predictions[idx])
            class_name = self.class_names.get(idx, "Unknown")
            dog_predictions.append({
                'breed': class_name,
                'confidence': confidence,
                'rank': len(dog_predictions) + 1
            })
        
        result['dogs'].append({
            'dog_index': 0,
            'detection_confidence': 1.0,  # 单狗模式下假设检测置信度为1
            'bbox': None,  # 单狗模式下没有边界框
            'predictions': dog_predictions,
            'top_prediction': dog_predictions[0] if dog_predictions else None
        })
        
        # 兼容旧格式
        if result['dogs']:
            result['predictions'] = result['dogs'][0]['predictions']
            result['top_prediction'] = result['dogs'][0]['top_prediction']
        
        return result
    
    def _predict_multi_dog(self, image_path: str) -> Dict:
        """
        多狗预测模式（检测+识别每只狗）
        
        Args:
            image_path: 图片路径
            
        Returns:
            预测结果字典
        """
        # 第一步：检测所有狗
        print(f"Detecting dogs in image: {image_path}")
        detected_dogs = self.dog_detector.detect_dogs(image_path)
        
        if not detected_dogs:
            print("No dogs detected in the image")
            return {
                'image_path': image_path,
                'is_multi_dog': True,
                'num_dogs_detected': 0,
                'dogs': [],
                'predictions': [],
                'top_prediction': None
            }
        
        print(f"Detected {len(detected_dogs)} dog(s)")
        
        # 第二步：裁剪所有狗区域
        cropped_regions = self.dog_detector.crop_dog_regions(image_path, detected_dogs)
        
        # 第三步：对每个狗区域进行品种识别
        result = {
            'image_path': image_path,
            'is_multi_dog': True,
            'num_dogs_detected': len(detected_dogs),
            'dogs': []
        }
        
        # 使用进度条显示多狗识别进度
        for i, (cropped_img, dog_info) in enumerate(tqdm(
            cropped_regions,
            desc="Identifying dog breeds",
            unit="dog",
            leave=True,
            ncols=config.PROGRESS_BAR['ncols'],
            colour=config.PROGRESS_BAR['colour']
        )):
            # 预处理裁剪图像
            img_array = self._preprocess_cropped_image(cropped_img)
            
            # 预测品种
            predictions = self.model.predict(img_array, verbose=0)[0]
            
            # 获取Top-K预测结果
            top_k_indices = np.argsort(predictions)[-self.top_k:][::-1]
            
            # 构建该狗的预测结果
            dog_predictions = []
            for idx in top_k_indices:
                confidence = float(predictions[idx])
                class_name = self.class_names.get(idx, "Unknown")
                dog_predictions.append({
                    'breed': class_name,
                    'confidence': confidence,
                    'rank': len(dog_predictions) + 1
                })
            
            result['dogs'].append({
                'dog_index': i,
                'detection_confidence': dog_info['confidence'],
                'bbox': dog_info['bbox'],
                'padded_bbox': dog_info.get('padded_bbox'),
                'predictions': dog_predictions,
                'top_prediction': dog_predictions[0] if dog_predictions else None
            })
        
        # 兼容旧格式（取第一只狗的结果）
        if result['dogs']:
            result['predictions'] = result['dogs'][0]['predictions']
            result['top_prediction'] = result['dogs'][0]['top_prediction']
        
        return result
    
    def predict_batch(self, image_paths: List[str], multi_dog: bool = None) -> List[Dict]:
        """
        批量预测图片中的狗品种（带进度条）
        
        Args:
            image_paths: 图片路径列表
            multi_dog: 是否启用多狗检测
            
        Returns:
            预测结果列表
        """
        results = []
        
        # 使用tqdm显示批量预测进度
        for image_path in tqdm(
            image_paths,
            desc="Processing images",
            unit=config.PROGRESS_BAR['unit'],
            leave=config.PROGRESS_BAR['leave'],
            ncols=config.PROGRESS_BAR['ncols'],
            colour=config.PROGRESS_BAR['colour']
        ):
            try:
                result = self.predict_single(image_path, multi_dog=multi_dog)
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e),
                    'dogs': [],
                    'predictions': []
                })
        
        return results
    
    def predict_directory(self, directory_path: str, 
                          extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp'),
                          multi_dog: bool = None) -> List[Dict]:
        """
        预测目录中的所有图片（带进度条）
        
        Args:
            directory_path: 目录路径
            extensions: 图片扩展名
            multi_dog: 是否启用多狗检测
            
        Returns:
            预测结果列表
        """
        if not os.path.isdir(directory_path):
            raise NotADirectoryError(f"Not a directory: {directory_path}")
        
        # 获取目录下所有图片文件
        image_paths = []
        for root, dirs, files in os.walk(directory_path):
            for file in files:
                if file.lower().endswith(extensions):
                    image_paths.append(os.path.join(root, file))
        
        if not image_paths:
            print(f"No images found in directory: {directory_path}")
            return []
        
        print(f"Found {len(image_paths)} images to process")
        return self.predict_batch(image_paths, multi_dog=multi_dog)
    
    def visualize_multi_dog_prediction(self, result: Dict, save_path: str = None):
        """
        可视化多狗预测结果（在原图上标注所有检测到的狗）
        
        Args:
            result: 预测结果字典
            save_path: 保存路径
        """
        if 'error' in result:
            print(f"Cannot visualize: {result['error']}")
            return
        
        image_path = result['image_path']
        dogs = result.get('dogs', [])
        
        if not dogs:
            print("No dogs to visualize")
            return
        
        # 读取原图
        img = cv2.imread(image_path)
        if img is None:
            raise ValueError(f"Failed to read image: {image_path}")
        
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        
        # 获取可视化配置
        viz_config = config.MULTI_DOG_VISUALIZE
        box_color = viz_config['box_color']
        text_color = viz_config['text_color']
        box_thickness = viz_config['box_thickness']
        font_scale = viz_config['font_scale']
        
        # 创建图形
        fig, axes = plt.subplots(1, 2, figsize=(15, 7))
        
        # 左图：带标注的原图
        ax1 = axes[0]
        ax1.imshow(img.copy())
        ax1.axis('off')
        ax1.set_title(f"Detected {len(dogs)} Dog(s)", fontsize=12, fontweight='bold')
        
        # 右图：所有狗的Top预测柱状图
        ax2 = axes[1]
        
        # 准备柱状图数据
        dog_labels = []
        confidences = []
        colors = plt.cm.Set2(np.linspace(0, 1, len(dogs)))
        
        # 在原图上绘制标注
        for i, dog in enumerate(dogs):
            bbox = dog.get('bbox')
            if bbox is None:
                continue
            
            x1, y1, x2, y2 = bbox
            top_pred = dog.get('top_prediction', {})
            breed = top_pred.get('breed', 'Unknown')
            breed_conf = top_pred.get('confidence', 0)
            detect_conf = dog.get('detection_confidence', 0)
            
            # 绘制边界框
            color = tuple(int(c) for c in colors[i][:3])
            cv2.rectangle(img, (x1, y1), (x2, y2), color, box_thickness)
            
            # 准备标签文本
            if viz_config['show_labels'] and viz_config['show_confidence']:
                label = f"Dog {i+1}: {breed}\nDetect: {detect_conf:.1%} | Breed: {breed_conf:.1%}"
            elif viz_config['show_labels']:
                label = f"Dog {i+1}: {breed}"
            else:
                label = f"Dog {i+1}"
            
            # 绘制标签背景
            y_offset = 10 if y1 > 30 else -10
            cv2.putText(img, f"Dog {i+1}", (x1, y1 - y_offset),
                       cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, box_thickness)
            
            # 收集柱状图数据
            dog_labels.append(f"Dog {i+1}\n{breed}")
            confidences.append(breed_conf)
        
        # 重新绘制带标注的图像
        ax1.imshow(img)
        
        # 绘制柱状图
        bars = ax2.barh(range(len(dog_labels)), confidences, color=colors)
        ax2.set_yticks(range(len(dog_labels)))
        ax2.set_yticklabels(dog_labels, fontsize=10)
        ax2.invert_yaxis()
        ax2.set_xlabel('Breed Confidence', fontsize=11)
        ax2.set_title('Top Prediction for Each Dog', fontsize=12, fontweight='bold')
        ax2.set_xlim(0, 1)
        ax2.grid(True, alpha=0.3)
        
        # 添加置信度标签
        for bar, conf in zip(bars, confidences):
            ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{conf:.1%}', va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        # 保存图像（使用Agg后端，不会弹出窗口）
        # 如果没有指定save_path，自动生成一个
        if save_path is None:
            # 自动生成保存路径
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(
                config.MODEL_DIR,
                f'prediction_viz_multi_{timestamp}.png'
            )
        
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 保存图像
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Multi-dog visualization saved to: {save_path}")
        print("   (No window will pop up - using non-GUI backend)")
        
        # 清理
        plt.close()
    
    def visualize_prediction(self, result: Dict, save_path: str = None):
        """
        可视化预测结果（自动检测是否多狗模式）
        
        重要：使用Agg后端，不会弹出任何窗口
        
        Args:
            result: 预测结果字典
            save_path: 保存路径（如果未指定，自动生成）
        """
        if result.get('is_multi_dog', False) and result.get('num_dogs_detected', 0) > 1:
            # 多狗模式使用专用可视化
            self.visualize_multi_dog_prediction(result, save_path)
        else:
            # 单狗模式使用原有可视化
            self._visualize_single_dog(result, save_path)
    
    def _visualize_single_dog(self, result: Dict, save_path: str = None):
        """
        单狗预测可视化（原有方法）
        """
        if 'error' in result:
            print(f"Cannot visualize: {result['error']}")
            return
        
        image_path = result['image_path']
        predictions = result.get('predictions', [])
        
        # 加载图像
        img = Image.open(image_path).convert('RGB')
        
        # 创建图形
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 6))
        
        # 显示图像
        ax1.imshow(img)
        ax1.axis('off')
        
        # 添加标题（最可能的预测）
        if result.get('top_prediction'):
            top = result['top_prediction']
            ax1.set_title(f"Predicted: {top['breed']}\nConfidence: {top['confidence']:.2%}",
                         fontsize=12, fontweight='bold')
        
        # 显示Top-K预测柱状图
        if predictions:
            breeds = [p['breed'] for p in predictions]
            confidences = [p['confidence'] for p in predictions]
            
            colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(breeds)))
            
            bars = ax2.barh(range(len(breeds)), confidences, color=colors)
            ax2.set_yticks(range(len(breeds)))
            ax2.set_yticklabels(breeds, fontsize=10)
            ax2.invert_yaxis()
            ax2.set_xlabel('Confidence', fontsize=11)
            ax2.set_title(f'Top {len(breeds)} Predictions', fontsize=12, fontweight='bold')
            ax2.set_xlim(0, 1)
            
            # 在柱状图上添加置信度标签
            for bar, conf in zip(bars, confidences):
                ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                        f'{conf:.2%}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        # 保存图像（使用Agg后端，不会弹出窗口）
        # 如果没有指定save_path，自动生成一个
        if save_path is None:
            # 自动生成保存路径
            from datetime import datetime
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            save_path = os.path.join(
                config.MODEL_DIR,
                f'prediction_viz_{timestamp}.png'
            )
        
        # 确保目录存在
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        
        # 保存图像
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Visualization saved to: {save_path}")
        print("   (No window will pop up - using non-GUI backend)")
        
        # 清理
        plt.close()
    
    def print_result(self, result: Dict, detailed: bool = True):
        """
        打印预测结果（支持多狗模式）
        
        Args:
            result: 预测结果字典
            detailed: 是否显示详细结果
        """
        print("\n" + "="*60)
        print(f"Image: {result['image_path']}")
        print("="*60)
        
        if 'error' in result:
            print(f"Error: {result['error']}")
            return
        
        # 检查是否多狗模式
        is_multi_dog = result.get('is_multi_dog', False)
        num_dogs = result.get('num_dogs_detected', 0)
        
        if is_multi_dog:
            print(f"\n🐕 Multi-Dog Detection Mode")
            print(f"📊 Dogs detected: {num_dogs}")
            
            if num_dogs == 0:
                print("\n⚠️ No dogs detected in the image")
                return
            
            # 打印每只狗的结果
            for dog in result.get('dogs', []):
                dog_idx = dog['dog_index'] + 1
                detect_conf = dog['detection_confidence']
                bbox = dog['bbox']
                top_pred = dog.get('top_prediction', {})
                
                print(f"\n{'─'*40}")
                print(f"🐶 Dog {dog_idx}")
                print(f"   Detection confidence: {detect_conf:.2%}")
                if bbox:
                    print(f"   Bounding box: ({bbox[0]}, {bbox[1]}) - ({bbox[2]}, {bbox[3]})")
                
                if top_pred:
                    print(f"\n   🎯 Top Prediction:")
                    print(f"      Breed: {top_pred['breed']}")
                    print(f"      Confidence: {top_pred['confidence']:.2%}")
                
                # 显示详细的Top-K预测
                if detailed and dog.get('predictions'):
                    print(f"\n   📋 Top {len(dog['predictions'])} Predictions:")
                    print("   " + "-"*50)
                    for pred in dog['predictions']:
                        print(f"      {pred['rank']}. {pred['breed']:<25} {pred['confidence']:>10.2%}")
                    print("   " + "-"*50)
        else:
            # 单狗模式（原有格式）
            if result.get('top_prediction'):
                top = result['top_prediction']
                print(f"\n🎯 Top Prediction:")
                print(f"   Breed: {top['breed']}")
                print(f"   Confidence: {top['confidence']:.2%}")
            
            # 显示详细的Top-K预测
            if detailed and result.get('predictions'):
                print(f"\n📋 Top {len(result['predictions'])} Predictions:")
                print("-"*60)
                for pred in result['predictions']:
                    print(f"   {pred['rank']}. {pred['breed']:<30} {pred['confidence']:>10.2%}")
                print("-"*60)


# ========== 核心函数（不依赖sys.argv） ==========

def predict_single_image_from_path(
    image_path: str,
    model_path: str = None,
    classes_file: str = None,
    top_k: int = config.TOP_K,
    detailed: bool = True,
    visualize: bool = False,
    visualize_output: str = None,
    multi_dog: bool = False
) -> Dict:
    """
    单张图片预测核心函数 - 可被其他模块直接调用，不依赖sys.argv
    
    Args:
        image_path: 图片路径
        model_path: 模型路径
        classes_file: 类别文件路径
        top_k: Top-K预测数量
        detailed: 是否显示详细结果
        visualize: 是否可视化
        visualize_output: 可视化输出路径
        multi_dog: 是否启用多狗检测
    
    Returns:
        预测结果字典
    """
    predictor = Predictor(
        model_path=model_path,
        classes_file=classes_file,
        top_k=top_k,
        enable_multi_dog=multi_dog
    )
    
    result = predictor.predict_single(image_path, multi_dog=multi_dog)
    predictor.print_result(result, detailed=detailed)
    
    if visualize:
        save_path = visualize_output if visualize_output else None
        predictor.visualize_prediction(result, save_path=save_path)
    
    return result


def predict_images_from_list(
    image_paths: List[str],
    model_path: str = None,
    classes_file: str = None,
    top_k: int = config.TOP_K,
    detailed: bool = True,
    visualize: bool = False,
    output_dir: str = None,
    multi_dog: bool = False
) -> List[Dict]:
    """
    批量图片预测核心函数 - 从图片列表预测 - 不依赖sys.argv
    
    Args:
        image_paths: 图片路径列表
        model_path: 模型路径
        classes_file: 类别文件路径
        top_k: Top-K预测数量
        detailed: 是否显示详细结果
        visualize: 是否可视化
        output_dir: 可视化输出目录
        multi_dog: 是否启用多狗检测
    
    Returns:
        预测结果列表
    """
    predictor = Predictor(
        model_path=model_path,
        classes_file=classes_file,
        top_k=top_k,
        enable_multi_dog=multi_dog
    )
    
    results = predictor.predict_batch(image_paths, multi_dog=multi_dog)
    
    # 打印结果
    for i, result in enumerate(results):
        print(f"\n{'='*60}")
        print(f"Result {i+1}/{len(results)}")
        predictor.print_result(result, detailed=detailed)
    
    # 如果指定了输出目录，保存可视化结果
    if visualize and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for i, result in enumerate(results):
            if 'error' not in result:
                filename = os.path.basename(result['image_path'])
                name, ext = os.path.splitext(filename)
                save_path = os.path.join(output_dir, f"{name}_prediction.png")
                predictor.visualize_prediction(result, save_path=save_path)
    
    return results


def predict_images_from_directory(
    directory_path: str,
    model_path: str = None,
    classes_file: str = None,
    top_k: int = config.TOP_K,
    detailed: bool = True,
    visualize: bool = False,
    output_dir: str = None,
    extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp'),
    multi_dog: bool = False
) -> List[Dict]:
    """
    目录图片预测核心函数 - 从目录预测所有图片 - 不依赖sys.argv
    
    Args:
        directory_path: 目录路径
        model_path: 模型路径
        classes_file: 类别文件路径
        top_k: Top-K预测数量
        detailed: 是否显示详细结果
        visualize: 是否可视化
        output_dir: 可视化输出目录
        extensions: 图片扩展名
        multi_dog: 是否启用多狗检测
    
    Returns:
        预测结果列表
    """
    predictor = Predictor(
        model_path=model_path,
        classes_file=classes_file,
        top_k=top_k,
        enable_multi_dog=multi_dog
    )
    
    results = predictor.predict_directory(directory_path, extensions=extensions, multi_dog=multi_dog)
    
    # 打印结果
    for i, result in enumerate(results):
        print(f"\n{'='*60}")
        print(f"Result {i+1}/{len(results)}")
        predictor.print_result(result, detailed=detailed)
    
    # 如果指定了输出目录，保存可视化结果
    if visualize and output_dir:
        os.makedirs(output_dir, exist_ok=True)
        for i, result in enumerate(results):
            if 'error' not in result:
                filename = os.path.basename(result['image_path'])
                name, ext = os.path.splitext(filename)
                save_path = os.path.join(output_dir, f"{name}_prediction.png")
                predictor.visualize_prediction(result, save_path=save_path)
    
    return results


# ========== 命令行适配函数 ==========

def predict_single_image(args):
    """
    命令行版本的单张图片预测 - 仅用于直接运行predict.py时使用
    """
    return predict_single_image_from_path(
        image_path=args.image_path,
        model_path=args.model_path,
        classes_file=args.classes_file,
        top_k=args.top_k,
        detailed=args.detailed,
        visualize=args.visualize,
        visualize_output=args.visualize_output,
        multi_dog=getattr(args, 'multi_dog', False)
    )


def predict_batch_images(args):
    """
    命令行版本的批量图片预测 - 仅用于直接运行predict.py时使用
    """
    multi_dog = getattr(args, 'multi_dog', False)
    
    # 获取图像路径列表
    if args.directory:
        return predict_images_from_directory(
            directory_path=args.directory,
            model_path=args.model_path,
            classes_file=args.classes_file,
            top_k=args.top_k,
            detailed=args.detailed,
            visualize=args.visualize,
            output_dir=args.output_dir,
            multi_dog=multi_dog
        )
    elif args.images:
        return predict_images_from_list(
            image_paths=args.images,
            model_path=args.model_path,
            classes_file=args.classes_file,
            top_k=args.top_k,
            detailed=args.detailed,
            visualize=args.visualize,
            output_dir=args.output_dir,
            multi_dog=multi_dog
        )
    else:
        print("Error: Must provide either --directory or --images")
        return []


def main():
    parser = argparse.ArgumentParser(description='Dog breed detection and prediction')
    
    # 子命令
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # 单张图片预测
    single_parser = subparsers.add_parser('single', help='Predict breed for a single image')
    single_parser.add_argument('image_path', type=str, help='Path to the input image')
    single_parser.add_argument('--model_path', type=str, default=None,
                               help='Path to the trained model (default: best_model.h5)')
    single_parser.add_argument('--classes_file', type=str, default=None,
                               help='Path to the classes file (default: classes.txt)')
    single_parser.add_argument('--top_k', type=int, default=config.TOP_K,
                               help='Number of top predictions to show (default: 5)')
    single_parser.add_argument('--detailed', action='store_true', default=True,
                               help='Show detailed predictions')
    single_parser.add_argument('--no-detailed', action='store_false', dest='detailed',
                               help='Hide detailed predictions')
    single_parser.add_argument('--visualize', action='store_true',
                               help='Visualize the prediction results')
    single_parser.add_argument('--visualize_output', type=str, default=None,
                               help='Path to save the visualization image')
    single_parser.add_argument('--multi_dog', action='store_true', default=False,
                               help='Enable multi-dog detection (detect multiple dogs in one image)')
    
    # 批量预测
    batch_parser = subparsers.add_parser('batch', help='Predict breed for multiple images')
    group = batch_parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--directory', type=str, help='Directory containing images to process')
    group.add_argument('--images', type=str, nargs='+', help='List of image paths to process')
    batch_parser.add_argument('--model_path', type=str, default=None,
                              help='Path to the trained model (default: best_model.h5)')
    batch_parser.add_argument('--classes_file', type=str, default=None,
                              help='Path to the classes file (default: classes.txt)')
    batch_parser.add_argument('--top_k', type=int, default=config.TOP_K,
                              help='Number of top predictions to show (default: 5)')
    batch_parser.add_argument('--detailed', action='store_true', default=True,
                              help='Show detailed predictions')
    batch_parser.add_argument('--no-detailed', action='store_false', dest='detailed',
                              help='Hide detailed predictions')
    batch_parser.add_argument('--visualize', action='store_true',
                              help='Visualize the prediction results')
    batch_parser.add_argument('--output_dir', type=str, default=None,
                              help='Directory to save visualization results')
    batch_parser.add_argument('--multi_dog', action='store_true', default=False,
                               help='Enable multi-dog detection (detect multiple dogs in one image)')
    
    args = parser.parse_args()
    
    if args.command == 'single':
        predict_single_image(args)
    elif args.command == 'batch':
        predict_batch_images(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
