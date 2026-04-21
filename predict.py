import os
import argparse
import numpy as np
from typing import List, Dict, Tuple, Optional
import matplotlib.pyplot as plt
from PIL import Image

import config
from data_loader import DataLoader
from model import DogBreedModel


class Predictor:
    def __init__(self, 
                 model_path: str = None,
                 classes_file: str = None,
                 image_size: Tuple[int, int] = config.IMAGE_SIZE,
                 top_k: int = config.TOP_K):
        
        if model_path is None:
            model_path = config.BEST_MODEL_PATH
        
        if classes_file is None:
            classes_file = config.CLASSES_FILE
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        if not os.path.exists(classes_file):
            raise FileNotFoundError(f"Classes file not found: {classes_file}")
        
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
    
    def predict_single(self, image_path: str) -> Dict:
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        # 加载和预处理图像
        img_array = self.data_loader.load_single_image(image_path, self.image_size)
        
        # 预测
        predictions = self.model.predict(img_array, verbose=0)[0]
        
        # 获取Top-K预测结果
        top_k_indices = np.argsort(predictions)[-self.top_k:][::-1]
        
        # 构建结果
        result = {
            'image_path': image_path,
            'predictions': []
        }
        
        for idx in top_k_indices:
            confidence = float(predictions[idx])
            class_name = self.class_names.get(idx, "Unknown")
            result['predictions'].append({
                'breed': class_name,
                'confidence': confidence,
                'rank': len(result['predictions']) + 1
            })
        
        # 添加最可能的预测作为主结果
        if result['predictions']:
            result['top_prediction'] = result['predictions'][0]
        
        return result
    
    def predict_batch(self, image_paths: List[str]) -> List[Dict]:
        results = []
        
        for image_path in image_paths:
            try:
                result = self.predict_single(image_path)
                results.append(result)
            except Exception as e:
                print(f"Error processing {image_path}: {e}")
                results.append({
                    'image_path': image_path,
                    'error': str(e),
                    'predictions': []
                })
        
        return results
    
    def predict_directory(self, directory_path: str, 
                          extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp')) -> List[Dict]:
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
        return self.predict_batch(image_paths)
    
    def visualize_prediction(self, result: Dict, save_path: str = None):
        if 'error' in result:
            print(f"Cannot visualize: {result['error']}")
            return
        
        image_path = result['image_path']
        predictions = result['predictions']
        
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
        breeds = [p['breed'] for p in predictions]
        confidences = [p['confidence'] for p in predictions]
        
        colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(breeds)))
        
        bars = ax2.barh(range(len(breeds)), confidences, color=colors)
        ax2.set_yticks(range(len(breeds)))
        ax2.set_yticklabels(breeds, fontsize=10)
        ax2.invert_yaxis()  # 反转y轴，最高置信度在顶部
        ax2.set_xlabel('Confidence', fontsize=11)
        ax2.set_title(f'Top {len(breeds)} Predictions', fontsize=12, fontweight='bold')
        ax2.set_xlim(0, 1)
        
        # 在柱状图上添加置信度标签
        for bar, conf in zip(bars, confidences):
            ax2.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                    f'{conf:.2%}', va='center', fontsize=9)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
    
    def print_result(self, result: Dict, detailed: bool = True):
        print("\n" + "="*60)
        print(f"Image: {result['image_path']}")
        print("="*60)
        
        if 'error' in result:
            print(f"Error: {result['error']}")
            return
        
        # 显示最可能的预测
        if result.get('top_prediction'):
            top = result['top_prediction']
            print(f"\nTop Prediction:")
            print(f"  Breed: {top['breed']}")
            print(f"  Confidence: {top['confidence']:.2%}")
        
        # 显示详细的Top-K预测
        if detailed and result['predictions']:
            print(f"\nTop {len(result['predictions'])} Predictions:")
            print("-"*60)
            for pred in result['predictions']:
                print(f"  {pred['rank']}. {pred['breed']:<30} {pred['confidence']:>10.2%}")
            print("-"*60)


def predict_single_image_from_path(
    image_path: str,
    model_path: str = None,
    classes_file: str = None,
    top_k: int = config.TOP_K,
    detailed: bool = True,
    visualize: bool = False,
    visualize_output: str = None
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
    
    Returns:
        预测结果字典
    """
    predictor = Predictor(
        model_path=model_path,
        classes_file=classes_file,
        top_k=top_k
    )
    
    result = predictor.predict_single(image_path)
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
    output_dir: str = None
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
    
    Returns:
        预测结果列表
    """
    predictor = Predictor(
        model_path=model_path,
        classes_file=classes_file,
        top_k=top_k
    )
    
    results = predictor.predict_batch(image_paths)
    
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
    extensions: Tuple[str, ...] = ('.jpg', '.jpeg', '.png', '.bmp')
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
    
    Returns:
        预测结果列表
    """
    predictor = Predictor(
        model_path=model_path,
        classes_file=classes_file,
        top_k=top_k
    )
    
    results = predictor.predict_directory(directory_path, extensions=extensions)
    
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
        visualize_output=args.visualize_output
    )


def predict_batch_images(args):
    """
    命令行版本的批量图片预测 - 仅用于直接运行predict.py时使用
    """
    # 获取图像路径列表
    if args.directory:
        return predict_images_from_directory(
            directory_path=args.directory,
            model_path=args.model_path,
            classes_file=args.classes_file,
            top_k=args.top_k,
            detailed=args.detailed,
            visualize=args.visualize,
            output_dir=args.output_dir
        )
    elif args.images:
        return predict_images_from_list(
            image_paths=args.images,
            model_path=args.model_path,
            classes_file=args.classes_file,
            top_k=args.top_k,
            detailed=args.detailed,
            visualize=args.visualize,
            output_dir=args.output_dir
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
    single_parser.add_argument('--visualize', action='store_true',
                               help='Visualize the prediction results')
    single_parser.add_argument('--visualize_output', type=str, default=None,
                               help='Path to save the visualization image')
    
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
    batch_parser.add_argument('--visualize', action='store_true',
                              help='Visualize the prediction results')
    batch_parser.add_argument('--output_dir', type=str, default=None,
                              help='Directory to save visualization results')
    
    args = parser.parse_args()
    
    if args.command == 'single':
        predict_single_image(args)
    elif args.command == 'batch':
        predict_batch_images(args)
    else:
        parser.print_help()


if __name__ == '__main__':
    main()
