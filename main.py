import os
import sys
import argparse


def print_banner():
    banner = """
╔════════════════════════════════════════════════════════════╗
║                    🐕 Dog Breed Detection System              ║
║              狗狗品种检测系统 - 基于深度学习                      ║
╠════════════════════════════════════════════════════════════╣
║  Features:                                                    ║
║  • Deep CNN Architecture                                      ║
║  • Transfer Learning (MobileNetV2/ResNet50)                  ║
║  • Data Augmentation                                          ║
║  • Multi-level Feature Extraction                             ║
║  • Single & Batch Image Prediction                            ║
║  • Top-5 Confidence Results                                   ║
║  • 🆕 Multi-Dog Detection (YOLOv8)                            ║
║  • 🆕 Real-time Progress Bars (tqdm)                         ║
║  • 🆕 Dynamic Training Visualization                          ║
╚════════════════════════════════════════════════════════════╝
"""
    print(banner)


def main():
    """
    主程序入口 - 直接调用各模块核心函数，不修改sys.argv
    
    关键改进：
    1. 不再直接修改全局sys.argv，避免状态污染
    2. 使用argparse在本函数内解析参数
    3. 直接调用各模块的核心函数，传递明确的参数
    4. 保持与各模块独立命令行接口的兼容性
    """
    parser = argparse.ArgumentParser(
        description='Dog Breed Detection System - 狗狗品种检测系统',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # 子命令
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # ========== train命令 - 训练模型 ==========
    train_parser = subparsers.add_parser('train', help='Train the dog breed classification model')
    
    # 数据参数
    train_parser.add_argument('--train_dir', type=str, default=None,
                              help='Directory containing training images')
    train_parser.add_argument('--test_dir', type=str, default=None,
                              help='Directory containing test images')
    train_parser.add_argument('--validation_split', type=float, default=0.2,
                              help='Fraction of training data for validation (default: 0.2)')
    
    # 模型参数
    train_parser.add_argument('--model_type', type=str, default='transfer',
                              choices=['custom', 'transfer'],
                              help='Model type: custom CNN or transfer learning (default: transfer)')
    train_parser.add_argument('--base_model', type=str, default='mobilenetv2',
                              choices=['mobilenetv2', 'resnet50'],
                              help='Base model for transfer learning (default: mobilenetv2)')
    train_parser.add_argument('--no-finetune', action='store_true',
                              help='Disable fine-tuning for transfer learning')
    train_parser.add_argument('--finetune_layers', type=int, default=20,
                              help='Number of layers to unfreeze for fine-tuning (default: 20)')
    
    # 训练参数
    train_parser.add_argument('--epochs', type=int, default=None,
                              help='Number of training epochs')
    train_parser.add_argument('--batch_size', type=int, default=None,
                              help='Batch size for training')
    train_parser.add_argument('--learning_rate', type=float, default=None,
                              help='Initial learning rate')
    train_parser.add_argument('--dropout_rate', type=float, default=None,
                              help='Dropout rate for regularization')
    
    # 可视化参数
    train_parser.add_argument('--realtime-viz', action='store_true',
                              help='Enable real-time visualization window (requires GUI backend like Tkinter)')
    train_parser.add_argument('--no-viz', action='store_true',
                              help='Disable visualization completely (no plot saved)')
    
    # ========== predict命令 - 预测 ==========
    predict_parser = subparsers.add_parser('predict', help='Predict dog breed from images')
    predict_subparsers = predict_parser.add_subparsers(dest='predict_mode', help='Prediction mode')
    
    # --- 单张图片预测 ---
    single_parser = predict_subparsers.add_parser('single', help='Predict breed for a single image')
    single_parser.add_argument('image_path', type=str, help='Path to the input image')
    single_parser.add_argument('--model_path', type=str, default=None,
                               help='Path to the trained model (default: best_model.h5)')
    single_parser.add_argument('--classes_file', type=str, default=None,
                               help='Path to the classes file (default: classes.txt)')
    single_parser.add_argument('--top_k', type=int, default=5,
                               help='Number of top predictions to show (default: 5)')
    single_parser.add_argument('--no-detailed', action='store_true',
                               help='Hide detailed predictions')
    single_parser.add_argument('--visualize', action='store_true',
                               help='Visualize the prediction results')
    single_parser.add_argument('--visualize_output', type=str, default=None,
                               help='Path to save the visualization image')
    single_parser.add_argument('--multi_dog', action='store_true', default=False,
                               help='Enable multi-dog detection (detect multiple dogs in one image using YOLOv8)')
    
    # --- 批量预测 ---
    batch_parser = predict_subparsers.add_parser('batch', help='Predict breed for multiple images')
    batch_group = batch_parser.add_mutually_exclusive_group(required=True)
    batch_group.add_argument('--directory', type=str, help='Directory containing images to process')
    batch_group.add_argument('--images', type=str, nargs='+', help='List of image paths to process')
    batch_parser.add_argument('--model_path', type=str, default=None,
                              help='Path to the trained model (default: best_model.h5)')
    batch_parser.add_argument('--classes_file', type=str, default=None,
                              help='Path to the classes file (default: classes.txt)')
    batch_parser.add_argument('--top_k', type=int, default=5,
                              help='Number of top predictions to show (default: 5)')
    batch_parser.add_argument('--no-detailed', action='store_true',
                              help='Hide detailed predictions')
    batch_parser.add_argument('--visualize', action='store_true',
                              help='Visualize the prediction results')
    batch_parser.add_argument('--output_dir', type=str, default=None,
                              help='Directory to save visualization results')
    batch_parser.add_argument('--multi_dog', action='store_true', default=False,
                               help='Enable multi-dog detection (detect multiple dogs in one image using YOLOv8)')
    
    # ========== info命令 - 显示系统信息 ==========
    info_parser = subparsers.add_parser('info', help='Show system information and configuration')
    
    # 解析参数 - 注意：这里只解析本函数的参数，不影响其他模块
    args = parser.parse_args()
    
    # 打印横幅
    print_banner()
    
    # 处理命令
    if args.command == 'train':
        handle_train(args)
    elif args.command == 'predict':
        handle_predict(args)
    elif args.command == 'info':
        handle_info()
    else:
        parser.print_help()


def handle_train(args):
    """
    处理训练命令 - 直接调用train模块的核心函数，不修改sys.argv
    
    关键改进：
    1. 不再修改sys.argv，避免全局状态污染
    2. 直接导入并调用train.train_model()函数
    3. 传递明确的参数，而不是依赖全局的argparse结果
    """
    print("Starting training process...\n")
    
    # 重要：必须在导入train模块之前设置可视化配置
    # 因为train模块在导入时就会设置matplotlib后端
    import config
    
    # 处理可视化参数
    if args.no_viz:
        config.TRAIN_VISUALIZATION['save_enabled'] = False
        config.TRAIN_VISUALIZATION['realtime_enabled'] = False
        print("📊 Visualization: Disabled")
    elif args.realtime_viz:
        config.TRAIN_VISUALIZATION['realtime_enabled'] = True
        print("🖥️  Visualization: Real-time mode (window will appear)")
    else:
        print("📊 Visualization: Save-only mode (image saved after training)")
    
    # 现在可以安全导入train模块
    from train import train_model
    
    # 构建参数字典 - 使用明确的参数值，不依赖全局状态
    train_kwargs = {}
    
    # 只设置用户明确指定的参数，其他使用默认值
    if args.train_dir is not None:
        train_kwargs['train_dir'] = args.train_dir
    if args.test_dir is not None:
        train_kwargs['test_dir'] = args.test_dir
    if args.validation_split is not None:
        train_kwargs['validation_split'] = args.validation_split
    if args.model_type is not None:
        train_kwargs['model_type'] = args.model_type
    if args.base_model is not None:
        train_kwargs['base_model'] = args.base_model
    # 处理finetune参数：--no-finetune会设置args.no_finetune为True
    train_kwargs['finetune'] = not args.no_finetune
    if args.finetune_layers is not None:
        train_kwargs['finetune_layers'] = args.finetune_layers
    if args.epochs is not None:
        train_kwargs['epochs'] = args.epochs
    if args.batch_size is not None:
        train_kwargs['batch_size'] = args.batch_size
    if args.learning_rate is not None:
        train_kwargs['learning_rate'] = args.learning_rate
    if args.dropout_rate is not None:
        train_kwargs['dropout_rate'] = args.dropout_rate
    
    # 直接调用核心训练函数 - 不修改sys.argv，不污染全局状态
    result = train_model(**train_kwargs)
    
    return result


def handle_predict(args):
    """
    处理预测命令 - 直接调用predict模块的核心函数，不修改sys.argv
    
    关键改进：
    1. 不再修改sys.argv，避免全局状态污染
    2. 直接导入并调用predict模块的各个核心函数
    3. 传递明确的参数，而不是依赖全局的argparse结果
    """
    print("Starting prediction process...\n")
    
    # 延迟导入
    from predict import (
        predict_single_image_from_path,
        predict_images_from_list,
        predict_images_from_directory
    )
    
    # 构建通用参数字典
    common_kwargs = {}
    if args.model_path is not None:
        common_kwargs['model_path'] = args.model_path
    if args.classes_file is not None:
        common_kwargs['classes_file'] = args.classes_file
    if args.top_k is not None:
        common_kwargs['top_k'] = args.top_k
    # 处理detailed参数：--no-detailed会设置args.no_detailed为True
    common_kwargs['detailed'] = not args.no_detailed
    common_kwargs['visualize'] = args.visualize
    
    # 添加多狗检测参数
    if hasattr(args, 'multi_dog'):
        common_kwargs['multi_dog'] = args.multi_dog
        if args.multi_dog:
            print("🐕 Multi-dog detection mode enabled (using YOLOv8)")
    
    # 根据预测模式调用不同的核心函数
    if args.predict_mode == 'single':
        # 单张图片预测
        single_kwargs = common_kwargs.copy()
        if args.visualize_output is not None:
            single_kwargs['visualize_output'] = args.visualize_output
        
        # 直接调用核心函数 - 不修改sys.argv
        result = predict_single_image_from_path(
            image_path=args.image_path,
            **single_kwargs
        )
        return result
    
    elif args.predict_mode == 'batch':
        # 批量图片预测
        batch_kwargs = common_kwargs.copy()
        if args.output_dir is not None:
            batch_kwargs['output_dir'] = args.output_dir
        
        if args.directory is not None:
            # 从目录预测
            result = predict_images_from_directory(
                directory_path=args.directory,
                **batch_kwargs
            )
            return result
        
        elif args.images is not None:
            # 从图片列表预测
            result = predict_images_from_list(
                image_paths=args.images,
                **batch_kwargs
            )
            return result
    
    return None


def handle_info():
    """
    处理info命令 - 显示系统信息和配置
    """
    import config
    
    print("\n" + "="*60)
    print("System Information")
    print("="*60)
    
    print(f"\nProject Directory: {config.BASE_DIR}")
    print(f"\nData Directories:")
    print(f"  - Training: {config.TRAIN_DIR}")
    print(f"  - Validation: {config.VALID_DIR}")
    print(f"  - Test: {config.TEST_DIR}")
    
    print(f"\nModel Directories:")
    print(f"  - Models: {config.MODEL_DIR}")
    print(f"  - Best Model: {config.BEST_MODEL_PATH}")
    print(f"  - Classes File: {config.CLASSES_FILE}")
    
    print(f"\nTraining Configuration:")
    print(f"  - Image Size: {config.IMAGE_SIZE}")
    print(f"  - Batch Size: {config.BATCH_SIZE}")
    print(f"  - Epochs: {config.EPOCHS}")
    print(f"  - Learning Rate: {config.LEARNING_RATE}")
    print(f"  - Dropout Rate: {config.DROPOUT_RATE}")
    
    print(f"\nPrediction Configuration:")
    print(f"  - Top-K Predictions: {config.TOP_K}")
    
    print(f"\n🆕 Multi-Dog Detection Configuration (YOLOv8):")
    print(f"  - YOLO Model: {config.YOLO_MODEL_NAME}")
    print(f"  - Confidence Threshold: {config.YOLO_CONFIDENCE_THRESHOLD}")
    print(f"  - IOU Threshold: {config.YOLO_IOU_THRESHOLD}")
    print(f"  - Dog Class IDs (COCO): {config.DOG_CLASS_IDS}")
    print(f"  - Crop Padding: {config.DETECTION_CROP_PADDING * 100}%")
    
    print(f"\n🆕 Progress Bar Configuration:")
    print(f"  - Enabled: {config.PROGRESS_BAR['enabled']}")
    print(f"  - Color: {config.PROGRESS_BAR['colour']}")
    print(f"  - Unit: {config.PROGRESS_BAR['unit']}")
    
    print(f"\n🆕 Training Visualization Configuration:")
    viz_config = config.TRAIN_VISUALIZATION
    print(f"  - Real-time Mode: {viz_config.get('realtime_enabled', False)} (default: OFF)")
    print(f"  - Save Plot: {viz_config.get('save_enabled', True)}")
    print(f"  - Update Frequency: Every {viz_config.get('update_freq', 2)} epochs")
    print(f"  - Matplotlib Backend: {viz_config.get('matplotlib_backend', 'Agg')}")
    print(f"  - Image DPI: {viz_config.get('dpi', 300)}")
    print(f"\n  ⚠️  Real-time visualization requires GUI backend (TkAgg/Qt5Agg)")
    print(f"      Use --realtime-viz flag to enable (may conflict with tqdm in some environments)")
    
    print(f"\nData Augmentation Parameters:")
    for key, value in config.AUGMENTATION_PARAMS.items():
        print(f"  - {key}: {value}")
    
    print("\n" + "="*60)
    print("Usage Examples:")
    print("="*60)
    
    print("\n1. Train a model (default: save-only visualization):")
    print("   python main.py train --train_dir ./data/train --model_type transfer")
    print("   (With real-time progress bars, plot saved after training)")
    
    print("\n2. Train with real-time visualization window:")
    print("   python main.py train --train_dir ./data/train --realtime-viz")
    print("   (Requires GUI backend like Tkinter, may conflict with tqdm)")
    
    print("\n3. Train without any visualization:")
    print("   python main.py train --train_dir ./data/train --no-viz")
    
    print("\n4. Predict single image (single dog):")
    print("   python main.py predict single path/to/image.jpg --visualize")
    
    print("\n5. Predict single image (multi-dog detection):")
    print("   python main.py predict single path/to/image.jpg --multi_dog --visualize")
    print("   (Detects and identifies multiple dogs in one image using YOLOv8)")
    
    print("\n6. Predict batch images from directory:")
    print("   python main.py predict batch --directory ./data/test --output_dir ./output")
    
    print("\n" + "="*60)
    print("🆕 New Features Summary:")
    print("="*60)
    print("\n1. Multi-Dog Detection (--multi_dog):")
    print("   - Uses YOLOv8 to detect multiple dogs in a single image")
    print("   - Each detected dog is individually identified for breed")
    print("   - Shows bounding boxes and confidence for each dog")
    
    print("\n2. Real-time Progress Bars:")
    print("   - Training: Shows epoch and batch progress with tqdm")
    print("   - Prediction: Shows image processing progress")
    print("   - Multi-dog: Shows individual dog identification progress")
    
    print("\n3. Dynamic Training Visualization:")
    print("   - Real-time plotting of loss and accuracy curves")
    print("   - Updates every few epochs during training")
    print("   - Saves final visualization to models/ directory")
    
    print("\n" + "="*60)
    print("\n⚠️  Important Design Improvement:")
    print("   - This version no longer modifies sys.argv globally")
    print("   - All module functions are called with explicit parameters")
    print("   - No global state pollution between module calls")
    print("\n" + "="*60)


if __name__ == '__main__':
    main()
