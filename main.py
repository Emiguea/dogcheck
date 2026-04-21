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
╚════════════════════════════════════════════════════════════╝
"""
    print(banner)


def main():
    parser = argparse.ArgumentParser(
        description='Dog Breed Detection System - 狗狗品种检测系统',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # 子命令
    subparsers = parser.add_subparsers(dest='command', help='Available commands')
    
    # train命令 - 训练模型
    train_parser = subparsers.add_parser('train', help='Train the dog breed classification model')
    train_parser.add_argument('--train_dir', type=str, default=None,
                              help='Directory containing training images')
    train_parser.add_argument('--test_dir', type=str, default=None,
                              help='Directory containing test images')
    train_parser.add_argument('--validation_split', type=float, default=0.2,
                              help='Fraction of training data for validation (default: 0.2)')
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
    train_parser.add_argument('--epochs', type=int, default=None,
                              help='Number of training epochs')
    train_parser.add_argument('--batch_size', type=int, default=None,
                              help='Batch size for training')
    train_parser.add_argument('--learning_rate', type=float, default=None,
                              help='Initial learning rate')
    train_parser.add_argument('--dropout_rate', type=float, default=None,
                              help='Dropout rate for regularization')
    
    # predict命令 - 预测
    predict_parser = subparsers.add_parser('predict', help='Predict dog breed from images')
    predict_subparsers = predict_parser.add_subparsers(dest='predict_mode', help='Prediction mode')
    
    # 单张图片预测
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
    
    # 批量预测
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
    
    # info命令 - 显示系统信息
    info_parser = subparsers.add_parser('info', help='Show system information and configuration')
    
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
    print("Starting training process...\n")
    
    # 导入训练模块
    import config
    
    # 构建命令行参数传递给train.py
    sys.argv = ['train.py']
    
    if args.train_dir:
        sys.argv.extend(['--train_dir', args.train_dir])
    if args.test_dir:
        sys.argv.extend(['--test_dir', args.test_dir])
    if args.validation_split:
        sys.argv.extend(['--validation_split', str(args.validation_split)])
    if args.model_type:
        sys.argv.extend(['--model_type', args.model_type])
    if args.base_model:
        sys.argv.extend(['--base_model', args.base_model])
    if args.no_finetune:
        sys.argv.append('--no-finetune')
    else:
        sys.argv.append('--finetune')
    if args.finetune_layers:
        sys.argv.extend(['--finetune_layers', str(args.finetune_layers)])
    if args.epochs:
        sys.argv.extend(['--epochs', str(args.epochs)])
    if args.batch_size:
        sys.argv.extend(['--batch_size', str(args.batch_size)])
    if args.learning_rate:
        sys.argv.extend(['--learning_rate', str(args.learning_rate)])
    if args.dropout_rate:
        sys.argv.extend(['--dropout_rate', str(args.dropout_rate)])
    
    # 执行训练
    from train import main as train_main
    train_main()


def handle_predict(args):
    print("Starting prediction process...\n")
    
    # 构建命令行参数传递给predict.py
    if args.predict_mode == 'single':
        sys.argv = ['predict.py', 'single', args.image_path]
        if args.model_path:
            sys.argv.extend(['--model_path', args.model_path])
        if args.classes_file:
            sys.argv.extend(['--classes_file', args.classes_file])
        if args.top_k:
            sys.argv.extend(['--top_k', str(args.top_k)])
        if not args.no_detailed:
            sys.argv.append('--detailed')
        if args.visualize:
            sys.argv.append('--visualize')
        if args.visualize_output:
            sys.argv.extend(['--visualize_output', args.visualize_output])
    
    elif args.predict_mode == 'batch':
        sys.argv = ['predict.py', 'batch']
        if args.directory:
            sys.argv.extend(['--directory', args.directory])
        elif args.images:
            sys.argv.extend(['--images'] + args.images)
        if args.model_path:
            sys.argv.extend(['--model_path', args.model_path])
        if args.classes_file:
            sys.argv.extend(['--classes_file', args.classes_file])
        if args.top_k:
            sys.argv.extend(['--top_k', str(args.top_k)])
        if not args.no_detailed:
            sys.argv.append('--detailed')
        if args.visualize:
            sys.argv.append('--visualize')
        if args.output_dir:
            sys.argv.extend(['--output_dir', args.output_dir])
    
    # 执行预测
    from predict import main as predict_main
    predict_main()


def handle_info():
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
    
    print(f"\nData Augmentation Parameters:")
    for key, value in config.AUGMENTATION_PARAMS.items():
        print(f"  - {key}: {value}")
    
    print("\n" + "="*60)
    print("Usage Examples:")
    print("="*60)
    print("\n1. Train a model:")
    print("   python main.py train --train_dir ./data/train --model_type transfer")
    print("\n2. Predict single image:")
    print("   python main.py predict single path/to/image.jpg --visualize")
    print("\n3. Predict batch images from directory:")
    print("   python main.py predict batch --directory ./data/test --output_dir ./output")
    print("\n" + "="*60)


if __name__ == '__main__':
    main()
