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
║  • 🆕 Prediction History (SQLite)                             ║
║  • 🆕 User Feedback & Model Optimization                       ║
║  • 🆕 Breed Similarity Analysis (Cosine Similarity)           ║
║  • 🆕 Training Curve Visualization                             ║
║  • 🆕 Image Preprocessing Pipeline Visualization               ║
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
    
    # ========== history命令 - 预测历史记录管理 ==========
    history_parser = subparsers.add_parser('history', help='Manage prediction history')
    history_subparsers = history_parser.add_subparsers(dest='history_action', help='History actions')
    
    # --- history list - 列出历史记录 ---
    list_parser = history_subparsers.add_parser('list', help='List recent predictions')
    list_parser.add_argument('--limit', type=int, default=50,
                            help='Number of records to show (default: 50)')
    list_parser.add_argument('--breed', type=str, default=None,
                            help='Filter by predicted breed')
    list_parser.add_argument('--image', type=str, default=None,
                            help='Filter by image path (partial match)')
    
    # --- history show - 显示详细信息 ---
    show_parser = history_subparsers.add_parser('show', help='Show detailed prediction information')
    show_parser.add_argument('prediction_id', type=int, help='Prediction ID to show')
    
    # --- history search - 搜索历史 ---
    search_parser = history_subparsers.add_parser('search', help='Search prediction history')
    search_parser.add_argument('--breed', type=str, help='Search by breed')
    search_parser.add_argument('--image', type=str, help='Search by image path')
    search_parser.add_argument('--limit', type=int, default=100,
                                help='Maximum number of results (default: 100)')
    
    # ========== feedback命令 - 用户反馈管理 ==========
    feedback_parser = subparsers.add_parser('feedback', help='Manage user feedback for wrong predictions')
    feedback_subparsers = feedback_parser.add_subparsers(dest='feedback_action', help='Feedback actions')
    
    # --- feedback add - 添加反馈 ---
    add_parser = feedback_subparsers.add_parser('add', help='Add feedback for a wrong prediction')
    add_parser.add_argument('prediction_id', type=int, help='Prediction ID to feedback')
    add_parser.add_argument('--type', type=str, required=True,
                            choices=['wrong_breed', 'false_positive', 'false_negative', 'other'],
                            help='Feedback type')
    add_parser.add_argument('--correct_breed', type=str, default=None,
                            help='The correct breed (for wrong_breed type)')
    add_parser.add_argument('--comment', type=str, default=None,
                            help='Additional comment')
    add_parser.add_argument('--dog_index', type=int, default=0,
                            help='Which dog in the prediction (for multi-dog mode, default: 0)')
    
    # --- feedback list - 列出反馈 ---
    feedback_list_parser = feedback_subparsers.add_parser('list', help='List feedback records')
    feedback_list_parser.add_argument('--status', type=str, default=None,
                                      choices=['pending', 'reviewed', 'used_for_training', 'rejected'],
                                      help='Filter by status')
    feedback_list_parser.add_argument('--type', type=str, default=None,
                                      choices=['wrong_breed', 'false_positive', 'false_negative', 'other'],
                                      help='Filter by feedback type')
    feedback_list_parser.add_argument('--limit', type=int, default=50,
                                      help='Number of records to show (default: 50)')
    
    # --- feedback stats - 反馈统计 ---
    feedback_stats_parser = feedback_subparsers.add_parser('stats', help='Show feedback statistics')
    
    # --- feedback export - 导出反馈数据用于训练 ---
    export_parser = feedback_subparsers.add_parser('export', help='Export reviewed feedback for model retraining')
    export_parser.add_argument('--output_dir', type=str, default=None,
                                help='Directory to copy images (organized by breed)')
    export_parser.add_argument('--status', type=str, default='reviewed',
                                choices=['pending', 'reviewed', 'used_for_training', 'rejected'],
                                help='Status to export (default: reviewed)')
    
    # ========== compare命令 - 品种对比/相似度计算 ==========
    compare_parser = subparsers.add_parser('compare', help='Compare breeds/images using feature similarity')
    compare_subparsers = compare_parser.add_subparsers(dest='compare_action', help='Comparison actions')
    
    # --- compare two - 比较两张图片 ---
    two_parser = compare_subparsers.add_parser('two', help='Compare two images')
    two_parser.add_argument('image1', type=str, help='First image path')
    two_parser.add_argument('image2', type=str, help='Second image path')
    two_parser.add_argument('--model_path', type=str, default=None,
                           help='Path to the trained model')
    two_parser.add_argument('--save_plot', type=str, default=None,
                           help='Path to save the comparison plot')
    
    # ========== analyze命令 - 品种相似度分析 ==========
    analyze_parser = subparsers.add_parser('analyze', help='Analyze breed similarity from training data')
    analyze_parser.add_argument('--data_dir', type=str, default=config.TRAIN_DIR,
                               help='Directory containing training data (organized by breed)')
    analyze_parser.add_argument('--model_path', type=str, default=None,
                               help='Path to the trained model')
    analyze_parser.add_argument('--samples_per_breed', type=int, default=5,
                               help='Number of samples per breed (default: 5)')
    analyze_parser.add_argument('--top_confusing', type=int, default=10,
                               help='Number of most confusing pairs to show (default: 10)')
    analyze_parser.add_argument('--save_dir', type=str, default=None,
                               help='Directory to save analysis results and plots')
    
    # ========== plot-training命令 - 训练曲线可视化 ==========
    plot_parser = subparsers.add_parser('plot-training', help='Visualize training curves (loss/accuracy)')
    plot_parser.add_argument('--csv_path', type=str, default=None,
                            help='Path to training log CSV file (auto-detect latest if not specified)')
    plot_parser.add_argument('--model_dir', type=str, default=config.MODEL_DIR,
                            help='Directory containing model logs (for auto-detection)')
    plot_parser.add_argument('--save_path', type=str, default=None,
                            help='Path to save the plot')
    
    # ========== preprocess命令 - 图像预处理可视化 ==========
    preprocess_parser = subparsers.add_parser(
        'preprocess', 
        help='Visualize complete image preprocessing pipeline'
    )
    preprocess_parser.add_argument('image_path', type=str,
                                  help='Path to the input image')
    preprocess_parser.add_argument('--target_width', type=int, default=config.IMAGE_SIZE[0],
                                  help='Target image width (default: 224)')
    preprocess_parser.add_argument('--target_height', type=int, default=config.IMAGE_SIZE[1],
                                  help='Target image height (default: 224)')
    preprocess_parser.add_argument('--preprocess', type=str, default='mobilenet',
                                  choices=['mobilenet', 'resnet'],
                                  help='Preprocessing function type (default: mobilenet)')
    preprocess_parser.add_argument('--apply_augmentation', action='store_true', default=False,
                                  help='Apply data augmentation (for training visualization)')
    preprocess_parser.add_argument('--save_path', type=str, default=None,
                                  help='Path to save the visualization (auto-generated if not specified)')
    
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
    elif args.command == 'history':
        handle_history(args)
    elif args.command == 'feedback':
        handle_feedback(args)
    elif args.command == 'compare':
        handle_compare(args)
    elif args.command == 'analyze':
        handle_analyze(args)
    elif args.command == 'plot-training':
        handle_plot_training(args)
    elif args.command == 'preprocess':
        handle_preprocess(args)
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


def handle_history(args):
    """
    处理历史记录管理命令
    """
    print("📜 Prediction History Manager\n")
    
    # 延迟导入
    from history_manager import get_db_manager
    import config
    
    db = get_db_manager()
    
    if args.history_action == 'list':
        # 列出历史记录
        predictions = db.get_recent_predictions(limit=args.limit)
        
        if args.breed or args.image:
            # 使用搜索过滤
            predictions = db.search_predictions(
                breed=args.breed,
                image_path=args.image,
                limit=args.limit
            )
        
        if not predictions:
            print("No prediction history found.")
            return
        
        print("="*80)
        print(f"{'ID':<6} {'Time':<20} {'Breed':<20} {'Dogs':<6} {'Multi'}")
        print("="*80)
        
        for p in predictions:
            # 获取预测的品种（需要查询详细信息）
            details = db.get_prediction_details(p['id'])
            breed = 'N/A'
            if details and details.get('dog_predictions'):
                first_dog = details['dog_predictions'][0]
                breed = first_dog.get('predicted_breed', 'N/A')[:18]
            
            time_str = p['prediction_time'][:19] if p['prediction_time'] else 'N/A'
            multi = 'Yes' if p['multi_dog_enabled'] else 'No'
            
            print(f"{p['id']:<6} {time_str:<20} {breed:<20} {p['total_dogs_detected']:<6} {multi}")
        
        print("="*80)
        print(f"\nTotal: {len(predictions)} predictions")
        print(f"\nUse 'history show <ID>' to see detailed information")
        
    elif args.history_action == 'show':
        # 显示详细信息
        details = db.get_prediction_details(args.prediction_id)
        
        if not details:
            print(f"Prediction with ID {args.prediction_id} not found.")
            return
        
        print("="*80)
        print("Prediction Details")
        print("="*80)
        print(f"ID: {details['id']}")
        print(f"Time: {details['prediction_time']}")
        print(f"Image: {details['image_path']}")
        print(f"Model: {details['model_used']}")
        print(f"Multi-dog mode: {'Yes' if details['multi_dog_enabled'] else 'No'}")
        print(f"Total dogs detected: {details['total_dogs_detected']}")
        
        dogs = details.get('dog_predictions', [])
        if dogs:
            print(f"\n{'─'*80}")
            print(f"{'Dog #':<6} {'Predicted Breed':<25} {'Confidence':<12} {'Detection':<12}")
            print(f"{'─'*80}")
            
            for dog in dogs:
                idx = dog['dog_index'] + 1
                breed = dog['predicted_breed'][:22]
                conf = f"{dog['confidence']:.2%}" if dog['confidence'] else 'N/A'
                detect_conf = f"{dog['detection_confidence']:.2%}" if dog['detection_confidence'] else 'N/A'
                
                print(f"{idx:<6} {breed:<25} {conf:<12} {detect_conf:<12}")
                
                # 显示Top预测
                top_preds = dog.get('top_predictions', [])
                if top_preds and len(top_preds) > 1:
                    print(f"       Top {len(top_preds)} predictions:")
                    for pred in top_preds[:3]:  # 只显示前3个
                        breed_name = pred.get('breed', 'Unknown')[:20]
                        c = pred.get('confidence', 0)
                        print(f"         - {breed_name}: {c:.2%}")
        
        print("="*80)
        
    elif args.history_action == 'search':
        # 搜索历史记录
        predictions = db.search_predictions(
            breed=args.breed,
            image_path=args.image,
            limit=args.limit
        )
        
        if not predictions:
            print("No matching predictions found.")
            return
        
        print(f"\nFound {len(predictions)} matching predictions:")
        print("="*80)
        print(f"{'ID':<6} {'Time':<20} {'Image':<35}")
        print("="*80)
        
        for p in predictions:
            time_str = p['prediction_time'][:19] if p['prediction_time'] else 'N/A'
            image_name = os.path.basename(p['image_path'])[:32]
            print(f"{p['id']:<6} {time_str:<20} {image_name:<35}")
        
        print("="*80)


def handle_feedback(args):
    """
    处理用户反馈命令
    """
    print("📝 User Feedback Manager\n")
    
    # 延迟导入
    from history_manager import get_db_manager, add_user_feedback_from_prediction
    import config
    
    db = get_db_manager()
    
    if args.feedback_action == 'add':
        # 添加反馈
        # 验证参数
        if args.type == 'wrong_breed' and not args.correct_breed:
            print("Error: --correct_breed is required for 'wrong_breed' feedback type.")
            return
        
        # 添加反馈
        feedback_id = add_user_feedback_from_prediction(
            prediction_id=args.prediction_id,
            dog_index=args.dog_index,
            feedback_type=args.type,
            correct_breed=args.correct_breed,
            user_comment=args.comment
        )
        
        if feedback_id:
            print(f"✅ Feedback added successfully!")
            print(f"   Feedback ID: {feedback_id}")
            print(f"   Type: {config.FEEDBACK_TYPES.get(args.type, args.type)}")
            if args.correct_breed:
                print(f"   Correct Breed: {args.correct_breed}")
            print(f"\n   Status: pending (awaiting review)")
            print("\n   Use 'feedback list' to view all feedback")
            print("   Use 'feedback export' to export reviewed feedback for retraining")
        else:
            print("❌ Failed to add feedback. Please check if the prediction ID is valid.")
            
    elif args.feedback_action == 'list':
        # 列出反馈
        feedback_list = db.get_feedback(
            status=args.status,
            feedback_type=args.type,
            limit=args.limit
        )
        
        if not feedback_list:
            print("No feedback records found.")
            return
        
        print("="*90)
        print(f"{'ID':<6} {'Time':<20} {'Type':<15} {'Status':<15} {'Correct Breed':<20}")
        print("="*90)
        
        for f in feedback_list:
            time_str = f['feedback_time'][:19] if f['feedback_time'] else 'N/A'
            feedback_type = f['feedback_type']
            status = f['status']
            correct_breed = (f['correct_breed'] or 'N/A')[:18]
            
            print(f"{f['id']:<6} {time_str:<20} {feedback_type:<15} {status:<15} {correct_breed:<20}")
        
        print("="*90)
        print(f"\nTotal: {len(feedback_list)} feedback records")
        
        # 显示待处理数量
        pending_count = db.get_pending_feedback_count()
        if pending_count > 0:
            print(f"\n⚠️  Pending review: {pending_count} feedback records")
            
    elif args.feedback_action == 'stats':
        # 显示统计信息
        stats = db.get_feedback_statistics()
        
        print("="*60)
        print("Feedback Statistics")
        print("="*60)
        
        print(f"\nTotal Feedback: {stats.get('total', 0)}")
        
        # 按状态统计
        by_status = stats.get('by_status', {})
        if by_status:
            print(f"\nBy Status:")
            for status, count in by_status.items():
                status_name = config.FEEDBACK_STATUS.get(status, status)
                print(f"   - {status_name}: {count}")
        
        # 按类型统计
        by_type = stats.get('by_type', {})
        if by_type:
            print(f"\nBy Type:")
            for f_type, count in by_type.items():
                type_name = config.FEEDBACK_TYPES.get(f_type, f_type)
                print(f"   - {type_name}: {count}")
        
        # 待处理数量
        pending_count = db.get_pending_feedback_count()
        print(f"\n⚠️  Pending Review: {pending_count}")
        print("="*60)
        
    elif args.feedback_action == 'export':
        # 导出反馈数据
        print(f"Exporting feedback with status: {args.status}")
        
        if args.output_dir:
            print(f"Output directory: {args.output_dir}")
            os.makedirs(args.output_dir, exist_ok=True)
        
        training_data = db.export_feedback_for_training(
            status_filter=args.status,
            output_dir=args.output_dir
        )
        
        if not training_data:
            print("No feedback data exported.")
            return
        
        # 显示导出结果
        print("\n" + "="*60)
        print("Export Results")
        print("="*60)
        
        total_samples = 0
        for breed, images in training_data.items():
            count = len(images)
            total_samples += count
            print(f"   {breed}: {count} samples")
        
        print(f"\nTotal: {total_samples} samples from {len(training_data)} breeds")
        
        if args.output_dir:
            print(f"\nImages organized by breed in: {args.output_dir}")
        
        print("\nYou can now use this data for model retraining.")
        print("Use 'train' command with appropriate data directories.")
        print("="*60)


def handle_compare(args):
    """
    处理品种对比命令
    """
    print("🔍 Breed Comparison & Similarity Analysis\n")
    
    # 延迟导入
    from analysis import compare_two_breeds, FeatureExtractor, Visualizer
    import config
    
    if args.compare_action == 'two':
        # 比较两张图片
        print(f"Comparing images:")
        print(f"  Image 1: {args.image1}")
        print(f"  Image 2: {args.image2}")
        print()
        
        # 执行对比
        result = compare_two_breeds(
            image_path1=args.image1,
            image_path2=args.image2,
            model_path=args.model_path,
            save_plot=args.save_plot
        )
        
        # 显示结果
        print("="*70)
        print("Comparison Results")
        print("="*70)
        
        print(f"\nImage 1:")
        print(f"  Path: {result['image1']['path']}")
        print(f"  Predicted Breed: {result['image1']['predicted_breed']}")
        print(f"  Confidence: {result['image1']['confidence']:.2%}")
        
        print(f"\nImage 2:")
        print(f"  Path: {result['image2']['path']}")
        print(f"  Predicted Breed: {result['image2']['predicted_breed']}")
        print(f"  Confidence: {result['image2']['confidence']:.2%}")
        
        print(f"\n{'─'*70}")
        print(f"Cosine Similarity: {result['cosine_similarity']:.4f}")
        print(f"Similarity Level: {result['similarity_level']}")
        print("="*70)
        
        # 解释相似度
        similarity = result['cosine_similarity']
        if similarity >= 0.9:
            print("\n💡 Interpretation: These images are VERY similar.")
            print("   The model considers them almost identical in feature space.")
        elif similarity >= 0.7:
            print("\n💡 Interpretation: These images are HIGHLY similar.")
            print("   The model considers them to be of the same or very similar breeds.")
        elif similarity >= 0.5:
            print("\n💡 Interpretation: These images are MODERATELY similar.")
            print("   There may be some shared features but also significant differences.")
        elif similarity >= 0.3:
            print("\n💡 Interpretation: These images are SLIGHTLY similar.")
            print("   Some basic features may be shared (e.g., both are dogs).")
        else:
            print("\n💡 Interpretation: These images are NOT similar.")
            print("   The model considers them to be quite different.")
        
        if args.save_plot:
            print(f"\n📊 Comparison plot saved to: {args.save_plot}")


def handle_analyze(args):
    """
    处理品种相似度分析命令
    """
    print("📊 Breed Similarity Analysis\n")
    
    # 延迟导入
    from analysis import analyze_breed_similarity, Visualizer, BreedComparator, FeatureExtractor
    import config
    
    print(f"Configuration:")
    print(f"  Data Directory: {args.data_dir}")
    print(f"  Samples per Breed: {args.samples_per_breed}")
    print(f"  Top Confusing Pairs to Show: {args.top_confusing}")
    if args.save_dir:
        print(f"  Save Directory: {args.save_dir}")
    print()
    
    # 执行分析
    result = analyze_breed_similarity(
        data_dir=args.data_dir,
        model_path=args.model_path,
        samples_per_breed=args.samples_per_breed,
        top_confusing=args.top_confusing,
        save_dir=args.save_dir
    )
    
    # 显示结果
    print("="*70)
    print("Analysis Results")
    print("="*70)
    
    print(f"\nTotal breeds analyzed: {result['breed_count']}")
    
    # 显示最混淆的品种对
    confusing_pairs = result['most_confusing_pairs']
    if confusing_pairs:
        print(f"\n⚠️  Most Confusing Breed Pairs (Top {len(confusing_pairs)}):")
        print("   (Higher similarity = more likely to be confused)")
        print("-"*70)
        print(f"{'#':<3} {'Breed Pair':<40} {'Similarity':<15}")
        print("-"*70)
        
        for i, (breed1, breed2, sim) in enumerate(confusing_pairs, 1):
            pair_str = f"{breed1} vs {breed2}"
            print(f"{i:<3} {pair_str:<40} {sim:.4f}")
        
        print("-"*70)
        
        # 解释
        if confusing_pairs:
            top_sim = confusing_pairs[0][2]
            if top_sim >= 0.85:
                print(f"\n🚨 Critical: The most similar pair has {top_sim:.2%} similarity!")
                print("   These breeds are likely to be frequently confused by the model.")
                print("   Consider collecting more training data for these breeds.")
            elif top_sim >= 0.7:
                print(f"\n⚠️ Warning: The most similar pair has {top_sim:.2%} similarity.")
                print("   Monitor these breeds for potential misclassifications.")
    
    # 显示保存的文件
    if 'saved_files' in result:
        print(f"\n📁 Saved Files:")
        for name, path in result['saved_files'].items():
            print(f"   - {name}: {path}")
    
    print("\n" + "="*70)


def handle_plot_training(args):
    """
    处理训练曲线可视化命令
    """
    print("📈 Training History Visualization\n")
    
    # 延迟导入
    from analysis import plot_training_history, Visualizer
    import config
    
    # 确定CSV路径
    if args.csv_path:
        print(f"Using specified CSV: {args.csv_path}")
    else:
        print(f"Auto-detecting latest training log from: {args.model_dir}")
    
    print()
    
    try:
        # 执行绘图
        save_path = plot_training_history(
            csv_path=args.csv_path,
            model_dir=args.model_dir,
            save_path=args.save_path
        )
        
        print("="*70)
        print("Training History Plot Generated Successfully!")
        print("="*70)
        print(f"\nPlot saved to: {save_path}")
        print(f"\n📊 What the plot shows:")
        print("   1. Loss Curve: Training and validation loss over epochs")
        print("      - Decreasing loss = model is learning")
        print("      - Validation loss increasing = possible overfitting")
        print("")
        print("   2. Accuracy Curve: Training and validation accuracy over epochs")
        print("      - Increasing accuracy = model is improving")
        print("      - Training accuracy >> validation accuracy = overfitting")
        print("")
        print("   3. Top-5 Accuracy Curve: Top-5 prediction accuracy")
        print("      - Useful for multi-class classification problems")
        print("="*70)
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("\n💡 Suggestions:")
        print("   1. Train a model first using 'train' command")
        print("   2. Or specify a CSV file path with --csv_path")
        print("   3. Check if the model directory exists and contains training logs")
    except Exception as e:
        print(f"❌ Error generating plot: {e}")


def handle_preprocess(args):
    """
    处理图像预处理可视化命令
    """
    print("🖼️  Image Preprocessing Pipeline Visualization\n")
    
    # 延迟导入
    from preprocess_visualizer import visualize_preprocessing, PreprocessVisualizer, ImagePreprocessor
    import config
    
    # 显示配置
    target_size = (args.target_height, args.target_width)
    print(f"Configuration:")
    print(f"  Input Image: {args.image_path}")
    print(f"  Target Size: {args.target_width}x{args.target_height}")
    print(f"  Preprocessing: {args.preprocess}")
    print(f"  Apply Augmentation: {args.apply_augmentation}")
    if args.save_path:
        print(f"  Save Path: {args.save_path}")
    print()
    
    try:
        # 首先执行预处理并显示详细信息
        print("="*70)
        print("Preprocessing Steps")
        print("="*70)
        
        # 创建预处理器
        preprocessor = ImagePreprocessor(
            target_size=target_size,
            preprocess_function=args.preprocess
        )
        
        # 执行完整预处理
        steps = preprocessor.process_full_pipeline(
            image_path=args.image_path,
            apply_augmentation=args.apply_augmentation
        )
        
        # 显示各步骤详细信息
        step_order = ['original', 'resize', 'crop']
        if args.apply_augmentation:
            step_order.append('augmentation')
        step_order.append('normalize')
        
        for step_name in step_order:
            step_data = steps[step_name]
            print(f"\n📌 Step: {step_data['step_name']}")
            print("-" * 60)
            print(f"  Description:")
            for line in step_data['description'].split('\n'):
                print(f"    {line}")
            print(f"\n  Dimensions: {step_data['width']}x{step_data['height']}")
            
            # 显示像素统计
            stats = step_data['pixel_stats']
            print(f"\n  Pixel Statistics:")
            print(f"    Min: {stats['min']:.2f}")
            print(f"    Max: {stats['max']:.2f}")
            print(f"    Mean: {stats['mean']:.2f}")
            print(f"    Std: {stats['std']:.2f}")
        
        # 显示模型输入张量信息
        if 'model_input_tensor' in steps['normalize']:
            tensor = steps['normalize']['model_input_tensor']
            print(f"\n{'='*70}")
            print("Model Input Tensor")
            print("="*70)
            print(f"  Shape: {tensor.shape}")
            print(f"  Data Type: {tensor.dtype}")
            print(f"  Value Range: [{np.min(tensor):.4f}, {np.max(tensor):.4f}]")
            print(f"  Mean: {np.mean(tensor):.4f}")
            print(f"  Std: {np.std(tensor):.4f}")
        
        # 执行可视化
        print(f"\n{'='*70}")
        print("Generating Visualization...")
        print("="*70)
        
        save_path = visualize_preprocessing(
            image_path=args.image_path,
            target_size=target_size,
            preprocess_function=args.preprocess,
            apply_augmentation=args.apply_augmentation,
            save_path=args.save_path
        )
        
        print(f"\n✅ Visualization completed successfully!")
        print(f"\n📊 Visualization saved to: {save_path}")
        print(f"\n💡 What the visualization shows:")
        print("   1. Original Image: Raw input image with original dimensions")
        print("   2. Resized Image: Image resized while maintaining aspect ratio")
        print("   3. Cropped Image: Center-cropped to target dimensions")
        if args.apply_augmentation:
            print("   4. Augmented Image: With random augmentations applied")
        print("   5. Normalized Image: Pixels scaled to model input range")
        print("")
        print("   Annotation Row:")
        print("   - Blue rectangle: Target aspect ratio region")
        print("   - Shows how the image would be cropped")
        print("")
        print("   Histogram Row:")
        print("   - Compares pixel value distributions across steps")
        print("   - Shows how normalization changes pixel values")
        print("="*70)
        
    except FileNotFoundError as e:
        print(f"❌ Error: {e}")
        print("\n💡 Suggestions:")
        print("   1. Check that the image file exists")
        print("   2. Verify the image path is correct")
        print("   3. Supported formats: JPG, PNG, BMP")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"❌ Error during preprocessing visualization: {e}")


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
