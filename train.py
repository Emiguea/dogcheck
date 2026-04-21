import os
import argparse
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    CSVLogger
)
from tensorflow.keras.optimizers import Adam
import matplotlib.pyplot as plt

import config
from data_loader import DataLoader
from model import DogBreedModel


def plot_training_history(history, save_path: str = None):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    # 准确率
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    # 损失
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
    # Top-K准确率
    if 'top_k_categorical_accuracy' in history.history:
        axes[2].plot(history.history['top_k_categorical_accuracy'], label='Training Top-5 Accuracy')
        axes[2].plot(history.history['val_top_k_categorical_accuracy'], label='Validation Top-5 Accuracy')
        axes[2].set_title('Top-5 Accuracy')
        axes[2].set_xlabel('Epoch')
        axes[2].set_ylabel('Accuracy')
        axes[2].legend()
        axes[2].grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Training history plot saved to: {save_path}")
    
    plt.close()


def train_model(
    train_dir: str = config.TRAIN_DIR,
    test_dir: str = None,
    validation_split: float = 0.2,
    model_type: str = 'transfer',
    base_model: str = 'mobilenetv2',
    finetune: bool = True,
    finetune_layers: int = 20,
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    dropout_rate: float = config.DROPOUT_RATE,
    image_size: tuple = config.IMAGE_SIZE
) -> Dict[str, Any]:
    """
    核心训练函数 - 可被其他模块直接调用，不依赖sys.argv
    
    Args:
        train_dir: 训练数据目录
        test_dir: 测试数据目录（可选）
        validation_split: 验证集比例
        model_type: 模型类型 ('custom' 或 'transfer')
        base_model: 迁移学习基础模型 ('mobilenetv2' 或 'resnet50')
        finetune: 是否进行微调
        finetune_layers: 微调的层数
        epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        dropout_rate: Dropout率
        image_size: 图像尺寸
    
    Returns:
        包含训练结果的字典
    """
    # 确保目录存在
    config.ensure_dirs()
    
    # 创建时间戳用于保存文件
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # 初始化数据加载器
    data_loader = DataLoader(
        image_size=image_size,
        batch_size=batch_size
    )
    
    # 加载训练和验证数据
    print("\nLoading training and validation data...")
    train_generator, val_generator = data_loader.create_train_generator(
        train_dir=train_dir,
        validation_split=validation_split
    )
    
    num_classes = data_loader.num_classes
    print(f"Number of classes: {num_classes}")
    print(f"Training samples: {train_generator.samples}")
    print(f"Validation samples: {val_generator.samples}")
    
    # 初始化模型
    print("\nBuilding model...")
    dog_model = DogBreedModel(
        input_shape=(*image_size, 3),
        num_classes=num_classes,
        learning_rate=learning_rate,
        dropout_rate=dropout_rate
    )
    
    # 选择模型类型
    if model_type == 'transfer':
        model = dog_model.build_transfer_learning_model(base_model_name=base_model)
        print(f"Using transfer learning with {base_model}")
    else:
        model = dog_model.build_custom_cnn()
        print("Using custom CNN model")
    
    # 编译模型
    model = dog_model.compile_model(model)
    model.summary()
    
    # 创建回调函数
    callbacks = []
    
    # 模型检查点
    checkpoint_path = os.path.join(config.MODEL_DIR, f'checkpoint_{timestamp}.h5')
    checkpoint = ModelCheckpoint(
        checkpoint_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=1
    )
    callbacks.append(checkpoint)
    
    # 早停
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=1
    )
    callbacks.append(early_stopping)
    
    # 学习率衰减
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=1
    )
    callbacks.append(reduce_lr)
    
    # CSV日志
    csv_logger = CSVLogger(
        os.path.join(config.MODEL_DIR, f'training_log_{timestamp}.csv')
    )
    callbacks.append(csv_logger)
    
    # 训练历史
    history = None
    
    # 第一阶段训练（如果是迁移学习且需要微调）
    if model_type == 'transfer' and finetune:
        print("\n" + "="*50)
        print("Phase 1: Training top layers only")
        print("="*50)
        
        # 第一阶段训练
        history_phase1 = model.fit(
            train_generator,
            epochs=epochs // 2,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        # 第二阶段：微调
        print("\n" + "="*50)
        print("Phase 2: Fine-tuning with lower learning rate")
        print("="*50)
        
        # 解冻基础模型的最后几层
        dog_model.unfreeze_base_model(layers_to_unfreeze=finetune_layers)
        
        # 使用更低的学习率重新编译
        model.compile(
            optimizer=Adam(learning_rate=learning_rate / 10),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        # 第二阶段训练
        history_phase2 = model.fit(
            train_generator,
            epochs=epochs,
            initial_epoch=epochs // 2,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
        
        # 合并训练历史
        history = type('obj', (object,), {
            'history': {
                k: history_phase1.history.get(k, []) + history_phase2.history.get(k, [])
                for k in set(list(history_phase1.history.keys()) + list(history_phase2.history.keys()))
            }
        })
    else:
        # 单阶段训练
        print("\nStarting training...")
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=1
        )
    
    # 保存最终模型
    final_model_path = os.path.join(config.MODEL_DIR, f'model_{timestamp}.h5')
    dog_model.save_model(final_model_path)
    
    # 同时保存为best_model.h5方便使用
    best_model_path = config.BEST_MODEL_PATH
    dog_model.save_model(best_model_path)
    
    # 绘制训练历史
    plot_path = os.path.join(config.MODEL_DIR, f'training_history_{timestamp}.png')
    plot_training_history(history, save_path=plot_path)
    
    # 测试集评估结果
    test_results = None
    
    # 在测试集上评估（如果有）
    if test_dir and os.path.exists(test_dir):
        print("\nEvaluating on test set...")
        test_generator = data_loader.create_test_generator(test_dir=test_dir)
        test_loss, test_acc, test_top5_acc = model.evaluate(test_generator, verbose=1)
        test_results = {
            'loss': test_loss,
            'accuracy': test_acc,
            'top5_accuracy': test_top5_acc
        }
        print(f"\nTest Results:")
        print(f"  Loss: {test_loss:.4f}")
        print(f"  Accuracy: {test_acc:.4f}")
        print(f"  Top-5 Accuracy: {test_top5_acc:.4f}")
    
    print("\n" + "="*50)
    print("Training completed!")
    print("="*50)
    print(f"Final model saved to: {final_model_path}")
    print(f"Best model saved to: {best_model_path}")
    
    # 返回训练结果
    return {
        'final_model_path': final_model_path,
        'best_model_path': best_model_path,
        'checkpoint_path': checkpoint_path,
        'plot_path': plot_path,
        'timestamp': timestamp,
        'num_classes': num_classes,
        'history': history.history if hasattr(history, 'history') else None,
        'test_results': test_results
    }


def main():
    """
    命令行入口函数 - 仅用于直接运行train.py时使用
    """
    parser = argparse.ArgumentParser(description='Train a dog breed classification model')
    
    # 数据参数
    parser.add_argument('--train_dir', type=str, default=config.TRAIN_DIR,
                        help='Directory containing training images')
    parser.add_argument('--test_dir', type=str, default=config.TEST_DIR,
                        help='Directory containing test images')
    parser.add_argument('--validation_split', type=float, default=0.2,
                        help='Fraction of training data to use for validation')
    
    # 模型参数
    parser.add_argument('--model_type', type=str, default='transfer',
                        choices=['custom', 'transfer'],
                        help='Type of model to use: custom CNN or transfer learning')
    parser.add_argument('--base_model', type=str, default='mobilenetv2',
                        choices=['mobilenetv2', 'resnet50'],
                        help='Base model for transfer learning')
    parser.add_argument('--finetune', action='store_true', default=True,
                        help='Whether to fine-tune the transfer learning model')
    parser.add_argument('--no-finetune', action='store_false', dest='finetune',
                        help='Disable fine-tuning')
    parser.add_argument('--finetune_layers', type=int, default=20,
                        help='Number of layers to unfreeze for fine-tuning')
    
    # 训练参数
    parser.add_argument('--epochs', type=int, default=config.EPOCHS,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=config.LEARNING_RATE,
                        help='Initial learning rate')
    parser.add_argument('--dropout_rate', type=float, default=config.DROPOUT_RATE,
                        help='Dropout rate for regularization')
    
    args = parser.parse_args()
    
    # 调用核心训练函数
    train_model(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        validation_split=args.validation_split,
        model_type=args.model_type,
        base_model=args.base_model,
        finetune=args.finetune,
        finetune_layers=args.finetune_layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        dropout_rate=args.dropout_rate
    )


if __name__ == '__main__':
    main()
