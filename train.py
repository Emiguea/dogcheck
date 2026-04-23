import os
import argparse
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    CSVLogger, Callback
)
from tensorflow.keras.optimizers import Adam
from tqdm import tqdm

import config
from data_loader import DataLoader
from model import DogBreedModel


def safe_write(msg: str):
    """
    安全地写入终端输出，不破坏tqdm进度条
    
    Args:
        msg: 要显示的消息
    """
    tqdm.write(msg)


# ============================================================================
# matplotlib设置 - 使用非GUI后端，完全避免阻塞
# ============================================================================
# 重要：必须在导入pyplot之前设置后端
# 使用Agg后端（非GUI），这样plt.show()和plt.pause()都不会阻塞

import matplotlib
matplotlib.use('Agg')  # 强制使用非GUI后端，完全避免阻塞

# 现在可以安全导入pyplot
import matplotlib.pyplot as plt


class SimpleTrainingMonitor(Callback):
    """
    简单的训练监控回调 - 只做进度显示和数据收集
    
    设计原则：
    1. 只使用一个进度条，避免多层进度条冲突
    2. 不使用任何实时可视化，只收集数据
    3. 训练结束后才保存图像（使用Agg后端，不会弹出窗口）
    4. 所有输出使用tqdm.write()避免破坏进度条
    """
    
    def __init__(
        self,
        total_epochs: int,
        save_path: str = None
    ):
        """
        初始化训练监控器
        
        Args:
            total_epochs: 总训练轮数
            save_path: 可视化图像保存路径（训练结束后保存）
        """
        super().__init__()
        self.total_epochs = total_epochs
        self.save_path = save_path
        
        # 进度条
        self.pbar = None
        
        # 数据收集
        self.train_loss = []
        self.val_loss = []
        self.train_acc = []
        self.val_acc = []
        self.train_top5 = []
        self.val_top5 = []
        
    def on_train_begin(self, logs=None):
        """训练开始时调用"""
        safe_write("\n" + "="*60)
        safe_write("🚀 Starting Model Training")
        safe_write("="*60)
        safe_write(f"Total epochs: {self.total_epochs}")
        
        if self.save_path:
            safe_write("Visualization: Will save plot after training (no real-time window)")
        else:
            safe_write("Visualization: Disabled")
            
        safe_write("="*60 + "\n")
        
        # 创建单个进度条（只有epoch级别，避免多层冲突）
        self.pbar = tqdm(
            total=self.total_epochs,
            desc="Training",
            unit="epoch",
            leave=True,
            ncols=config.PROGRESS_BAR['ncols'],
            colour=config.PROGRESS_BAR['colour']
        )
        
    def on_epoch_begin(self, epoch, logs=None):
        """每个epoch开始时调用"""
        self.current_epoch = epoch
        
    def on_batch_end(self, batch, logs=None):
        """每个batch结束时调用"""
        # 注意：不创建batch级别的进度条
        # 只更新主进度条的后缀信息
        if self.pbar is not None and logs:
            metrics = []
            for key in ['loss', 'accuracy']:
                if key in logs:
                    metrics.append(f"{key}: {logs[key]:.4f}")
            if metrics:
                self.pbar.set_postfix_str(" | ".join(metrics))
                
    def on_epoch_end(self, epoch, logs=None):
        """每个epoch结束时调用"""
        # 更新进度条
        if self.pbar is not None:
            self.pbar.update(1)
            
            # 更新进度条后缀
            if logs:
                metrics = []
                for key in ['loss', 'accuracy', 'val_loss', 'val_accuracy']:
                    if key in logs:
                        metrics.append(f"{key}: {logs[key]:.4f}")
                if metrics:
                    self.pbar.set_postfix_str(" | ".join(metrics))
        
        # 收集可视化数据
        if logs:
            if 'loss' in logs:
                self.train_loss.append(logs['loss'])
            if 'val_loss' in logs:
                self.val_loss.append(logs['val_loss'])
            if 'accuracy' in logs:
                self.train_acc.append(logs['accuracy'])
            if 'val_accuracy' in logs:
                self.val_acc.append(logs['val_accuracy'])
            if 'top_k_categorical_accuracy' in logs:
                self.train_top5.append(logs['top_k_categorical_accuracy'])
            if 'val_top_k_categorical_accuracy' in logs:
                self.val_top5.append(logs['val_top_k_categorical_accuracy'])
        
        # 显示epoch摘要
        safe_write(f"\n📊 Epoch {epoch+1}/{self.total_epochs} Summary:")
        if logs:
            for key in ['loss', 'accuracy', 'top_k_categorical_accuracy']:
                if key in logs:
                    safe_write(f"   Train {key}: {logs[key]:.4f}")
            for key in ['val_loss', 'val_accuracy', 'val_top_k_categorical_accuracy']:
                if key in logs:
                    safe_write(f"   Valid {key}: {logs[key]:.4f}")
                    
    def save_final_plot(self):
        """
        训练结束后保存可视化图像
        
        重要：使用Agg后端，不会弹出任何窗口，也不会阻塞
        """
        if self.save_path is None:
            return
            
        # 确保目录存在
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        
        try:
            # 创建图形（使用Agg后端，不会弹出窗口）
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle('Training Progress', fontsize=14, fontweight='bold')
            
            epochs = range(1, len(self.train_loss) + 1)
            
            # 子图1: 损失
            ax = axes[0]
            if self.train_loss:
                ax.plot(epochs, self.train_loss, 'b-', label='Training Loss', linewidth=2)
            if self.val_loss:
                ax.plot(epochs, self.val_loss, 'r-', label='Validation Loss', linewidth=2)
            ax.set_title('Model Loss', fontsize=12, fontweight='bold')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Loss')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # 子图2: 准确率
            ax = axes[1]
            if self.train_acc:
                ax.plot(epochs, self.train_acc, 'b-', label='Training Accuracy', linewidth=2)
            if self.val_acc:
                ax.plot(epochs, self.val_acc, 'r-', label='Validation Accuracy', linewidth=2)
            ax.set_title('Model Accuracy', fontsize=12, fontweight='bold')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Accuracy')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 1)
            
            # 子图3: Top-5准确率
            ax = axes[2]
            if self.train_top5:
                ax.plot(epochs, self.train_top5, 'b-', label='Training Top-5', linewidth=2)
            if self.val_top5:
                ax.plot(epochs, self.val_top5, 'r-', label='Validation Top-5', linewidth=2)
            ax.set_title('Top-5 Accuracy', fontsize=12, fontweight='bold')
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Accuracy')
            ax.legend()
            ax.grid(True, alpha=0.3)
            ax.set_ylim(0, 1)
            
            fig.tight_layout()
            
            # 保存图像（使用Agg后端，不会弹出窗口）
            dpi = config.TRAIN_VISUALIZATION.get('dpi', 300)
            plt.savefig(self.save_path, dpi=dpi, bbox_inches='tight')
            safe_write(f"\n📈 Training visualization saved to: {self.save_path}")
            safe_write("   (No window will pop up - using non-GUI backend)")
            
            # 清理
            plt.close(fig)
            
        except Exception as e:
            safe_write(f"⚠️  Failed to save visualization: {e}")
            
    def on_train_end(self, logs=None):
        """训练结束时调用"""
        # 关闭进度条
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None
            
        safe_write("\n" + "="*60)
        safe_write("✅ Training Completed!")
        safe_write("="*60)
        
        # 保存可视化图像（训练结束后，不会阻塞）
        if self.save_path:
            self.save_final_plot()


def plot_training_history(history, save_path: str = None):
    """
    绘制训练历史（用于训练结束后绘制）
    
    注意：使用Agg后端，不会弹出窗口
    
    Args:
        history: Keras训练历史对象
        save_path: 保存路径
    """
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
        dpi = config.TRAIN_VISUALIZATION.get('dpi', 300)
        plt.savefig(save_path, dpi=dpi, bbox_inches='tight')
        safe_write(f"Training history plot saved to: {save_path}")
    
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
    
    重要修改：
    1. 使用简单的SimpleTrainingMonitor（无实时可视化）
    2. 只使用一个进度条
    3. 训练结束后才保存图像（不会阻塞）
    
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
    safe_write("\nLoading training and validation data...")
    train_generator, val_generator = data_loader.create_train_generator(
        train_dir=train_dir,
        validation_split=validation_split
    )
    
    num_classes = data_loader.num_classes
    safe_write(f"Number of classes: {num_classes}")
    safe_write(f"Training samples: {train_generator.samples}")
    safe_write(f"Validation samples: {val_generator.samples}")
    
    # 初始化模型
    safe_write("\nBuilding model...")
    dog_model = DogBreedModel(
        input_shape=(*image_size, 3),
        num_classes=num_classes,
        learning_rate=learning_rate,
        dropout_rate=dropout_rate
    )
    
    # 选择模型类型
    if model_type == 'transfer':
        model = dog_model.build_transfer_learning_model(base_model_name=base_model)
        safe_write(f"Using transfer learning with {base_model}")
    else:
        model = dog_model.build_custom_cnn()
        safe_write("Using custom CNN model")
    
    # 编译模型
    model = dog_model.compile_model(model)
    model.summary()
    
    # 创建回调函数
    callbacks = []
    
    # 创建简单的训练监控器（无实时可视化，只收集数据）
    save_viz = config.TRAIN_VISUALIZATION.get('save_enabled', True)
    
    plot_path = None
    if save_viz:
        plot_path = os.path.join(config.MODEL_DIR, f'training_history_{timestamp}.png')
    
    monitor_callback = SimpleTrainingMonitor(
        total_epochs=epochs,
        save_path=plot_path
    )
    callbacks.append(monitor_callback)
    
    # 模型检查点
    checkpoint_path = os.path.join(config.MODEL_DIR, f'checkpoint_{timestamp}.h5')
    checkpoint = ModelCheckpoint(
        checkpoint_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=0
    )
    callbacks.append(checkpoint)
    
    # 早停
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=0
    )
    callbacks.append(early_stopping)
    
    # 学习率衰减
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=0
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
        safe_write("\n" + "="*50)
        safe_write("Phase 1: Training top layers only")
        safe_write("="*50)
        
        # 第一阶段训练 - 使用verbose=0，让自定义进度条工作
        history_phase1 = model.fit(
            train_generator,
            epochs=epochs // 2,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        # 第二阶段：微调
        safe_write("\n" + "="*50)
        safe_write("Phase 2: Fine-tuning with lower learning rate")
        safe_write("="*50)
        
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
            verbose=0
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
        safe_write("\nStarting training...")
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
    
    # 保存最终模型
    final_model_path = os.path.join(config.MODEL_DIR, f'model_{timestamp}.h5')
    dog_model.save_model(final_model_path)
    
    # 同时保存为best_model.h5方便使用
    best_model_path = config.BEST_MODEL_PATH
    dog_model.save_model(best_model_path)
    
    # 测试集评估结果
    test_results = None
    
    # 在测试集上评估（如果有）
    if test_dir and os.path.exists(test_dir):
        safe_write("\nEvaluating on test set...")
        test_generator = data_loader.create_test_generator(test_dir=test_dir)
        test_loss, test_acc, test_top5_acc = model.evaluate(test_generator, verbose=1)
        test_results = {
            'loss': test_loss,
            'accuracy': test_acc,
            'top5_accuracy': test_top5_acc
        }
        safe_write(f"\nTest Results:")
        safe_write(f"  Loss: {test_loss:.4f}")
        safe_write(f"  Accuracy: {test_acc:.4f}")
        safe_write(f"  Top-5 Accuracy: {test_top5_acc:.4f}")
    
    safe_write("\n" + "="*50)
    safe_write("Training completed!")
    safe_write("="*50)
    safe_write(f"Final model saved to: {final_model_path}")
    safe_write(f"Best model saved to: {best_model_path}")
    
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
