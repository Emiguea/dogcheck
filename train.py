import os
import argparse
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    CSVLogger, Callback
)
from tensorflow.keras.optimizers import Adam
from tqdm import tqdm

import config
from data_loader import DataLoader
from model import DogBreedModel

# ============================================================================
# matplotlib后端设置 - 必须在导入pyplot之前设置
# ============================================================================
# 根据配置选择matplotlib后端
# Agg: 非GUI后端（默认，最稳定，与tqdm兼容，只保存图像不显示窗口）
# TkAgg: Tkinter GUI后端（需要tkinter，可显示窗口）
# Qt5Agg: Qt5 GUI后端（需要PyQt5，可显示窗口）

MATPLOTLIB_BACKEND = config.TRAIN_VISUALIZATION.get('matplotlib_backend', 'Agg')
REALTIME_ENABLED = config.TRAIN_VISUALIZATION.get('realtime_enabled', False)

# 如果启用实时可视化，尝试使用GUI后端
if REALTIME_ENABLED:
    # 尝试设置GUI后端
    import matplotlib
    try:
        if MATPLOTLIB_BACKEND in ['TkAgg', 'Qt5Agg']:
            matplotlib.use(MATPLOTLIB_BACKEND)
            print(f"🖥️  Using matplotlib GUI backend: {MATPLOTLIB_BACKEND}")
        else:
            # 自动尝试可用的GUI后端
            try:
                matplotlib.use('TkAgg')
                print("🖥️  Using matplotlib GUI backend: TkAgg")
            except ImportError:
                try:
                    matplotlib.use('Qt5Agg')
                    print("🖥️  Using matplotlib GUI backend: Qt5Agg")
                except ImportError:
                    matplotlib.use('Agg')
                    print("⚠️  No GUI backend available, using Agg (no window will be shown)")
                    REALTIME_ENABLED = False
    except Exception as e:
        matplotlib.use('Agg')
        print(f"⚠️  Failed to set GUI backend: {e}")
        REALTIME_ENABLED = False
else:
    # 非实时模式，使用Agg后端（最稳定）
    import matplotlib
    matplotlib.use('Agg')
    print("📊  Training visualization: Save-only mode (no real-time window)")

# 现在可以安全导入pyplot
import matplotlib.pyplot as plt


class TqdmTrainingProgress(Callback):
    """
    自定义Keras回调，使用tqdm显示训练进度条
    
    特点：
    - 显示每个epoch的进度条
    - 显示实时的训练指标
    - 与验证进度条共存
    """
    
    def __init__(self, total_epochs: int, show_epoch_progress: bool = True):
        """
        初始化进度条回调
        
        Args:
            total_epochs: 总的训练轮数
            show_epoch_progress: 是否显示每个epoch内部的进度条
        """
        super().__init__()
        self.total_epochs = total_epochs
        self.show_epoch_progress = show_epoch_progress
        self.epoch_pbar = None
        self.batch_pbar = None
        self.current_epoch = 0
        
    def on_train_begin(self, logs=None):
        """训练开始时调用"""
        print("\n" + "="*60)
        print("🚀 Starting Model Training")
        print("="*60)
        print(f"Total epochs: {self.total_epochs}")
        if REALTIME_ENABLED:
            print(f"Visualization: Real-time mode (window will appear)")
        else:
            print(f"Visualization: Save-only mode (image saved after training)")
        print("="*60 + "\n")
        
        # 创建总的epoch进度条
        self.epoch_pbar = tqdm(
            total=self.total_epochs,
            desc="Training Progress",
            unit="epoch",
            leave=True,
            ncols=config.PROGRESS_BAR['ncols'],
            colour=config.PROGRESS_BAR['colour'],
            position=0
        )
    
    def on_epoch_begin(self, epoch, logs=None):
        """每个epoch开始时调用"""
        self.current_epoch = epoch
        
        if self.show_epoch_progress:
            # 计算每轮的批次数
            if hasattr(self.model, 'fit_history') and hasattr(self.model.fit_generator, 'samples'):
                total_batches = np.ceil(self.model.fit_generator.samples / self.model.fit_generator.batch_size)
            else:
                total_batches = None
            
            # 创建batch进度条
            self.batch_pbar = tqdm(
                total=total_batches,
                desc=f"Epoch {epoch+1}/{self.total_epochs}",
                unit="batch",
                leave=False,
                ncols=config.PROGRESS_BAR['ncols'] - 10,
                colour='cyan',
                position=1
            )
    
    def on_batch_end(self, batch, logs=None):
        """每个batch结束时调用"""
        if self.batch_pbar is not None:
            self.batch_pbar.update(1)
            
            # 更新进度条后缀显示实时指标
            if logs:
                metrics_str = []
                for key, value in logs.items():
                    if key in ['loss', 'accuracy', 'top_k_categorical_accuracy']:
                        metrics_str.append(f"{key}: {value:.4f}")
                if metrics_str:
                    self.batch_pbar.set_postfix_str(" | ".join(metrics_str))
    
    def on_epoch_end(self, epoch, logs=None):
        """每个epoch结束时调用"""
        # 关闭batch进度条
        if self.batch_pbar is not None:
            self.batch_pbar.close()
            self.batch_pbar = None
        
        # 更新epoch进度条
        if self.epoch_pbar is not None:
            self.epoch_pbar.update(1)
            
            # 显示epoch指标
            if logs:
                metrics = []
                for key in ['loss', 'accuracy', 'val_loss', 'val_accuracy']:
                    if key in logs:
                        metrics.append(f"{key}: {logs[key]:.4f}")
                if metrics:
                    self.epoch_pbar.set_postfix_str(" | ".join(metrics))
        
        # 打印epoch摘要
        print(f"\n📊 Epoch {epoch+1}/{self.total_epochs} Summary:")
        if logs:
            for key in ['loss', 'accuracy', 'top_k_categorical_accuracy']:
                if key in logs:
                    print(f"   Train {key}: {logs[key]:.4f}")
            for key in ['val_loss', 'val_accuracy', 'val_top_k_categorical_accuracy']:
                if key in logs:
                    print(f"   Valid {key}: {logs[key]:.4f}")
    
    def on_train_end(self, logs=None):
        """训练结束时调用"""
        # 关闭所有进度条
        if self.epoch_pbar is not None:
            self.epoch_pbar.close()
            self.epoch_pbar = None
        
        if self.batch_pbar is not None:
            self.batch_pbar.close()
            self.batch_pbar = None
        
        print("\n" + "="*60)
        print("✅ Training Completed!")
        print("="*60)


class DynamicTrainingVisualizer:
    """
    训练可视化器 - 支持实时显示和保存模式
    
    两种模式：
    1. 实时模式 (realtime_enabled=True):
       - 使用GUI后端（TkAgg/Qt5Agg）
       - 每N个epoch更新一次窗口
       - 需要安装tkinter或PyQt5
       
    2. 保存模式 (realtime_enabled=False, 默认):
       - 使用Agg后端（非GUI）
       - 只收集数据，训练结束后保存图像
       - 最稳定，与tqdm完全兼容
    """
    
    def __init__(self, save_path: str = None, update_freq: int = 5):
        """
        初始化可视化器
        
        Args:
            save_path: 保存图像的路径
            update_freq: 图像更新频率（每多少个epoch更新一次）
        """
        self.save_path = save_path
        self.update_freq = update_freq
        self.fig = None
        self.axes = None
        self.train_loss = []
        self.val_loss = []
        self.train_acc = []
        self.val_acc = []
        self.train_top5 = []
        self.val_top5 = []
        self._figure_initialized = False
        
    def _init_figure(self):
        """初始化图形（仅在实时模式下调用）"""
        global REALTIME_ENABLED
        
        if self._figure_initialized:
            return
            
        if REALTIME_ENABLED:
            try:
                # 创建图形
                self.fig, self.axes = plt.subplots(1, 3, figsize=(16, 5))
                self.fig.suptitle('Training Progress - Real-time Visualization', 
                                 fontsize=14, fontweight='bold')
                
                # 显示窗口
                plt.ion()  # 开启交互模式
                plt.show(block=False)  # 非阻塞显示
                
                self._figure_initialized = True
                print("🖼️  Real-time visualization window opened")
            except Exception as e:
                print(f"⚠️  Failed to open visualization window: {e}")
                print("   Falling back to save-only mode")
                REALTIME_ENABLED = False
        else:
            # 保存模式不需要初始化窗口
            self._figure_initialized = True
            
    def update(self, epoch: int, logs: Dict):
        """
        更新可视化数据
        
        Args:
            epoch: 当前epoch
            logs: 训练指标字典
        """
        # 收集数据（无论什么模式都收集）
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
        
        # 实时模式下定期更新窗口
        if REALTIME_ENABLED and ((epoch + 1) % self.update_freq == 0 or epoch == 0):
            self._draw_and_refresh()
    
    def _draw_and_refresh(self):
        """绘制图形并刷新窗口（实时模式）"""
        if not REALTIME_ENABLED:
            return
            
        self._init_figure()
        if self.fig is None:
            return
            
        self._plot_data()
        
        # 刷新窗口 - 关键！使用plt.pause()而不是只draw()
        try:
            self.fig.canvas.draw()
            self.fig.canvas.flush_events()
            plt.pause(0.01)  # 短暂暂停让GUI事件循环处理刷新
        except Exception as e:
            print(f"⚠️  Warning: Failed to refresh visualization: {e}")
    
    def _plot_data(self):
        """绘制数据到axes"""
        if self.axes is None:
            return
            
        epochs = range(1, len(self.train_loss) + 1)
        
        # 子图1: 损失
        ax = self.axes[0]
        ax.clear()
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
        ax = self.axes[1]
        ax.clear()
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
        ax = self.axes[2]
        ax.clear()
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
        
        self.fig.tight_layout()
    
    def save_final(self):
        """保存最终的可视化图像"""
        if self.save_path is None:
            return
            
        # 确保目录存在
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        
        # 如果还没有创建图形，现在创建
        if self.fig is None:
            self.fig, self.axes = plt.subplots(1, 3, figsize=(16, 5))
            self.fig.suptitle('Training Progress', fontsize=14, fontweight='bold')
        
        # 绘制最终数据
        self._plot_data()
        
        # 保存图像
        try:
            dpi = config.TRAIN_VISUALIZATION.get('dpi', 300)
            plt.savefig(self.save_path, dpi=dpi, bbox_inches='tight')
            print(f"\n📈 Training visualization saved to: {self.save_path}")
        except Exception as e:
            print(f"⚠️  Failed to save visualization: {e}")
        
        # 实时模式下保持窗口打开，等待用户关闭
        if REALTIME_ENABLED and self.fig is not None:
            try:
                print("\n🖼️  Visualization window is open. Close the window to continue...")
                plt.ioff()  # 关闭交互模式
                plt.show(block=True)  # 阻塞等待用户关闭窗口
            except Exception as e:
                print(f"⚠️  Warning when showing final plot: {e}")
        
        # 清理
        try:
            plt.close(self.fig)
        except:
            pass


class VisualizationCallback(Callback):
    """
    Keras回调，集成训练可视化器
    """
    
    def __init__(self, save_path: str = None, update_freq: int = 5):
        super().__init__()
        self.visualizer = DynamicTrainingVisualizer(save_path=save_path, update_freq=update_freq)
        self.current_epoch = 0
        
    def on_epoch_end(self, epoch, logs=None):
        """每个epoch结束时更新可视化"""
        self.current_epoch = epoch
        if logs:
            self.visualizer.update(epoch, logs)
            
    def on_train_end(self, logs=None):
        """训练结束时保存最终可视化"""
        self.visualizer.save_final()


def plot_training_history(history, save_path: str = None):
    """
    绘制训练历史（用于训练结束后绘制）
    
    Args:
        history: Keras训练历史对象
        save_path: 保存路径
    """
    # 使用Agg后端绘制，不显示窗口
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
    
    # 添加TQDM进度条回调
    tqdm_callback = TqdmTrainingProgress(
        total_epochs=epochs,
        show_epoch_progress=True
    )
    callbacks.append(tqdm_callback)
    
    # 添加可视化回调
    # 根据配置决定是否添加
    if config.TRAIN_VISUALIZATION.get('save_enabled', True):
        plot_path = os.path.join(config.MODEL_DIR, f'training_history_{timestamp}.png')
        viz_callback = VisualizationCallback(
            save_path=plot_path,
            update_freq=config.TRAIN_VISUALIZATION.get('update_freq', 2)
        )
        callbacks.append(viz_callback)
    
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
        print("\n" + "="*50)
        print("Phase 1: Training top layers only")
        print("="*50)
        
        # 第一阶段训练 - 使用verbose=0，让自定义进度条工作
        history_phase1 = model.fit(
            train_generator,
            epochs=epochs // 2,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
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
        print("\nStarting training...")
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
        'plot_path': plot_path if 'plot_path' in locals() else None,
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
    
    # 可视化参数
    parser.add_argument('--realtime-viz', action='store_true',
                        help='Enable real-time visualization window (requires GUI backend)')
    parser.add_argument('--no-viz', action='store_true',
                        help='Disable visualization completely')
    
    args = parser.parse_args()
    
    # 覆盖配置中的可视化设置
    if args.no_viz:
        config.TRAIN_VISUALIZATION['save_enabled'] = False
        config.TRAIN_VISUALIZATION['realtime_enabled'] = False
    elif args.realtime_viz:
        config.TRAIN_VISUALIZATION['realtime_enabled'] = True
    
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
