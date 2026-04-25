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
from model import DogBreedModel, EnsembleModel


def safe_write(msg: str):
    """
    安全地写入终端输出，不破坏tqdm进度条
    """
    tqdm.write(msg)


import matplotlib
matplotlib.use('Agg')

import matplotlib.pyplot as plt


class SimpleTrainingMonitor(Callback):
    """
    简单的训练监控回调 - 只做进度显示和数据收集
    """
    
    def __init__(
        self,
        total_epochs: int,
        save_path: str = None
    ):
        super().__init__()
        self.total_epochs = total_epochs
        self.save_path = save_path
        
        self.pbar = None
        
        self.train_loss = []
        self.val_loss = []
        self.train_acc = []
        self.val_acc = []
        self.train_top5 = []
        self.val_top5 = []
        
    def on_train_begin(self, logs=None):
        safe_write("\n" + "="*60)
        safe_write("🚀 Starting Model Training")
        safe_write("="*60)
        safe_write(f"Total epochs: {self.total_epochs}")
        
        if self.save_path:
            safe_write("Visualization: Will save plot after training (no real-time window)")
        else:
            safe_write("Visualization: Disabled")
            
        safe_write("="*60 + "\n")
        
        self.pbar = tqdm(
            total=self.total_epochs,
            desc="Training",
            unit="epoch",
            leave=True,
            ncols=config.PROGRESS_BAR['ncols'],
            colour=config.PROGRESS_BAR['colour']
        )
        
    def on_epoch_begin(self, epoch, logs=None):
        self.current_epoch = epoch
        
    def on_batch_end(self, batch, logs=None):
        if self.pbar is not None and logs:
            metrics = []
            for key in ['loss', 'accuracy']:
                if key in logs:
                    metrics.append(f"{key}: {logs[key]:.4f}")
            if metrics:
                self.pbar.set_postfix_str(" | ".join(metrics))
                
    def on_epoch_end(self, epoch, logs=None):
        if self.pbar is not None:
            self.pbar.update(1)
            
            if logs:
                metrics = []
                for key in ['loss', 'accuracy', 'val_loss', 'val_accuracy']:
                    if key in logs:
                        metrics.append(f"{key}: {logs[key]:.4f}")
                if metrics:
                    self.pbar.set_postfix_str(" | ".join(metrics))
        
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
        
        safe_write(f"\n📊 Epoch {epoch+1}/{self.total_epochs} Summary:")
        if logs:
            for key in ['loss', 'accuracy', 'top_k_categorical_accuracy']:
                if key in logs:
                    safe_write(f"   Train {key}: {logs[key]:.4f}")
            for key in ['val_loss', 'val_accuracy', 'val_top_k_categorical_accuracy']:
                if key in logs:
                    safe_write(f"   Valid {key}: {logs[key]:.4f}")
                    
    def save_final_plot(self):
        if self.save_path is None:
            return
            
        os.makedirs(os.path.dirname(self.save_path), exist_ok=True)
        
        try:
            fig, axes = plt.subplots(1, 3, figsize=(16, 5))
            fig.suptitle('Training Progress', fontsize=14, fontweight='bold')
            
            epochs = range(1, len(self.train_loss) + 1)
            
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
            
            dpi = config.TRAIN_VISUALIZATION.get('dpi', 300)
            plt.savefig(self.save_path, dpi=dpi, bbox_inches='tight')
            safe_write(f"\n📈 Training visualization saved to: {self.save_path}")
            safe_write("   (No window will pop up - using non-GUI backend)")
            
            plt.close(fig)
            
        except Exception as e:
            safe_write(f"⚠️  Failed to save visualization: {e}")
            
    def on_train_end(self, logs=None):
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None
            
        safe_write("\n" + "="*60)
        safe_write("✅ Training Completed!")
        safe_write("="*60)
        
        if self.save_path:
            self.save_final_plot()


def plot_training_history(history, save_path: str = None):
    """
    绘制训练历史
    """
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    axes[0].plot(history.history['accuracy'], label='Training Accuracy')
    axes[0].plot(history.history['val_accuracy'], label='Validation Accuracy')
    axes[0].set_title('Model Accuracy')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy')
    axes[0].legend()
    axes[0].grid(True)
    
    axes[1].plot(history.history['loss'], label='Training Loss')
    axes[1].plot(history.history['val_loss'], label='Validation Loss')
    axes[1].set_title('Model Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True)
    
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


def create_callbacks(epochs: int, timestamp: str) -> List[Callback]:
    """
    创建训练回调函数
    
    Args:
        epochs: 总训练轮数
        timestamp: 时间戳
    
    Returns:
        回调函数列表
    """
    callbacks = []
    
    save_viz = config.TRAIN_VISUALIZATION.get('save_enabled', True)
    
    plot_path = None
    if save_viz:
        plot_path = os.path.join(config.MODEL_DIR, f'training_history_{timestamp}.png')
    
    monitor_callback = SimpleTrainingMonitor(
        total_epochs=epochs,
        save_path=plot_path
    )
    callbacks.append(monitor_callback)
    
    checkpoint_path = os.path.join(config.MODEL_DIR, f'checkpoint_{timestamp}.h5')
    checkpoint = ModelCheckpoint(
        checkpoint_path,
        monitor='val_accuracy',
        save_best_only=True,
        mode='max',
        verbose=0
    )
    callbacks.append(checkpoint)
    
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        restore_best_weights=True,
        verbose=0
    )
    callbacks.append(early_stopping)
    
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        min_lr=1e-7,
        verbose=0
    )
    callbacks.append(reduce_lr)
    
    csv_logger = CSVLogger(
        os.path.join(config.MODEL_DIR, f'training_log_{timestamp}.csv')
    )
    callbacks.append(csv_logger)
    
    return callbacks, checkpoint_path, plot_path


def train_single_model(
    train_dir: str = config.TRAIN_DIR,
    test_dir: str = None,
    validation_split: float = 0.2,
    base_model: str = 'mobilenetv2',
    finetune_strategy: str = 'progressive',
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    fine_tune_learning_rate: float = 1e-5,
    dropout_rate: float = config.DROPOUT_RATE,
    image_size: tuple = config.IMAGE_SIZE
) -> Dict[str, Any]:
    """
    训练单个模型（支持逐层解冻和全网络微调）
    
    Args:
        train_dir: 训练数据目录
        test_dir: 测试数据目录
        validation_split: 验证集比例
        base_model: 基础模型名称
            支持: 'mobilenetv2', 'resnet50', 'efficientnetb3', 'convnexttiny', 'swintiny'
        finetune_strategy: 微调策略
            'none': 只训练顶层，不微调
            'simple': 简单微调（解冻最后N层）
            'progressive': 逐层解冻微调（推荐）
                - Phase 1: 训练顶层
                - Phase 2: 解冻 block4 微调
                - Phase 3: 解冻 block3 + block4 微调
            'full': 全网络微调 + 小学习率
                - Phase 1: 训练顶层
                - Phase 2: 解冻整个网络，用小学习率(1e-5)微调
        epochs: 总训练轮数
        batch_size: 批次大小
        learning_rate: 初始学习率
        fine_tune_learning_rate: 微调学习率
        dropout_rate: Dropout率
        image_size: 图像尺寸
    
    Returns:
        包含训练结果的字典
    """
    config.ensure_dirs()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    data_loader = DataLoader(
        image_size=image_size,
        batch_size=batch_size
    )
    
    safe_write("\nLoading training and validation data...")
    train_generator, val_generator = data_loader.create_train_generator(
        train_dir=train_dir,
        validation_split=validation_split
    )
    
    num_classes = data_loader.num_classes
    safe_write(f"Number of classes: {num_classes}")
    safe_write(f"Training samples: {train_generator.samples}")
    safe_write(f"Validation samples: {val_generator.samples}")
    
    safe_write(f"\nBuilding model with base: {base_model}")
    safe_write(f"Fine-tune strategy: {finetune_strategy}")
    
    dog_model = DogBreedModel(
        input_shape=(*image_size, 3),
        num_classes=num_classes,
        learning_rate=learning_rate,
        dropout_rate=dropout_rate
    )
    
    model = dog_model.build_transfer_learning_model(base_model_name=base_model)
    
    model = dog_model.compile_model(model, learning_rate=learning_rate)
    model.summary()
    
    history = None
    
    if finetune_strategy == 'none':
        safe_write("\n" + "="*50)
        safe_write("Training top layers only (no fine-tuning)")
        safe_write("="*50)
        
        callbacks, checkpoint_path, plot_path = create_callbacks(epochs, timestamp)
        
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
    elif finetune_strategy == 'simple':
        safe_write("\n" + "="*50)
        safe_write("Simple fine-tuning strategy")
        safe_write("="*50)
        
        phase1_epochs = epochs // 3
        callbacks, checkpoint_path, plot_path = create_callbacks(epochs, timestamp)
        
        safe_write(f"\nPhase 1: Training top layers ({phase1_epochs} epochs)")
        history_phase1 = model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        safe_write(f"\nPhase 2: Fine-tuning last 20 layers")
        dog_model.unfreeze_base_model(layers_to_unfreeze=20)
        
        model.compile(
            optimizer=Adam(learning_rate=fine_tune_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        history_phase2 = model.fit(
            train_generator,
            epochs=epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        history = type('obj', (object,), {
            'history': {
                k: history_phase1.history.get(k, []) + history_phase2.history.get(k, [])
                for k in set(list(history_phase1.history.keys()) + list(history_phase2.history.keys()))
            }
        })
        
    elif finetune_strategy == 'progressive':
        safe_write("\n" + "="*50)
        safe_write("Progressive unfreezing strategy (Recommended)")
        safe_write("="*50)
        
        phase1_epochs = epochs // 4
        phase2_epochs = phase1_epochs + epochs // 4
        phase3_epochs = epochs
        
        callbacks, checkpoint_path, plot_path = create_callbacks(epochs, timestamp)
        
        safe_write(f"\nPhase 1: Training top layers only ({phase1_epochs} epochs)")
        history_phase1 = model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        safe_write(f"\nPhase 2: Unfreezing block4 and fine-tuning ({phase2_epochs - phase1_epochs} epochs)")
        dog_model.unfreeze_by_block(blocks_to_unfreeze=['block4'])
        
        model.compile(
            optimizer=Adam(learning_rate=learning_rate / 10),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        history_phase2 = model.fit(
            train_generator,
            epochs=phase2_epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        safe_write(f"\nPhase 3: Unfreezing block3 + block4 and fine-tuning ({phase3_epochs - phase2_epochs} epochs)")
        dog_model.unfreeze_by_block(blocks_to_unfreeze=['block3', 'block4'])
        
        model.compile(
            optimizer=Adam(learning_rate=fine_tune_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        history_phase3 = model.fit(
            train_generator,
            epochs=phase3_epochs,
            initial_epoch=phase2_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        all_histories = [history_phase1, history_phase2, history_phase3]
        all_keys = set()
        for h in all_histories:
            all_keys.update(h.history.keys())
        
        combined_history = {}
        for key in all_keys:
            combined_history[key] = []
            for h in all_histories:
                combined_history[key].extend(h.history.get(key, []))
        
        history = type('obj', (object,), {'history': combined_history})
        
    elif finetune_strategy == 'full':
        safe_write("\n" + "="*50)
        safe_write("Full network fine-tuning with small learning rate")
        safe_write("="*50)
        
        phase1_epochs = epochs // 3
        
        callbacks, checkpoint_path, plot_path = create_callbacks(epochs, timestamp)
        
        safe_write(f"\nPhase 1: Training top layers only ({phase1_epochs} epochs)")
        history_phase1 = model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        safe_write(f"\nPhase 2: Unfreezing entire network with small LR ({fine_tune_learning_rate})")
        dog_model.unfreeze_entire_model(learning_rate=fine_tune_learning_rate)
        
        model.compile(
            optimizer=Adam(learning_rate=fine_tune_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        history_phase2 = model.fit(
            train_generator,
            epochs=epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        history = type('obj', (object,), {
            'history': {
                k: history_phase1.history.get(k, []) + history_phase2.history.get(k, [])
                for k in set(list(history_phase1.history.keys()) + list(history_phase2.history.keys()))
            }
        })
        
    else:
        raise ValueError(f"Unknown fine-tune strategy: {finetune_strategy}")
    
    final_model_path = os.path.join(config.MODEL_DIR, f'model_{base_model}_{timestamp}.h5')
    dog_model.save_model(final_model_path)
    
    best_model_path = config.BEST_MODEL_PATH
    dog_model.save_model(best_model_path)
    
    test_results = None
    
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
    
    return {
        'final_model_path': final_model_path,
        'best_model_path': best_model_path,
        'checkpoint_path': checkpoint_path,
        'plot_path': plot_path,
        'timestamp': timestamp,
        'num_classes': num_classes,
        'history': history.history if hasattr(history, 'history') else None,
        'test_results': test_results,
        'base_model': base_model,
        'finetune_strategy': finetune_strategy
    }


def train_ensemble_model(
    train_dir: str = config.TRAIN_DIR,
    test_dir: str = None,
    validation_split: float = 0.2,
    model_names: List[str] = None,
    ensemble_method: str = 'average',
    ensemble_weights: List[float] = None,
    finetune_strategy: str = 'progressive',
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    fine_tune_learning_rate: float = 1e-5,
    dropout_rate: float = config.DROPOUT_RATE,
    image_size: tuple = config.IMAGE_SIZE
) -> Dict[str, Any]:
    """
    训练集成模型
    
    Args:
        train_dir: 训练数据目录
        test_dir: 测试数据目录
        validation_split: 验证集比例
        model_names: 要集成的模型名称列表
            默认: ['efficientnetb3', 'swintiny', 'convnexttiny']
        ensemble_method: 集成方法
            'average': 平均集成
            'weighted': 加权集成
            'stacking': 堆叠集成
        ensemble_weights: 加权集成时的权重
        finetune_strategy: 微调策略
            'none': 只训练顶层
            'progressive': 逐层解冻
            'full': 全网络微调
        epochs: 总训练轮数
        batch_size: 批次大小
        learning_rate: 初始学习率
        fine_tune_learning_rate: 微调学习率
        dropout_rate: Dropout率
        image_size: 图像尺寸
    
    Returns:
        包含训练结果的字典
    """
    if model_names is None:
        model_names = ['efficientnetb3', 'swintiny', 'convnexttiny']
    
    config.ensure_dirs()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    data_loader = DataLoader(
        image_size=image_size,
        batch_size=batch_size
    )
    
    safe_write("\nLoading training and validation data...")
    train_generator, val_generator = data_loader.create_train_generator(
        train_dir=train_dir,
        validation_split=validation_split
    )
    
    num_classes = data_loader.num_classes
    safe_write(f"Number of classes: {num_classes}")
    safe_write(f"Training samples: {train_generator.samples}")
    safe_write(f"Validation samples: {val_generator.samples}")
    
    safe_write(f"\nBuilding ensemble model with: {', '.join(model_names)}")
    safe_write(f"Ensemble method: {ensemble_method}")
    
    ensemble = EnsembleModel(
        input_shape=(*image_size, 3),
        num_classes=num_classes,
        model_names=model_names,
        ensemble_method=ensemble_method,
        weights=ensemble_weights,
        dropout_rate=dropout_rate
    )
    
    model = ensemble.build_ensemble_model()
    
    model = ensemble.compile_ensemble(learning_rate=learning_rate)
    model.summary()
    
    history = None
    
    if finetune_strategy == 'none':
        safe_write("\n" + "="*50)
        safe_write("Training ensemble top layers only (no fine-tuning)")
        safe_write("="*50)
        
        callbacks, checkpoint_path, plot_path = create_callbacks(epochs, timestamp)
        
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
    elif finetune_strategy == 'progressive':
        safe_write("\n" + "="*50)
        safe_write("Progressive unfreezing for ensemble")
        safe_write("="*50)
        
        phase1_epochs = epochs // 4
        phase2_epochs = phase1_epochs + epochs // 4
        phase3_epochs = epochs
        
        callbacks, checkpoint_path, plot_path = create_callbacks(epochs, timestamp)
        
        safe_write(f"\nPhase 1: Training top layers only ({phase1_epochs} epochs)")
        history_phase1 = model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        safe_write(f"\nPhase 2: Unfreezing block4 for all sub-models")
        ensemble.unfreeze_all_sub_models(blocks_to_unfreeze=['block4'])
        
        model.compile(
            optimizer=Adam(learning_rate=learning_rate / 10),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        history_phase2 = model.fit(
            train_generator,
            epochs=phase2_epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        safe_write(f"\nPhase 3: Unfreezing block3 + block4 for all sub-models")
        ensemble.unfreeze_all_sub_models(blocks_to_unfreeze=['block3', 'block4'])
        
        model.compile(
            optimizer=Adam(learning_rate=fine_tune_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        history_phase3 = model.fit(
            train_generator,
            epochs=phase3_epochs,
            initial_epoch=phase2_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        all_histories = [history_phase1, history_phase2, history_phase3]
        all_keys = set()
        for h in all_histories:
            all_keys.update(h.history.keys())
        
        combined_history = {}
        for key in all_keys:
            combined_history[key] = []
            for h in all_histories:
                combined_history[key].extend(h.history.get(key, []))
        
        history = type('obj', (object,), {'history': combined_history})
        
    elif finetune_strategy == 'full':
        safe_write("\n" + "="*50)
        safe_write("Full network fine-tuning for ensemble")
        safe_write("="*50)
        
        phase1_epochs = epochs // 3
        
        callbacks, checkpoint_path, plot_path = create_callbacks(epochs, timestamp)
        
        safe_write(f"\nPhase 1: Training top layers only ({phase1_epochs} epochs)")
        history_phase1 = model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        safe_write(f"\nPhase 2: Unfreezing all sub-models with small LR")
        for model_name in model_names:
            if model_name in ensemble.base_models:
                base_model = ensemble.base_models[model_name]
                base_model.trainable = True
                if model_name != 'swintiny':
                    for layer in base_model.layers:
                        layer.trainable = True
        
        model.compile(
            optimizer=Adam(learning_rate=fine_tune_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        history_phase2 = model.fit(
            train_generator,
            epochs=epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        history = type('obj', (object,), {
            'history': {
                k: history_phase1.history.get(k, []) + history_phase2.history.get(k, [])
                for k in set(list(history_phase1.history.keys()) + list(history_phase2.history.keys()))
            }
        })
    
    else:
        raise ValueError(f"Unknown fine-tune strategy: {finetune_strategy}")
    
    final_model_path = os.path.join(config.MODEL_DIR, f'ensemble_model_{timestamp}.h5')
    ensemble.save_model(final_model_path)
    
    best_model_path = config.BEST_MODEL_PATH
    ensemble.save_model(best_model_path)
    
    test_results = None
    
    if test_dir and os.path.exists(test_dir):
        safe_write("\nEvaluating ensemble on test set...")
        test_generator = data_loader.create_test_generator(test_dir=test_dir)
        test_loss, test_acc, test_top5_acc = model.evaluate(test_generator, verbose=1)
        test_results = {
            'loss': test_loss,
            'accuracy': test_acc,
            'top5_accuracy': test_top5_acc
        }
        safe_write(f"\nEnsemble Test Results:")
        safe_write(f"  Loss: {test_loss:.4f}")
        safe_write(f"  Accuracy: {test_acc:.4f}")
        safe_write(f"  Top-5 Accuracy: {test_top5_acc:.4f}")
    
    safe_write("\n" + "="*50)
    safe_write("Ensemble Training completed!")
    safe_write("="*50)
    safe_write(f"Final ensemble model saved to: {final_model_path}")
    safe_write(f"Best model saved to: {best_model_path}")
    
    return {
        'final_model_path': final_model_path,
        'best_model_path': best_model_path,
        'checkpoint_path': checkpoint_path,
        'plot_path': plot_path,
        'timestamp': timestamp,
        'num_classes': num_classes,
        'history': history.history if hasattr(history, 'history') else None,
        'test_results': test_results,
        'model_names': model_names,
        'ensemble_method': ensemble_method,
        'finetune_strategy': finetune_strategy
    }


def train_model(
    train_dir: str = config.TRAIN_DIR,
    test_dir: str = None,
    validation_split: float = 0.2,
    model_type: str = 'transfer',
    base_model: str = 'mobilenetv2',
    finetune: bool = True,
    finetune_layers: int = 20,
    finetune_strategy: str = 'progressive',
    epochs: int = config.EPOCHS,
    batch_size: int = config.BATCH_SIZE,
    learning_rate: float = config.LEARNING_RATE,
    fine_tune_learning_rate: float = 1e-5,
    dropout_rate: float = config.DROPOUT_RATE,
    image_size: tuple = config.IMAGE_SIZE,
    use_ensemble: bool = False,
    ensemble_models: List[str] = None,
    ensemble_method: str = 'average'
) -> Dict[str, Any]:
    """
    统一的训练入口函数（兼容旧接口）
    
    Args:
        train_dir: 训练数据目录
        test_dir: 测试数据目录
        validation_split: 验证集比例
        model_type: 模型类型 ('custom' 或 'transfer')
        base_model: 基础模型名称
        finetune: 是否进行微调（旧接口）
        finetune_layers: 微调层数（旧接口）
        finetune_strategy: 新的微调策略
        epochs: 训练轮数
        batch_size: 批次大小
        learning_rate: 学习率
        fine_tune_learning_rate: 微调学习率
        dropout_rate: Dropout率
        image_size: 图像尺寸
        use_ensemble: 是否使用集成模型
        ensemble_models: 集成模型列表
        ensemble_method: 集成方法
    
    Returns:
        包含训练结果的字典
    """
    if use_ensemble:
        return train_ensemble_model(
            train_dir=train_dir,
            test_dir=test_dir,
            validation_split=validation_split,
            model_names=ensemble_models,
            ensemble_method=ensemble_method,
            finetune_strategy=finetune_strategy,
            epochs=epochs,
            batch_size=batch_size,
            learning_rate=learning_rate,
            fine_tune_learning_rate=fine_tune_learning_rate,
            dropout_rate=dropout_rate,
            image_size=image_size
        )
    
    if model_type == 'custom':
        config.ensure_dirs()
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        data_loader = DataLoader(
            image_size=image_size,
            batch_size=batch_size
        )
        
        safe_write("\nLoading training and validation data...")
        train_generator, val_generator = data_loader.create_train_generator(
            train_dir=train_dir,
            validation_split=validation_split
        )
        
        num_classes = data_loader.num_classes
        
        dog_model = DogBreedModel(
            input_shape=(*image_size, 3),
            num_classes=num_classes,
            learning_rate=learning_rate,
            dropout_rate=dropout_rate
        )
        
        model = dog_model.build_custom_cnn()
        model = dog_model.compile_model(model)
        
        callbacks, checkpoint_path, plot_path = create_callbacks(epochs, timestamp)
        
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        final_model_path = os.path.join(config.MODEL_DIR, f'custom_model_{timestamp}.h5')
        dog_model.save_model(final_model_path)
        best_model_path = config.BEST_MODEL_PATH
        dog_model.save_model(best_model_path)
        
        return {
            'final_model_path': final_model_path,
            'best_model_path': best_model_path,
            'checkpoint_path': checkpoint_path,
            'plot_path': plot_path,
            'timestamp': timestamp,
            'num_classes': num_classes,
            'history': history.history,
            'test_results': None
        }
    
    if not finetune:
        finetune_strategy = 'none'
    elif finetune_strategy == 'progressive' and finetune_layers > 0:
        pass
    else:
        finetune_strategy = 'simple'
    
    return train_single_model(
        train_dir=train_dir,
        test_dir=test_dir,
        validation_split=validation_split,
        base_model=base_model,
        finetune_strategy=finetune_strategy,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        fine_tune_learning_rate=fine_tune_learning_rate,
        dropout_rate=dropout_rate,
        image_size=image_size
    )


def main():
    """
    命令行入口函数
    """
    parser = argparse.ArgumentParser(description='Train a dog breed classification model')
    
    parser.add_argument('--train_dir', type=str, default=config.TRAIN_DIR,
                        help='Directory containing training images')
    parser.add_argument('--test_dir', type=str, default=config.TEST_DIR,
                        help='Directory containing test images')
    parser.add_argument('--validation_split', type=float, default=0.2,
                        help='Fraction of training data to use for validation')
    
    parser.add_argument('--model_type', type=str, default='transfer',
                        choices=['custom', 'transfer'],
                        help='Type of model to use: custom CNN or transfer learning')
    parser.add_argument('--base_model', type=str, default='mobilenetv2',
                        choices=['mobilenetv2', 'resnet50', 'efficientnetb3', 'convnexttiny', 'swintiny'],
                        help='Base model for transfer learning')
    
    parser.add_argument('--use_ensemble', action='store_true', default=False,
                        help='Use ensemble model (EfficientNet-B3 + Swin-Tiny + ConvNeXt-Tiny)')
    parser.add_argument('--ensemble_models', type=str, nargs='+',
                        default=['efficientnetb3', 'swintiny', 'convnexttiny'],
                        help='Models to include in ensemble')
    parser.add_argument('--ensemble_method', type=str, default='average',
                        choices=['average', 'weighted', 'stacking'],
                        help='Ensemble method')
    
    parser.add_argument('--finetune_strategy', type=str, default='progressive',
                        choices=['none', 'simple', 'progressive', 'full'],
                        help='Fine-tuning strategy: '
                             'none=no fine-tune, '
                             'simple=unfreeze last N layers, '
                             'progressive=unfreeze block4 then block3+block4, '
                             'full=unfreeze entire network with small LR')
    parser.add_argument('--finetune_layers', type=int, default=20,
                        help='Number of layers to unfreeze for simple fine-tuning')
    
    parser.add_argument('--epochs', type=int, default=config.EPOCHS,
                        help='Number of training epochs')
    parser.add_argument('--batch_size', type=int, default=config.BATCH_SIZE,
                        help='Batch size for training')
    parser.add_argument('--learning_rate', type=float, default=config.LEARNING_RATE,
                        help='Initial learning rate')
    parser.add_argument('--fine_tune_learning_rate', type=float, default=1e-5,
                        help='Learning rate for fine-tuning (default: 1e-5)')
    parser.add_argument('--dropout_rate', type=float, default=config.DROPOUT_RATE,
                        help='Dropout rate for regularization')
    
    args = parser.parse_args()
    
    train_model(
        train_dir=args.train_dir,
        test_dir=args.test_dir,
        validation_split=args.validation_split,
        model_type=args.model_type,
        base_model=args.base_model,
        finetune=True,
        finetune_layers=args.finetune_layers,
        finetune_strategy=args.finetune_strategy,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        fine_tune_learning_rate=args.fine_tune_learning_rate,
        dropout_rate=args.dropout_rate,
        use_ensemble=args.use_ensemble,
        ensemble_models=args.ensemble_models,
        ensemble_method=args.ensemble_method
    )


if __name__ == '__main__':
    main()
