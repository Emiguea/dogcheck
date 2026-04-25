import os
import argparse
import numpy as np
from datetime import datetime
from typing import Dict, Any, Optional, List, Tuple
from tensorflow.keras.callbacks import (
    ModelCheckpoint, EarlyStopping, ReduceLROnPlateau,
    CSVLogger, Callback, TensorBoard
)
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.models import Model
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


class Phase:
    """
    训练阶段信息
    """
    def __init__(self, 
                 name: str,
                 start_epoch: int,
                 end_epoch: int,
                 description: str = None):
        self.name = name
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.description = description or name
    
    def __repr__(self):
        return f"Phase({self.name}: {self.start_epoch}->{self.end_epoch})"


class MultiPhaseHistory(Callback):
    """
    多阶段训练历史记录回调
    
    功能：
    1. 跨多个训练阶段连续记录历史数据
    2. 维护阶段边界索引
    3. 提供统一的 history 接口
    """
    
    def __init__(self, total_epochs: int = None):
        super().__init__()
        self.total_epochs = total_epochs
        
        self.phases: List[Phase] = []
        self.current_phase: Optional[Phase] = None
        
        self.history = {
            'loss': [],
            'accuracy': [],
            'top_k_categorical_accuracy': [],
            'val_loss': [],
            'val_accuracy': [],
            'val_top_k_categorical_accuracy': []
        }
        
        self._phase_epoch_offset = 0
        self._global_epoch_counter = 0
    
    def start_phase(self, name: str, num_epochs: int, description: str = None):
        """
        开始一个新的训练阶段
        
        Args:
            name: 阶段名称
            num_epochs: 该阶段的 epoch 数量
            description: 阶段描述
        """
        start_epoch = self._global_epoch_counter
        end_epoch = start_epoch + num_epochs
        
        self.current_phase = Phase(
            name=name,
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            description=description
        )
        self.phases.append(self.current_phase)
        
        self._phase_epoch_offset = 0
        
        safe_write(f"\n{'='*50}")
        safe_write(f"Starting Phase: {self.current_phase.description}")
        safe_write(f"Phase epochs: {num_epochs} (Global: {start_epoch+1} -> {end_epoch})")
        safe_write("="*50)
    
    def on_epoch_end(self, epoch, logs=None):
        """
        每个 epoch 结束时调用
        """
        if logs is None:
            logs = {}
        
        for key in self.history.keys():
            if key in logs:
                self.history[key].append(logs[key])
        
        self._phase_epoch_offset += 1
        self._global_epoch_counter += 1
    
    def get_phase_boundaries(self) -> List[int]:
        """
        获取所有阶段的边界索引（用于绘图时的分割线）
        
        Returns:
            阶段边界的全局 epoch 索引列表
        """
        boundaries = []
        for phase in self.phases:
            if phase.start_epoch > 0:
                boundaries.append(phase.start_epoch)
        return boundaries
    
    def get_phase_names(self) -> List[Tuple[int, str]]:
        """
        获取阶段名称及其起始位置
        
        Returns:
            列表，包含 (起始epoch索引, 阶段名称)
        """
        return [(p.start_epoch, p.name) for p in self.phases]
    
    def to_keras_history(self):
        """
        转换为 Keras History 对象格式
        
        Returns:
            具有 history 属性的对象，与 keras.callbacks.History 兼容
        """
        class KerasHistory:
            def __init__(self, history_data):
                self.history = history_data
        
        return KerasHistory(self.history.copy())
    
    def get_metric_at_epoch(self, metric: str, epoch: int) -> Optional[float]:
        """
        获取指定 epoch 的指标值
        
        Args:
            metric: 指标名称
            epoch: 全局 epoch 索引（从0开始）
        
        Returns:
            指标值，如果不存在则返回 None
        """
        if metric not in self.history:
            return None
        if epoch < 0 or epoch >= len(self.history[metric]):
            return None
        return self.history[metric][epoch]


class SimpleTrainingMonitor(Callback):
    """
    简单的训练监控回调 - 只做进度显示和数据收集
    
    支持多阶段训练，通过外部 MultiPhaseHistory 管理阶段信息
    """
    
    def __init__(
        self,
        total_epochs: int,
        save_path: str = None,
        multi_phase_history: MultiPhaseHistory = None
    ):
        super().__init__()
        self.total_epochs = total_epochs
        self.save_path = save_path
        self.multi_phase_history = multi_phase_history
        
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
            
            phase_boundaries = []
            phase_names = []
            if self.multi_phase_history:
                phase_boundaries = self.multi_phase_history.get_phase_boundaries()
                phase_names = self.multi_phase_history.get_phase_names()
            
            colors = plt.cm.Set2(np.linspace(0, 0.8, len(phase_names) + 1))
            
            for i, ax in enumerate(axes):
                if phase_boundaries:
                    for j, boundary in enumerate(phase_boundaries):
                        boundary_epoch = boundary + 1
                        ax.axvline(x=boundary_epoch, color='gray', linestyle='--', 
                                   alpha=0.7, linewidth=1.5)
                
                for j, (start_epoch, name) in enumerate(phase_names):
                    start_pos = start_epoch + 0.5
                    ax.axvspan(start_pos, start_pos + 0.3, 
                              alpha=0.2, color=colors[j % len(colors)])
                    
                    ymin, ymax = ax.get_ylim()
                    ax.text(start_pos + 0.15, ymin + (ymax - ymin) * 0.95,
                           name, rotation=90, va='top', ha='center',
                           fontsize=8, alpha=0.7)
            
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
            
            if phase_names:
                from matplotlib.lines import Line2D
                legend_elements = [
                    Line2D([0], [0], color='gray', linestyle='--', alpha=0.7, 
                           label='Phase Boundary')
                ]
                axes[0].legend(handles=legend_elements + axes[0].get_legend_handles_labels()[0],
                              loc='best')
            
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


def create_callbacks(
    epochs: int, 
    timestamp: str,
    multi_phase_history: MultiPhaseHistory = None,
    use_tensorboard: bool = True
) -> Tuple[List[Callback], str, str]:
    """
    创建训练回调函数
    
    Args:
        epochs: 总训练轮数
        timestamp: 时间戳
        multi_phase_history: 多阶段历史记录（用于绘图）
        use_tensorboard: 是否启用 TensorBoard
    
    Returns:
        (回调函数列表, checkpoint路径, plot路径)
    """
    callbacks = []
    
    save_viz = config.TRAIN_VISUALIZATION.get('save_enabled', True)
    
    plot_path = None
    if save_viz:
        plot_path = os.path.join(config.MODEL_DIR, f'training_history_{timestamp}.png')
    
    monitor_callback = SimpleTrainingMonitor(
        total_epochs=epochs,
        save_path=plot_path,
        multi_phase_history=multi_phase_history
    )
    callbacks.append(monitor_callback)
    
    if multi_phase_history:
        callbacks.append(multi_phase_history)
    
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
    
    if use_tensorboard:
        tensorboard_log_dir = os.path.join(config.MODEL_DIR, f'tensorboard_logs_{timestamp}')
        os.makedirs(tensorboard_log_dir, exist_ok=True)
        tensorboard = TensorBoard(
            log_dir=tensorboard_log_dir,
            histogram_freq=0,
            write_graph=True,
            write_images=False,
            update_freq='epoch',
            profile_batch=0
        )
        callbacks.append(tensorboard)
        safe_write(f"TensorBoard logs will be saved to: {tensorboard_log_dir}")
        safe_write(f"   To view: tensorboard --logdir={tensorboard_log_dir}")
    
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
    image_size: tuple = config.IMAGE_SIZE,
    use_tensorboard: bool = True
) -> Dict[str, Any]:
    """
    训练单个模型（支持逐层解冻和全网络微调）
    
    使用 MultiPhaseHistory 管理多阶段训练历史
    """
    config.ensure_dirs()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    data_loader = DataLoader(
        image_size=image_size,
        batch_size=batch_size,
        preprocessing_mode=base_model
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
    
    multi_phase_history = MultiPhaseHistory(total_epochs=epochs)
    
    if finetune_strategy == 'none':
        multi_phase_history.start_phase(
            name='Top-Only',
            num_epochs=epochs,
            description='Training top layers only (no fine-tuning)'
        )
        
        callbacks, checkpoint_path, plot_path = create_callbacks(
            epochs, timestamp, multi_phase_history, use_tensorboard
        )
        
        history = model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
    elif finetune_strategy == 'simple':
        phase1_epochs = epochs // 3
        phase2_epochs = epochs - phase1_epochs
        
        multi_phase_history.start_phase(
            name='Phase1-Top',
            num_epochs=phase1_epochs,
            description='Phase 1: Training top layers'
        )
        
        callbacks, checkpoint_path, plot_path = create_callbacks(
            epochs, timestamp, multi_phase_history, use_tensorboard
        )
        
        model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        multi_phase_history.start_phase(
            name='Phase2-Finetune',
            num_epochs=phase2_epochs,
            description=f'Phase 2: Fine-tuning last 20 layers (LR={fine_tune_learning_rate})'
        )
        
        dog_model.unfreeze_base_model(layers_to_unfreeze=20)
        
        model.compile(
            optimizer=Adam(learning_rate=fine_tune_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        model.fit(
            train_generator,
            epochs=epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
    elif finetune_strategy == 'progressive':
        phase1_epochs = epochs // 4
        phase2_epochs = phase1_epochs + epochs // 4
        phase3_epochs = epochs
        
        multi_phase_history.start_phase(
            name='Phase1-Top',
            num_epochs=phase1_epochs,
            description='Phase 1: Training top layers only'
        )
        
        callbacks, checkpoint_path, plot_path = create_callbacks(
            epochs, timestamp, multi_phase_history, use_tensorboard
        )
        
        model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        multi_phase_history.start_phase(
            name='Phase2-Block4',
            num_epochs=phase2_epochs - phase1_epochs,
            description=f'Phase 2: Unfreezing Block4 (LR={learning_rate/10})'
        )
        
        dog_model.unfreeze_by_block(blocks_to_unfreeze=['block4'])
        
        model.compile(
            optimizer=Adam(learning_rate=learning_rate / 10),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        model.fit(
            train_generator,
            epochs=phase2_epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        multi_phase_history.start_phase(
            name='Phase3-Block3+4',
            num_epochs=phase3_epochs - phase2_epochs,
            description=f'Phase 3: Unfreezing Block3+Block4 (LR={fine_tune_learning_rate})'
        )
        
        dog_model.unfreeze_by_block(blocks_to_unfreeze=['block3', 'block4'])
        
        model.compile(
            optimizer=Adam(learning_rate=fine_tune_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        model.fit(
            train_generator,
            epochs=phase3_epochs,
            initial_epoch=phase2_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
    elif finetune_strategy == 'full':
        phase1_epochs = epochs // 3
        phase2_epochs = epochs - phase1_epochs
        
        multi_phase_history.start_phase(
            name='Phase1-Top',
            num_epochs=phase1_epochs,
            description='Phase 1: Training top layers only'
        )
        
        callbacks, checkpoint_path, plot_path = create_callbacks(
            epochs, timestamp, multi_phase_history, use_tensorboard
        )
        
        model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        multi_phase_history.start_phase(
            name='Phase2-Full',
            num_epochs=phase2_epochs,
            description=f'Phase 2: Full network fine-tuning (LR={fine_tune_learning_rate})'
        )
        
        dog_model.unfreeze_entire_model(learning_rate=fine_tune_learning_rate)
        
        model.compile(
            optimizer=Adam(learning_rate=fine_tune_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        model.fit(
            train_generator,
            epochs=epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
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
        'history': multi_phase_history.history,
        'phases': [
            {'name': p.name, 'start_epoch': p.start_epoch, 'end_epoch': p.end_epoch}
            for p in multi_phase_history.phases
        ],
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
    image_size: tuple = config.IMAGE_SIZE,
    use_tensorboard: bool = True
) -> Dict[str, Any]:
    """
    训练集成模型
    
    使用 MultiPhaseHistory 管理多阶段训练历史
    """
    if model_names is None:
        model_names = ['efficientnetb3', 'swintiny', 'convnexttiny']
    
    config.ensure_dirs()
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    
    preprocessing_mode = model_names[0] if model_names else 'mobilenetv2'
    data_loader = DataLoader(
        image_size=image_size,
        batch_size=batch_size,
        preprocessing_mode=preprocessing_mode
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
    
    multi_phase_history = MultiPhaseHistory(total_epochs=epochs)
    
    if finetune_strategy == 'none':
        multi_phase_history.start_phase(
            name='Ensemble-Top',
            num_epochs=epochs,
            description='Training ensemble top layers only'
        )
        
        callbacks, checkpoint_path, plot_path = create_callbacks(
            epochs, timestamp, multi_phase_history, use_tensorboard
        )
        
        model.fit(
            train_generator,
            epochs=epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
    elif finetune_strategy == 'progressive':
        phase1_epochs = epochs // 4
        phase2_epochs = phase1_epochs + epochs // 4
        phase3_epochs = epochs
        
        multi_phase_history.start_phase(
            name='Phase1-Top',
            num_epochs=phase1_epochs,
            description='Phase 1: Training ensemble top layers only'
        )
        
        callbacks, checkpoint_path, plot_path = create_callbacks(
            epochs, timestamp, multi_phase_history, use_tensorboard
        )
        
        model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        multi_phase_history.start_phase(
            name='Phase2-Block4',
            num_epochs=phase2_epochs - phase1_epochs,
            description=f'Phase 2: Unfreezing Block4 for all sub-models (LR={learning_rate/10})'
        )
        
        ensemble.unfreeze_all_sub_models(blocks_to_unfreeze=['block4'])
        
        model.compile(
            optimizer=Adam(learning_rate=learning_rate / 10),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        model.fit(
            train_generator,
            epochs=phase2_epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        multi_phase_history.start_phase(
            name='Phase3-Block3+4',
            num_epochs=phase3_epochs - phase2_epochs,
            description=f'Phase 3: Unfreezing Block3+Block4 (LR={fine_tune_learning_rate})'
        )
        
        ensemble.unfreeze_all_sub_models(blocks_to_unfreeze=['block3', 'block4'])
        
        model.compile(
            optimizer=Adam(learning_rate=fine_tune_learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        
        model.fit(
            train_generator,
            epochs=phase3_epochs,
            initial_epoch=phase2_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
    elif finetune_strategy == 'full':
        phase1_epochs = epochs // 3
        phase2_epochs = epochs - phase1_epochs
        
        multi_phase_history.start_phase(
            name='Phase1-Top',
            num_epochs=phase1_epochs,
            description='Phase 1: Training ensemble top layers only'
        )
        
        callbacks, checkpoint_path, plot_path = create_callbacks(
            epochs, timestamp, multi_phase_history, use_tensorboard
        )
        
        model.fit(
            train_generator,
            epochs=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
        
        multi_phase_history.start_phase(
            name='Phase2-Full',
            num_epochs=phase2_epochs,
            description=f'Phase 2: Full network fine-tuning (LR={fine_tune_learning_rate})'
        )
        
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
        
        model.fit(
            train_generator,
            epochs=epochs,
            initial_epoch=phase1_epochs,
            validation_data=val_generator,
            callbacks=callbacks,
            verbose=0
        )
    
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
        'history': multi_phase_history.history,
        'phases': [
            {'name': p.name, 'start_epoch': p.start_epoch, 'end_epoch': p.end_epoch}
            for p in multi_phase_history.phases
        ],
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
    ensemble_method: str = 'average',
    use_tensorboard: bool = True
) -> Dict[str, Any]:
    """
    统一的训练入口函数（兼容旧接口）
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
            image_size=image_size,
            use_tensorboard=use_tensorboard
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
        
        multi_phase_history = MultiPhaseHistory(total_epochs=epochs)
        multi_phase_history.start_phase(
            name='Custom-CNN',
            num_epochs=epochs,
            description='Training custom CNN model'
        )
        
        callbacks, checkpoint_path, plot_path = create_callbacks(
            epochs, timestamp, multi_phase_history, use_tensorboard
        )
        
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
            'history': multi_phase_history.history,
            'phases': [
                {'name': p.name, 'start_epoch': p.start_epoch, 'end_epoch': p.end_epoch}
                for p in multi_phase_history.phases
            ],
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
        image_size=image_size,
        use_tensorboard=use_tensorboard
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
    
    parser.add_argument('--no_tensorboard', action='store_false', dest='use_tensorboard',
                        help='Disable TensorBoard logging')
    parser.set_defaults(use_tensorboard=True)
    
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
        ensemble_method=args.ensemble_method,
        use_tensorboard=args.use_tensorboard
    )


if __name__ == '__main__':
    main()
