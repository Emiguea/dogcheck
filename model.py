import os
import numpy as np
from typing import Tuple, Optional, List, Dict
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Dense, Dropout, BatchNormalization, Flatten, concatenate,
    Layer, Average, Lambda
)
from tensorflow.keras.applications import (
    MobileNetV2, ResNet50, EfficientNetB3, ConvNeXtTiny
)
from tensorflow.keras.optimizers import Adam
import config


class EnsembleLayer(Layer):
    """
    集成层 - 用于融合多个模型的预测结果
    支持平均集成和加权集成
    """
    
    def __init__(self, weights: Optional[List[float]] = None, **kwargs):
        super(EnsembleLayer, self).__init__(**kwargs)
        self._weights = weights
    
    def build(self, input_shape):
        super(EnsembleLayer, self).build(input_shape)
    
    def call(self, inputs, training=None):
        if self._weights is None:
            return Average()(inputs)
        else:
            weighted_outputs = []
            for i, (x, w) in enumerate(zip(inputs, self._weights)):
                weighted_outputs.append(Lambda(lambda x: x * w)(x))
            return Lambda(lambda x: tf.add_n(x) / sum(self._weights))(weighted_outputs)
    
    def compute_output_shape(self, input_shape):
        return input_shape[0]


class DogBreedModel:
    def __init__(self, 
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = None,
                 learning_rate: float = config.LEARNING_RATE,
                 dropout_rate: float = config.DROPOUT_RATE):
        self.input_shape = input_shape
        self.num_classes = num_classes
        self.learning_rate = learning_rate
        self.dropout_rate = dropout_rate
        self.model = None
        self.base_model = None
        self.base_model_name = None
    
    def build_custom_cnn(self) -> Model:
        inputs = Input(shape=self.input_shape)
        
        x1 = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x1 = BatchNormalization()(x1)
        x1 = Conv2D(32, (3, 3), activation='relu', padding='same')(x1)
        x1 = MaxPooling2D((2, 2))(x1)
        
        x2 = Conv2D(64, (3, 3), activation='relu', padding='same')(x1)
        x2 = BatchNormalization()(x2)
        x2 = Conv2D(64, (3, 3), activation='relu', padding='same')(x2)
        x2 = MaxPooling2D((2, 2))(x2)
        
        x3 = Conv2D(128, (3, 3), activation='relu', padding='same')(x2)
        x3 = BatchNormalization()(x3)
        x3 = Conv2D(128, (3, 3), activation='relu', padding='same')(x3)
        x3 = MaxPooling2D((2, 2))(x3)
        
        x4 = Conv2D(256, (3, 3), activation='relu', padding='same')(x3)
        x4 = BatchNormalization()(x4)
        x4 = Conv2D(256, (3, 3), activation='relu', padding='same')(x4)
        x4 = MaxPooling2D((2, 2))(x4)
        
        gap1 = GlobalAveragePooling2D()(x1)
        gap2 = GlobalAveragePooling2D()(x2)
        gap3 = GlobalAveragePooling2D()(x3)
        gap4 = GlobalAveragePooling2D()(x4)
        
        combined = concatenate([gap1, gap2, gap3, gap4])
        
        x = Dense(512, activation='relu')(combined)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        x = Dense(256, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        return model
    
    def _get_base_model(self, base_model_name: str, weights: str = 'imagenet') -> Tuple[Model, str]:
        """
        获取基础模型
        
        Args:
            base_model_name: 基础模型名称
            weights: 权重来源
        
        Returns:
            (基础模型, 预处理函数名称)
        """
        base_model_name = base_model_name.lower()
        
        if base_model_name == 'mobilenetv2':
            base_model = MobileNetV2(
                input_shape=self.input_shape,
                include_top=False,
                weights=weights
            )
            return base_model, 'mobilenetv2'
            
        elif base_model_name == 'resnet50':
            base_model = ResNet50(
                input_shape=self.input_shape,
                include_top=False,
                weights=weights
            )
            return base_model, 'resnet50'
            
        elif base_model_name == 'efficientnetb3':
            base_model = EfficientNetB3(
                input_shape=self.input_shape,
                include_top=False,
                weights=weights
            )
            return base_model, 'efficientnetb3'
            
        elif base_model_name == 'convnexttiny':
            base_model = ConvNeXtTiny(
                input_shape=self.input_shape,
                include_top=False,
                weights=weights
            )
            return base_model, 'convnexttiny'
            
        elif base_model_name == 'swintiny':
            try:
                import tensorflow_hub as hub
                base_model = hub.KerasLayer(
                    "https://tfhub.dev/sayakpaul/swin_tiny_patch4_window7_224_fe/1",
                    trainable=False
                )
                return base_model, 'swintiny'
            except ImportError:
                raise ImportError(
                    "Swin Transformer requires tensorflow-hub. "
                    "Please install it with: pip install tensorflow-hub"
                )
        else:
            raise ValueError(f"Unsupported base model: {base_model_name}")
    
    def _build_classification_head(self, features, num_classes: int, dropout_rate: float) -> Model:
        """
        构建分类头
        
        Args:
            features: 特征张量
            num_classes: 类别数量
            dropout_rate: Dropout率
        
        Returns:
            分类头输出张量
        """
        x = GlobalAveragePooling2D()(features)
        x = Dense(1024, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(dropout_rate)(x)
        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(dropout_rate)(x)
        outputs = Dense(num_classes, activation='softmax')(x)
        return outputs
    
    def build_transfer_learning_model(self, base_model_name: str = 'mobilenetv2') -> Model:
        """
        构建迁移学习模型
        
        Args:
            base_model_name: 基础模型名称
                支持: 'mobilenetv2', 'resnet50', 'efficientnetb3', 'convnexttiny', 'swintiny'
        
        Returns:
            完整的模型
        """
        inputs = Input(shape=self.input_shape)
        
        base_model, preprocess_name = self._get_base_model(base_model_name)
        
        base_model.trainable = False
        
        if base_model_name.lower() == 'swintiny':
            x = base_model(inputs)
        else:
            x = base_model(inputs, training=False)
        
        x = GlobalAveragePooling2D()(x)
        
        x = Dense(1024, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        self.base_model = base_model
        self.base_model_name = base_model_name.lower()
        return model
    
    def _get_block_indices(self, base_model_name: str) -> Dict[str, List[int]]:
        """
        获取不同模型的block索引范围
        
        Args:
            base_model_name: 基础模型名称
        
        Returns:
            包含各block起始和结束索引的字典
        """
        base_model_name = base_model_name.lower()
        
        if base_model_name == 'mobilenetv2':
            return {
                'block1': list(range(0, 25)),
                'block2': list(range(25, 50)),
                'block3': list(range(50, 100)),
                'block4': list(range(100, 155))
            }
        elif base_model_name == 'resnet50':
            return {
                'block1': list(range(0, 37)),
                'block2': list(range(37, 80)),
                'block3': list(range(80, 142)),
                'block4': list(range(142, 175))
            }
        elif base_model_name == 'efficientnetb3':
            return {
                'block1': list(range(0, 50)),
                'block2': list(range(50, 100)),
                'block3': list(range(100, 200)),
                'block4': list(range(200, 300))
            }
        elif base_model_name == 'convnexttiny':
            return {
                'block1': list(range(0, 50)),
                'block2': list(range(50, 100)),
                'block3': list(range(100, 200)),
                'block4': list(range(200, 280))
            }
        else:
            total_layers = len(self.base_model.layers) if self.base_model else 0
            return {
                'block4': list(range(max(0, total_layers - 50), total_layers))
            }
    
    def unfreeze_by_block(self, blocks_to_unfreeze: List[str]):
        """
        按block逐层解冻模型
        
        Args:
            blocks_to_unfreeze: 要解冻的block列表，例如 ['block4', 'block3']
                支持的block名称: 'block1', 'block2', 'block3', 'block4'
                从后往前解冻: block4 (最后) -> block3 -> block2 -> block1 (最前)
        """
        if self.base_model is None:
            print("No base model found. This is not a transfer learning model.")
            return
        
        if self.base_model_name == 'swintiny':
            print("Warning: Swin Tiny from tensorflow-hub has limited unfreeze support.")
            self.base_model.trainable = True
            print("Set entire Swin model as trainable (hub.KerasLayer cannot be partially unfrozen).")
            return
        
        self.base_model.trainable = True
        
        block_indices = self._get_block_indices(self.base_model_name)
        
        all_layers_to_unfreeze = set()
        for block in blocks_to_unfreeze:
            if block in block_indices:
                all_layers_to_unfreeze.update(block_indices[block])
            else:
                print(f"Warning: Block {block} not found in model structure.")
        
        total_layers = len(self.base_model.layers)
        for i, layer in enumerate(self.base_model.layers):
            if i in all_layers_to_unfreeze:
                layer.trainable = True
            else:
                layer.trainable = False
        
        trainable_count = sum(1 for layer in self.base_model.layers if layer.trainable)
        frozen_count = len(self.base_model.layers) - trainable_count
        
        print(f"Unfrozen blocks: {', '.join(blocks_to_unfreeze)}")
        print(f"Trainable layers: {trainable_count}, Frozen layers: {frozen_count}")
    
    def unfreeze_base_model(self, layers_to_unfreeze: int = 20):
        """
        按层数解冻基础模型（兼容旧接口）
        
        Args:
            layers_to_unfreeze: 要解冻的层数（从最后开始）
        """
        if self.base_model is not None:
            if self.base_model_name == 'swintiny':
                print("Warning: Swin Tiny from tensorflow-hub cannot be partially unfrozen.")
                self.base_model.trainable = True
                print("Set entire Swin model as trainable.")
                return
            
            self.base_model.trainable = True
            
            for layer in self.base_model.layers[:-layers_to_unfreeze]:
                layer.trainable = False
            
            print(f"Unfrozen last {layers_to_unfreeze} layers of base model")
        else:
            print("No base model found. This is not a transfer learning model.")
    
    def unfreeze_entire_model(self, learning_rate: float = 1e-5):
        """
        解冻整个模型，用于全网络微调
        
        Args:
            learning_rate: 微调时使用的小学习率，默认1e-5
        """
        if self.base_model is not None:
            self.base_model.trainable = True
            
            if self.base_model_name != 'swintiny':
                for layer in self.base_model.layers:
                    layer.trainable = True
            
            print("Entire base model is now trainable for full fine-tuning")
            print(f"Recommended learning rate: {learning_rate}")
        else:
            print("No base model found. This is not a transfer learning model.")
    
    def compile_model(self, model: Model, learning_rate: float = None):
        if learning_rate is None:
            learning_rate = self.learning_rate
        
        model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        self.model = model
        return model
    
    def get_model(self) -> Model:
        return self.model
    
    def save_model(self, filepath: str):
        if self.model is not None:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            self.model.save(filepath)
            print(f"Model saved to: {filepath}")
        else:
            print("No model to save.")
    
    @staticmethod
    def load_saved_model(filepath: str) -> Model:
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Model file not found: {filepath}")
        
        try:
            custom_objects = {'EnsembleLayer': EnsembleLayer}
            model = load_model(filepath, custom_objects=custom_objects)
            print(f"Model loaded from: {filepath}")
            return model
        except Exception as e:
            print(f"Warning: Failed to load with custom objects: {e}")
            print("Attempting to load without custom objects...")
            model = load_model(filepath)
            print(f"Model loaded from: {filepath}")
            return model
    
    def summary(self):
        if self.model is not None:
            self.model.summary()
        else:
            print("No model built yet.")


class EnsembleModel:
    """
    集成模型类 - 支持多个模型的集成预测
    
    支持的模型:
    - EfficientNet-B3
    - Swin-Tiny 
    - ConvNeXt-Tiny
    
    支持的集成方式:
    - 平均集成 (Average Ensemble)
    - 加权集成 (Weighted Ensemble)
    - 堆叠集成 (Stacking Ensemble)
    """
    
    def __init__(self,
                 input_shape: Tuple[int, int, int] = (224, 224, 3),
                 num_classes: int = None,
                 model_names: List[str] = None,
                 ensemble_method: str = 'average',
                 weights: Optional[List[float]] = None,
                 dropout_rate: float = 0.5):
        """
        初始化集成模型
        
        Args:
            input_shape: 输入形状
            num_classes: 类别数量
            model_names: 要集成的模型名称列表
                支持: 'efficientnetb3', 'swintiny', 'convnexttiny', 'mobilenetv2', 'resnet50'
            ensemble_method: 集成方法
                'average': 平均集成
                'weighted': 加权集成
                'stacking': 堆叠集成
            weights: 加权集成时的权重列表
            dropout_rate: Dropout率
        """
        self.input_shape = input_shape
        self.num_classes = num_classes
        
        if model_names is None:
            model_names = ['efficientnetb3', 'swintiny', 'convnexttiny']
        self.model_names = [name.lower() for name in model_names]
        
        self.ensemble_method = ensemble_method.lower()
        self.weights = weights
        self.dropout_rate = dropout_rate
        
        self.model = None
        self.base_models = {}
        self.sub_models = {}
    
    def _create_sub_model(self, base_model_name: str) -> Model:
        """
        创建单个子模型
        
        Args:
            base_model_name: 基础模型名称
        
        Returns:
            子模型
        """
        inputs = Input(shape=self.input_shape)
        
        dog_model = DogBreedModel(
            input_shape=self.input_shape,
            num_classes=self.num_classes,
            dropout_rate=self.dropout_rate
        )
        
        base_model, _ = dog_model._get_base_model(base_model_name)
        base_model.trainable = False
        
        if base_model_name == 'swintiny':
            features = base_model(inputs)
        else:
            features = base_model(inputs, training=False)
        
        x = GlobalAveragePooling2D()(features)
        x = Dense(1024, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        outputs = Dense(self.num_classes, activation='softmax', name=f'{base_model_name}_output')(x)
        
        model = Model(inputs=inputs, outputs=outputs, name=f'{base_model_name}_model')
        
        self.base_models[base_model_name] = base_model
        
        return model
    
    def build_ensemble_model(self) -> Model:
        """
        构建集成模型
        
        Returns:
            完整的集成模型
        """
        inputs = Input(shape=self.input_shape)
        
        sub_outputs = []
        
        for model_name in self.model_names:
            print(f"Building sub-model: {model_name}")
            sub_model = self._create_sub_model(model_name)
            self.sub_models[model_name] = sub_model
            output = sub_model(inputs)
            sub_outputs.append(output)
        
        if self.ensemble_method == 'average':
            print("Using average ensemble")
            ensemble_output = Average()(sub_outputs)
            
        elif self.ensemble_method == 'weighted':
            print(f"Using weighted ensemble with weights: {self.weights}")
            if self.weights is None:
                self.weights = [1.0] * len(sub_outputs)
            
            weighted_outputs = []
            for i, (output, weight) in enumerate(zip(sub_outputs, self.weights)):
                weighted = Lambda(lambda x, w=w: x * w, name=f'weight_{i}')(output)
                weighted_outputs.append(weighted)
            
            total_weight = sum(self.weights)
            ensemble_output = Lambda(
                lambda x: tf.add_n(x) / total_weight,
                name='weighted_average'
            )(weighted_outputs)
            
        elif self.ensemble_method == 'stacking':
            print("Using stacking ensemble")
            concatenated = concatenate(sub_outputs, name='concat_outputs')
            x = Dense(512, activation='relu')(concatenated)
            x = BatchNormalization()(x)
            x = Dropout(self.dropout_rate)(x)
            x = Dense(256, activation='relu')(x)
            x = BatchNormalization()(x)
            x = Dropout(self.dropout_rate)(x)
            ensemble_output = Dense(self.num_classes, activation='softmax', name='stacking_output')(x)
            
        else:
            raise ValueError(f"Unsupported ensemble method: {self.ensemble_method}")
        
        model = Model(inputs=inputs, outputs=ensemble_output, name='ensemble_model')
        
        self.model = model
        return model
    
    def unfreeze_sub_model(self, model_name: str, blocks_to_unfreeze: List[str] = None):
        """
        解冻指定子模型的某些block
        
        Args:
            model_name: 子模型名称
            blocks_to_unfreeze: 要解冻的block列表
        """
        if model_name not in self.sub_models:
            print(f"Sub-model {model_name} not found")
            return
        
        if model_name not in self.base_models:
            print(f"Base model for {model_name} not found")
            return
        
        base_model = self.base_models[model_name]
        
        if model_name == 'swintiny':
            print(f"Unfreezing entire Swin-Tiny model (hub.KerasLayer limitation)")
            base_model.trainable = True
            return
        
        base_model.trainable = True
        
        dog_model = DogBreedModel()
        block_indices = dog_model._get_block_indices(model_name)
        
        if blocks_to_unfreeze is None:
            blocks_to_unfreeze = ['block4']
        
        all_layers_to_unfreeze = set()
        for block in blocks_to_unfreeze:
            if block in block_indices:
                all_layers_to_unfreeze.update(block_indices[block])
        
        for i, layer in enumerate(base_model.layers):
            layer.trainable = i in all_layers_to_unfreeze
        
        trainable_count = sum(1 for layer in base_model.layers if layer.trainable)
        print(f"Unfrozen {model_name} blocks: {', '.join(blocks_to_unfreeze)}")
        print(f"Trainable layers in {model_name}: {trainable_count}")
    
    def unfreeze_all_sub_models(self, blocks_to_unfreeze: List[str] = None):
        """
        解冻所有子模型的某些block
        
        Args:
            blocks_to_unfreeze: 要解冻的block列表
        """
        for model_name in self.model_names:
            print(f"\nUnfreezing {model_name}...")
            self.unfreeze_sub_model(model_name, blocks_to_unfreeze)
    
    def compile_ensemble(self, learning_rate: float = 1e-4):
        """
        编译集成模型
        
        Args:
            learning_rate: 学习率
        """
        if self.model is None:
            raise ValueError("Ensemble model not built yet. Call build_ensemble_model() first.")
        
        self.model.compile(
            optimizer=Adam(learning_rate=learning_rate),
            loss='categorical_crossentropy',
            metrics=['accuracy', 'top_k_categorical_accuracy']
        )
        print(f"Ensemble model compiled with learning rate: {learning_rate}")
        return self.model
    
    def get_model(self) -> Model:
        return self.model
    
    def save_model(self, filepath: str):
        if self.model is not None:
            os.makedirs(os.path.dirname(filepath), exist_ok=True)
            self.model.save(filepath)
            print(f"Ensemble model saved to: {filepath}")
        else:
            print("No ensemble model to save.")
    
    @staticmethod
    def load_ensemble_model(filepath: str) -> Model:
        """
        加载保存的集成模型
        
        Args:
            filepath: 模型路径
        
        Returns:
            加载的模型
        """
        custom_objects = {'EnsembleLayer': EnsembleLayer}
        return DogBreedModel.load_saved_model(filepath)
    
    def summary(self):
        if self.model is not None:
            self.model.summary()
            print("\nSub-modules:")
            for name, model in self.sub_models.items():
                print(f"\n  {name}:")
                model.summary()
        else:
            print("No ensemble model built yet.")
