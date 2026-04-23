import os
import numpy as np
from typing import Tuple, Optional
import tensorflow as tf
from tensorflow.keras.models import Model, load_model
from tensorflow.keras.layers import (
    Input, Conv2D, MaxPooling2D, GlobalAveragePooling2D,
    Dense, Dropout, BatchNormalization, Flatten, concatenate
)
from tensorflow.keras.applications import MobileNetV2, ResNet50
from tensorflow.keras.optimizers import Adam
import config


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
    
    def build_custom_cnn(self) -> Model:
        inputs = Input(shape=self.input_shape)
        
        # 第一层级特征提取 - 边缘和纹理
        x1 = Conv2D(32, (3, 3), activation='relu', padding='same')(inputs)
        x1 = BatchNormalization()(x1)
        x1 = Conv2D(32, (3, 3), activation='relu', padding='same')(x1)
        x1 = MaxPooling2D((2, 2))(x1)
        
        # 第二层级特征提取 - 简单形状
        x2 = Conv2D(64, (3, 3), activation='relu', padding='same')(x1)
        x2 = BatchNormalization()(x2)
        x2 = Conv2D(64, (3, 3), activation='relu', padding='same')(x2)
        x2 = MaxPooling2D((2, 2))(x2)
        
        # 第三层级特征提取 - 复杂特征
        x3 = Conv2D(128, (3, 3), activation='relu', padding='same')(x2)
        x3 = BatchNormalization()(x3)
        x3 = Conv2D(128, (3, 3), activation='relu', padding='same')(x3)
        x3 = MaxPooling2D((2, 2))(x3)
        
        # 第四层级特征提取 - 高级语义特征
        x4 = Conv2D(256, (3, 3), activation='relu', padding='same')(x3)
        x4 = BatchNormalization()(x4)
        x4 = Conv2D(256, (3, 3), activation='relu', padding='same')(x4)
        x4 = MaxPooling2D((2, 2))(x4)
        
        # 多层级特征融合
        gap1 = GlobalAveragePooling2D()(x1)
        gap2 = GlobalAveragePooling2D()(x2)
        gap3 = GlobalAveragePooling2D()(x3)
        gap4 = GlobalAveragePooling2D()(x4)
        
        combined = concatenate([gap1, gap2, gap3, gap4])
        
        # 分类器
        x = Dense(512, activation='relu')(combined)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        x = Dense(256, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        return model
    
    def build_transfer_learning_model(self, base_model_name: str = 'mobilenetv2') -> Model:
        inputs = Input(shape=self.input_shape)
        
        if base_model_name.lower() == 'mobilenetv2':
            base_model = MobileNetV2(
                input_shape=self.input_shape,
                include_top=False,
                weights='imagenet'
            )
        elif base_model_name.lower() == 'resnet50':
            base_model = ResNet50(
                input_shape=self.input_shape,
                include_top=False,
                weights='imagenet'
            )
        else:
            raise ValueError(f"Unsupported base model: {base_model_name}")
        
        # 冻结基础模型的层
        base_model.trainable = False
        
        # 特征提取
        x = base_model(inputs, training=False)
        x = GlobalAveragePooling2D()(x)
        
        # 自定义分类头
        x = Dense(1024, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        x = Dense(512, activation='relu')(x)
        x = BatchNormalization()(x)
        x = Dropout(self.dropout_rate)(x)
        
        outputs = Dense(self.num_classes, activation='softmax')(x)
        
        model = Model(inputs=inputs, outputs=outputs)
        self.base_model = base_model
        return model
    
    def unfreeze_base_model(self, layers_to_unfreeze: int = 20):
        if self.base_model is not None:
            self.base_model.trainable = True
            
            # 冻结前面的层，只解冻最后几层
            for layer in self.base_model.layers[:-layers_to_unfreeze]:
                layer.trainable = False
            
            print(f"Unfrozen last {layers_to_unfreeze} layers of base model")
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
        
        model = load_model(filepath)
        print(f"Model loaded from: {filepath}")
        return model
    
    def summary(self):
        if self.model is not None:
            self.model.summary()
        else:
            print("No model built yet.")
