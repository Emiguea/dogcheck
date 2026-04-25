import os
import numpy as np
from PIL import Image
from tensorflow.keras.preprocessing.image import ImageDataGenerator
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input as mobilenet_preprocess
from tensorflow.keras.applications.resnet50 import preprocess_input as resnet_preprocess
from tensorflow.keras.applications.efficientnet import preprocess_input as efficientnet_preprocess
from tensorflow.keras.applications.convnext import preprocess_input as convnext_preprocess
from typing import Tuple, List, Optional
import config


def get_preprocess_function(model_name: str = None):
    """
    根据模型名称获取对应的预处理函数
    
    Args:
        model_name: 模型名称
        
    Returns:
        预处理函数
    """
    if model_name is None:
        model_name = config.PREPROCESSING_MODE
    
    model_name = model_name.lower()
    
    if model_name in ['mobilenetv2', 'efficientnetb3']:
        return mobilenet_preprocess
    elif model_name == 'resnet50':
        return resnet_preprocess
    elif model_name == 'convnexttiny':
        return convnext_preprocess
    elif model_name == 'swintiny':
        return lambda x: x / 255.0
    else:
        return mobilenet_preprocess


class DataLoader:
    def __init__(self, 
                 image_size: Tuple[int, int] = config.IMAGE_SIZE,
                 batch_size: int = config.BATCH_SIZE,
                 augmentation_params: dict = None,
                 preprocessing_mode: str = None):
        self.image_size = image_size
        self.batch_size = batch_size
        self.augmentation_params = augmentation_params or config.AUGMENTATION_PARAMS
        self.preprocessing_mode = preprocessing_mode or config.PREPROCESSING_MODE
        self.preprocess_input = get_preprocess_function(self.preprocessing_mode)
        self.class_indices = None
        self.num_classes = 0
    
    def create_train_generator(self, train_dir: str, validation_split: float = 0.2):
        train_datagen = ImageDataGenerator(
            preprocessing_function=self.preprocess_input,
            validation_split=validation_split,
            **self.augmentation_params
        )
        
        train_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.image_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='training',
            shuffle=True
        )
        
        validation_generator = train_datagen.flow_from_directory(
            train_dir,
            target_size=self.image_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            subset='validation',
            shuffle=False
        )
        
        self.class_indices = train_generator.class_indices
        self.num_classes = len(self.class_indices)
        self._save_classes()
        
        return train_generator, validation_generator
    
    def create_test_generator(self, test_dir: str):
        test_datagen = ImageDataGenerator(
            preprocessing_function=self.preprocess_input
        )
        
        test_generator = test_datagen.flow_from_directory(
            test_dir,
            target_size=self.image_size,
            batch_size=self.batch_size,
            class_mode='categorical',
            shuffle=False
        )
        
        return test_generator
    
    def load_single_image(self, image_path: str, target_size: Tuple[int, int] = None) -> np.ndarray:
        if target_size is None:
            target_size = self.image_size
        
        img = Image.open(image_path).convert('RGB')
        img = img.resize(target_size)
        img_array = np.array(img)
        img_array = np.expand_dims(img_array, axis=0)
        img_array = self.preprocess_input(img_array)
        
        return img_array
    
    def load_batch_images(self, image_paths: List[str], target_size: Tuple[int, int] = None) -> np.ndarray:
        if target_size is None:
            target_size = self.image_size
        
        images = []
        for image_path in image_paths:
            img_array = self.load_single_image(image_path, target_size)
            images.append(img_array[0])
        
        return np.array(images)
    
    def _save_classes(self):
        if not os.path.exists(config.MODEL_DIR):
            os.makedirs(config.MODEL_DIR)
        
        with open(config.CLASSES_FILE, 'w', encoding='utf-8') as f:
            for class_name, index in sorted(self.class_indices.items(), key=lambda x: x[1]):
                f.write(f"{class_name}\n")
        
        print(f"Classes saved to: {config.CLASSES_FILE}")
    
    @staticmethod
    def load_classes(classes_file: str = config.CLASSES_FILE) -> dict:
        if not os.path.exists(classes_file):
            raise FileNotFoundError(f"Classes file not found: {classes_file}")
        
        classes = {}
        with open(classes_file, 'r', encoding='utf-8') as f:
            for idx, class_name in enumerate(f):
                class_name = class_name.strip()
                if class_name:
                    classes[class_name] = idx
        
        return classes
    
    @staticmethod
    def get_class_name(class_index: int, classes: dict) -> str:
        for name, idx in classes.items():
            if idx == class_index:
                return name
        return "Unknown"
