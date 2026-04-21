import os

# 项目根目录
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# 数据相关配置
DATA_DIR = os.path.join(BASE_DIR, 'data')
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VALID_DIR = os.path.join(DATA_DIR, 'valid')
TEST_DIR = os.path.join(DATA_DIR, 'test')

# 模型相关配置
MODEL_DIR = os.path.join(BASE_DIR, 'models')
BEST_MODEL_PATH = os.path.join(MODEL_DIR, 'best_model.h5')
LATEST_MODEL_PATH = os.path.join(MODEL_DIR, 'latest_model.h5')

# 训练参数配置
IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.0001
DROPOUT_RATE = 0.5

# 数据增强配置
AUGMENTATION_PARAMS = {
    'rotation_range': 30,
    'width_shift_range': 0.2,
    'height_shift_range': 0.2,
    'shear_range': 0.2,
    'zoom_range': 0.2,
    'horizontal_flip': True,
    'fill_mode': 'nearest'
}

# 预测配置
TOP_K = 5

# 类别文件路径
CLASSES_FILE = os.path.join(MODEL_DIR, 'classes.txt')

# 确保必要的目录存在
def ensure_dirs():
    for dir_path in [DATA_DIR, MODEL_DIR, TRAIN_DIR, VALID_DIR, TEST_DIR]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"Created directory: {dir_path}")
