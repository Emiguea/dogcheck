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

# 微调策略配置
FINETUNE_STRATEGY = 'progressive'  # 可选: 'none', 'simple', 'progressive', 'full'
FINE_TUNE_LEARNING_RATE = 1e-5  # 微调时使用的小学习率
FINETUNE_LAYERS = 20  # simple策略时解冻的层数

# 模型配置
BASE_MODEL = 'mobilenetv2'  # 可选: 'mobilenetv2', 'resnet50', 'efficientnetb3', 'convnexttiny', 'swintiny'

# 集成模型配置
USE_ENSEMBLE = False
ENSEMBLE_MODELS = ['efficientnetb3', 'swintiny', 'convnexttiny']
ENSEMBLE_METHOD = 'average'  # 可选: 'average', 'weighted', 'stacking'
ENSEMBLE_WEIGHTS = None  # 加权集成时的权重，例如 [0.4, 0.3, 0.3]

# 预处理配置
# 不同模型的预处理方式：
# 'mobilenetv2': 像素值缩放到 [-1, 1]
# 'resnet50': ImageNet 均值中心化
# 'efficientnetb3': 像素值缩放到 [-1, 1] (与 MobileNetV2 相同)
# 'convnexttiny': ImageNet 标准化 (均值和标准差)
# 'swintiny': 像素值缩放到 [0, 1]
PREPROCESSING_MODE = 'mobilenetv2'  # 默认使用 MobileNetV2 的预处理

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

# ========== 多狗检测相关配置 ==========
# YOLOv8目标检测模型配置
YOLO_MODEL_NAME = 'yolov8n.pt'  # 使用nano版本，速度快
YOLO_CONFIDENCE_THRESHOLD = 0.25  # 检测置信度阈值
YOLO_IOU_THRESHOLD = 0.45  # NMS的IOU阈值

# COCO数据集中狗的类别ID（YOLOv8使用的COCO类别）
DOG_CLASS_IDS = [16]  # COCO数据集中类别16是'dog'

# 多狗检测时，裁剪区域的扩展比例（避免裁剪太近）
DETECTION_CROP_PADDING = 0.1  # 10%的padding

# 多狗检测可视化配置
MULTI_DOG_VISUALIZE = {
    'show_labels': True,  # 显示标签
    'show_confidence': True,  # 显示置信度
    'box_color': (0, 255, 0),  # 框颜色（RGB）
    'text_color': (255, 255, 255),  # 文字颜色
    'box_thickness': 2,  # 框线条粗细
    'font_scale': 0.6,  # 字体大小
}

# ========== 进度条配置 ==========
PROGRESS_BAR = {
    'enabled': True,  # 是否启用进度条
    'leave': True,  # 完成后是否保留进度条
    'ncols': 80,  # 进度条宽度
    'unit': 'img',  # 单位
    'colour': 'green',  # 进度条颜色
}

# ========== 训练可视化配置 ==========
TRAIN_VISUALIZATION = {
    # 是否启用实时可视化（会弹出matplotlib窗口）
    # 注意：某些环境下实时可视化可能与tqdm进度条冲突
    'realtime_enabled': False,  # 默认关闭，避免冲突
    
    # 更新频率（每多少个epoch更新一次可视化）
    'update_freq': 2,
    
    # 是否在训练结束后保存可视化图像
    'save_enabled': True,
    
    # matplotlib后端设置
    # 'auto': 自动选择（可能不显示窗口）
    # 'TkAgg': 使用Tkinter后端（需要安装tkinter）
    # 'Qt5Agg': 使用Qt5后端（需要安装PyQt5）
    # 'Agg': 非GUI后端（只保存图像，不显示窗口）
    'matplotlib_backend': 'Agg',
    
    # 可视化图像DPI
    'dpi': 300,
}

# ========== SQLite历史记录和反馈配置 ==========
# 数据库文件路径
DB_DIR = os.path.join(BASE_DIR, 'db')
DB_PATH = os.path.join(DB_DIR, 'dogcheck.db')

# 反馈数据存储目录（用于存储用户标记的错误样本）
FEEDBACK_DATA_DIR = os.path.join(DATA_DIR, 'feedback')

# 历史记录配置
HISTORY_CONFIG = {
    # 是否保存预测历史
    'save_predictions': True,
    
    # 每次预测保存的最大数量（用于去重）
    'max_similar_predictions': 5,
    
    # 图片哈希算法（用于去重）
    'hash_algorithm': 'md5',
}

# 反馈类型定义
FEEDBACK_TYPES = {
    'wrong_breed': '品种预测错误',      # 用户认为预测品种错误
    'false_positive': '错误检测',         # 没有狗被错误检测为有狗
    'false_negative': '漏检',           # 有狗但没有检测到
    'other': '其他问题',
}

# 反馈状态
FEEDBACK_STATUS = {
    'pending': '待处理',
    'reviewed': '已审核',
    'used_for_training': '已用于训练',
    'rejected': '已拒绝',
}

# 确保必要的目录存在
def ensure_dirs():
    for dir_path in [DATA_DIR, MODEL_DIR, TRAIN_DIR, VALID_DIR, TEST_DIR, DB_DIR, FEEDBACK_DATA_DIR]:
        if not os.path.exists(dir_path):
            os.makedirs(dir_path)
            print(f"Created directory: {dir_path}")
