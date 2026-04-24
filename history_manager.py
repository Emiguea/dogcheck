import os
import sqlite3
import hashlib
import json
from datetime import datetime
from typing import Dict, List, Optional, Any, Tuple
from contextlib import contextmanager
from pathlib import Path

import config


class DatabaseManager:
    """
    SQLite数据库管理器 - 管理预测历史和用户反馈
    
    数据库表结构：
    1. predictions - 预测记录（每次预测）
    2. dog_predictions - 每只狗的预测结果
    3. user_feedback - 用户反馈
    4. feedback_stats - 反馈统计（视图）
    """
    
    def __init__(self, db_path: str = None):
        """
        初始化数据库管理器
        
        Args:
            db_path: SQLite数据库文件路径
        """
        self.db_path = db_path or config.DB_PATH
        self._ensure_db_directory()
        self._init_database()
        
    def _ensure_db_directory(self):
        """确保数据库目录存在"""
        db_dir = os.path.dirname(self.db_path)
        if db_dir and not os.path.exists(db_dir):
            os.makedirs(db_dir, exist_ok=True)
            
    @contextmanager
    def get_connection(self):
        """获取数据库连接的上下文管理器"""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row  # 让返回的行可以通过列名访问
        try:
            yield conn
        finally:
            conn.close()
            
    def _init_database(self):
        """初始化数据库表结构"""
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # 1. 预测记录表 - 存储每次预测的元数据
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    image_path TEXT NOT NULL,
                    image_hash TEXT,
                    prediction_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                    model_used TEXT,
                    multi_dog_enabled INTEGER DEFAULT 0,
                    total_dogs_detected INTEGER DEFAULT 0,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            ''')
            
            # 2. 狗预测结果表 - 存储每只狗的详细预测
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS dog_predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    prediction_id INTEGER NOT NULL,
                    dog_index INTEGER NOT NULL,
                    predicted_breed TEXT NOT NULL,
                    confidence REAL,
                    detection_confidence REAL,
                    bbox_x1 REAL,
                    bbox_y1 REAL,
                    bbox_x2 REAL,
                    bbox_y2 REAL,
                    top_predictions TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (prediction_id) REFERENCES predictions (id)
                )
            ''')
            
            # 3. 用户反馈表 - 存储用户标记的错误预测
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_feedback (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    dog_prediction_id INTEGER,
                    prediction_id INTEGER,
                    feedback_time DATETIME DEFAULT CURRENT_TIMESTAMP,
                    feedback_type TEXT NOT NULL,
                    correct_breed TEXT,
                    user_comment TEXT,
                    status TEXT DEFAULT 'pending',
                    reviewer_comment TEXT,
                    reviewed_at DATETIME,
                    reviewed_by TEXT,
                    image_saved_path TEXT,
                    created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (dog_prediction_id) REFERENCES dog_predictions (id),
                    FOREIGN KEY (prediction_id) REFERENCES predictions (id)
                )
            ''')
            
            # 创建索引加速查询
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_predictions_hash ON predictions (image_hash)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_predictions_time ON predictions (prediction_time)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_dog_predictions_prediction ON dog_predictions (prediction_id)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_feedback_status ON user_feedback (status)')
            cursor.execute('CREATE INDEX IF NOT EXISTS idx_feedback_type ON user_feedback (feedback_type)')
            
            conn.commit()
            
    @staticmethod
    def calculate_image_hash(image_path: str) -> str:
        """
        计算图片的MD5哈希值，用于去重
        
        Args:
            image_path: 图片路径
            
        Returns:
            MD5哈希字符串
        """
        try:
            with open(image_path, 'rb') as f:
                return hashlib.md5(f.read()).hexdigest()
        except Exception:
            return None
            
    def save_prediction(
        self,
        image_path: str,
        model_used: str,
        multi_dog_enabled: bool,
        dog_results: List[Dict[str, Any]],
        image_hash: str = None
    ) -> int:
        """
        保存一次预测到数据库
        
        Args:
            image_path: 图片路径
            model_used: 使用的模型路径
            multi_dog_enabled: 是否启用多狗检测
            dog_results: 每只狗的预测结果列表
            image_hash: 图片哈希（如果已计算）
            
        Returns:
            prediction_id: 预测记录ID
        """
        if not config.HISTORY_CONFIG.get('save_predictions', True):
            return None
            
        # 计算图片哈希（如果未提供）
        if image_hash is None:
            image_hash = self.calculate_image_hash(image_path)
            
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # 插入预测主记录
            cursor.execute('''
                INSERT INTO predictions (image_path, image_hash, model_used, multi_dog_enabled, total_dogs_detected)
                VALUES (?, ?, ?, ?, ?)
            ''', (
                image_path,
                image_hash,
                model_used,
                1 if multi_dog_enabled else 0,
                len(dog_results)
            ))
            
            prediction_id = cursor.lastrowid
            
            # 插入每只狗的预测结果
            for dog_idx, dog_result in enumerate(dog_results):
                # 提取边界框
                bbox = dog_result.get('bbox', {})
                
                # 序列化Top预测为JSON
                top_predictions = dog_result.get('top_predictions', [])
                top_predictions_json = json.dumps(top_predictions, ensure_ascii=False) if top_predictions else None
                
                cursor.execute('''
                    INSERT INTO dog_predictions (
                        prediction_id, dog_index, predicted_breed, confidence,
                        detection_confidence, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                        top_predictions
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    prediction_id,
                    dog_idx,
                    dog_result.get('predicted_breed'),
                    dog_result.get('confidence'),
                    dog_result.get('detection_confidence'),
                    bbox.get('x1'),
                    bbox.get('y1'),
                    bbox.get('x2'),
                    bbox.get('y2'),
                    top_predictions_json
                ))
                
            conn.commit()
            return prediction_id
            
    def get_recent_predictions(self, limit: int = 50) -> List[Dict]:
        """
        获取最近的预测记录
        
        Args:
            limit: 返回记录数量限制
            
        Returns:
            预测记录列表
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT * FROM predictions 
                ORDER BY prediction_time DESC 
                LIMIT ?
            ''', (limit,))
            
            rows = cursor.fetchall()
            return [dict(row) for row in rows]
            
    def get_prediction_details(self, prediction_id: int) -> Optional[Dict]:
        """
        获取预测的详细信息，包括所有狗的预测结果
        
        Args:
            prediction_id: 预测记录ID
            
        Returns:
            包含详细信息的字典，不存在则返回None
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # 获取预测主记录
            cursor.execute('SELECT * FROM predictions WHERE id = ?', (prediction_id,))
            prediction_row = cursor.fetchone()
            
            if prediction_row is None:
                return None
                
            prediction = dict(prediction_row)
            
            # 获取所有狗的预测结果
            cursor.execute('''
                SELECT * FROM dog_predictions 
                WHERE prediction_id = ? 
                ORDER BY dog_index
            ''', (prediction_id,))
            
            dog_rows = cursor.fetchall()
            dogs = []
            
            for row in dog_rows:
                dog_dict = dict(row)
                # 反序列化Top预测
                if dog_dict.get('top_predictions'):
                    try:
                        dog_dict['top_predictions'] = json.loads(dog_dict['top_predictions'])
                    except:
                        dog_dict['top_predictions'] = []
                dogs.append(dog_dict)
                
            prediction['dog_predictions'] = dogs
            return prediction
            
    def search_predictions(
        self,
        image_path: str = None,
        image_hash: str = None,
        breed: str = None,
        start_time: datetime = None,
        end_time: datetime = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        搜索预测记录
        
        Args:
            image_path: 按图片路径搜索
            image_hash: 按图片哈希搜索
            breed: 按预测品种搜索
            start_time: 开始时间
            end_time: 结束时间
            limit: 返回数量限制
            
        Returns:
            匹配的预测记录列表
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            query = '''
                SELECT DISTINCT p.* FROM predictions p
                LEFT JOIN dog_predictions dp ON p.id = dp.prediction_id
                WHERE 1=1
            '''
            params = []
            
            if image_path:
                query += ' AND p.image_path LIKE ?'
                params.append(f'%{image_path}%')
                
            if image_hash:
                query += ' AND p.image_hash = ?'
                params.append(image_hash)
                
            if breed:
                query += ' AND dp.predicted_breed LIKE ?'
                params.append(f'%{breed}%')
                
            if start_time:
                query += ' AND p.prediction_time >= ?'
                params.append(start_time.isoformat())
                
            if end_time:
                query += ' AND p.prediction_time <= ?'
                params.append(end_time.isoformat())
                
            query += ' ORDER BY p.prediction_time DESC LIMIT ?'
            params.append(limit)
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            return [dict(row) for row in rows]
            
    def add_feedback(
        self,
        dog_prediction_id: int = None,
        prediction_id: int = None,
        feedback_type: str = 'wrong_breed',
        correct_breed: str = None,
        user_comment: str = None,
        image_saved_path: str = None
    ) -> int:
        """
        添加用户反馈
        
        Args:
            dog_prediction_id: 狗预测记录ID（可选，针对特定狗）
            prediction_id: 预测记录ID（可选，针对整张图片）
            feedback_type: 反馈类型
            correct_breed: 用户认为的正确品种
            user_comment: 用户备注
            image_saved_path: 图片保存路径（如果保存了）
            
        Returns:
            feedback_id: 反馈记录ID
        """
        # 验证反馈类型
        valid_types = list(config.FEEDBACK_TYPES.keys())
        if feedback_type not in valid_types:
            raise ValueError(f"Invalid feedback type. Valid types: {valid_types}")
            
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                INSERT INTO user_feedback (
                    dog_prediction_id, prediction_id, feedback_type,
                    correct_breed, user_comment, image_saved_path, status
                ) VALUES (?, ?, ?, ?, ?, ?, 'pending')
            ''', (
                dog_prediction_id,
                prediction_id,
                feedback_type,
                correct_breed,
                user_comment,
                image_saved_path
            ))
            
            feedback_id = cursor.lastrowid
            conn.commit()
            
            return feedback_id
            
    def get_feedback(
        self,
        status: str = None,
        feedback_type: str = None,
        limit: int = 100
    ) -> List[Dict]:
        """
        获取用户反馈记录
        
        Args:
            status: 按状态筛选
            feedback_type: 按反馈类型筛选
            limit: 返回数量限制
            
        Returns:
            反馈记录列表
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            query = 'SELECT * FROM user_feedback WHERE 1=1'
            params = []
            
            if status:
                query += ' AND status = ?'
                params.append(status)
                
            if feedback_type:
                query += ' AND feedback_type = ?'
                params.append(feedback_type)
                
            query += ' ORDER BY feedback_time DESC LIMIT ?'
            params.append(limit)
            
            cursor.execute(query, params)
            rows = cursor.fetchall()
            
            return [dict(row) for row in rows]
            
    def update_feedback_status(
        self,
        feedback_id: int,
        status: str,
        reviewer_comment: str = None,
        reviewed_by: str = None
    ) -> bool:
        """
        更新反馈状态（审核、标记为已用于训练等）
        
        Args:
            feedback_id: 反馈记录ID
            status: 新状态
            reviewer_comment: 审核备注
            reviewed_by: 审核者
            
        Returns:
            是否成功
        """
        # 验证状态
        valid_statuses = list(config.FEEDBACK_STATUS.keys())
        if status not in valid_statuses:
            raise ValueError(f"Invalid status. Valid statuses: {valid_statuses}")
            
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            cursor.execute('''
                UPDATE user_feedback 
                SET status = ?, reviewer_comment = ?, reviewed_by = ?, reviewed_at = CURRENT_TIMESTAMP
                WHERE id = ?
            ''', (status, reviewer_comment, reviewed_by, feedback_id))
            
            conn.commit()
            return cursor.rowcount > 0
            
    def get_feedback_statistics(self) -> Dict[str, Any]:
        """
        获取反馈统计信息
        
        Returns:
            统计信息字典
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            stats = {}
            
            # 按状态统计
            cursor.execute('''
                SELECT status, COUNT(*) as count 
                FROM user_feedback 
                GROUP BY status
            ''')
            stats['by_status'] = {row['status']: row['count'] for row in cursor.fetchall()}
            
            # 按类型统计
            cursor.execute('''
                SELECT feedback_type, COUNT(*) as count 
                FROM user_feedback 
                GROUP BY feedback_type
            ''')
            stats['by_type'] = {row['feedback_type']: row['count'] for row in cursor.fetchall()}
            
            # 总数
            cursor.execute('SELECT COUNT(*) as count FROM user_feedback')
            stats['total'] = cursor.fetchone()['count']
            
            return stats
            
    def export_feedback_for_training(
        self,
        status_filter: str = 'reviewed',
        output_dir: str = None
    ) -> Dict[str, List[str]]:
        """
        导出已审核的反馈数据用于模型训练
        
        Args:
            status_filter: 要导出的反馈状态
            output_dir: 输出目录（如果提供，会复制图片并按品种分类）
            
        Returns:
            按品种分类的图片路径字典
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            
            # 获取符合条件的反馈
            cursor.execute('''
                SELECT uf.*, dp.predicted_breed, dp.dog_index, p.image_path, p.multi_dog_enabled
                FROM user_feedback uf
                LEFT JOIN dog_predictions dp ON uf.dog_prediction_id = dp.id
                LEFT JOIN predictions p ON uf.prediction_id = p.id
                WHERE uf.status = ? AND uf.correct_breed IS NOT NULL
            ''', (status_filter,))
            
            rows = cursor.fetchall()
            
            # 按正确品种分组
            training_data = {}
            
            for row in rows:
                correct_breed = row['correct_breed']
                image_path = row['image_path']
                
                if correct_breed and image_path and os.path.exists(image_path):
                    if correct_breed not in training_data:
                        training_data[correct_breed] = []
                    training_data[correct_breed].append(image_path)
                    
                    # 如果指定了输出目录，复制图片
                    if output_dir:
                        self._prepare_feedback_image(row, output_dir)
                        
            # 标记这些反馈为已用于训练
            cursor.execute('''
                UPDATE user_feedback 
                SET status = 'used_for_training' 
                WHERE status = ? AND correct_breed IS NOT NULL
            ''', (status_filter,))
            conn.commit()
            
            return training_data
            
    def _prepare_feedback_image(self, row: sqlite3.Row, output_dir: str):
        """
        准备反馈图片用于训练（复制到指定目录并按品种分类）
        
        Args:
            row: 数据库行
            output_dir: 输出目录
        """
        import shutil
        
        correct_breed = row['correct_breed']
        image_path = row['image_path']
        
        if not (correct_breed and image_path and os.path.exists(image_path)):
            return
            
        # 创建品种目录
        breed_dir = os.path.join(output_dir, correct_breed)
        os.makedirs(breed_dir, exist_ok=True)
        
        # 生成唯一文件名
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        ext = os.path.splitext(image_path)[1] or '.jpg'
        filename = f'feedback_{timestamp}_{row["dog_index"] or 0}{ext}'
        dest_path = os.path.join(breed_dir, filename)
        
        # 复制图片
        try:
            shutil.copy2(image_path, dest_path)
        except Exception as e:
            print(f"Warning: Failed to copy image {image_path}: {e}")
            
    def get_pending_feedback_count(self) -> int:
        """
        获取待处理反馈数量
        
        Returns:
            待处理反馈数量
        """
        with self.get_connection() as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT COUNT(*) as count FROM user_feedback WHERE status = 'pending'
            ''')
            return cursor.fetchone()['count']


# 全局数据库管理器实例
_db_manager = None


def get_db_manager() -> DatabaseManager:
    """
    获取全局数据库管理器实例（单例模式）
    
    Returns:
        DatabaseManager实例
    """
    global _db_manager
    if _db_manager is None:
        _db_manager = DatabaseManager()
    return _db_manager


def save_prediction_to_history(
    image_path: str,
    model_used: str,
    multi_dog_enabled: bool,
    dog_results: List[Dict[str, Any]]
) -> Optional[int]:
    """
    便捷函数：保存预测到历史记录
    
    Args:
        image_path: 图片路径
        model_used: 使用的模型
        multi_dog_enabled: 是否启用多狗检测
        dog_results: 狗预测结果列表
        
    Returns:
        prediction_id或None
    """
    if not config.HISTORY_CONFIG.get('save_predictions', True):
        return None
        
    try:
        db = get_db_manager()
        return db.save_prediction(
            image_path=image_path,
            model_used=model_used,
            multi_dog_enabled=multi_dog_enabled,
            dog_results=dog_results
        )
    except Exception as e:
        print(f"Warning: Failed to save prediction to history: {e}")
        return None


def add_user_feedback_from_prediction(
    prediction_id: int,
    dog_index: int = None,
    feedback_type: str = 'wrong_breed',
    correct_breed: str = None,
    user_comment: str = None
) -> Optional[int]:
    """
    便捷函数：从预测记录添加用户反馈
    
    Args:
        prediction_id: 预测记录ID
        dog_index: 狗索引（如果是多狗检测）
        feedback_type: 反馈类型
        correct_breed: 正确品种
        user_comment: 用户备注
        
    Returns:
        feedback_id或None
    """
    try:
        db = get_db_manager()
        
        # 如果指定了dog_index，查找对应的dog_prediction_id
        dog_prediction_id = None
        if dog_index is not None:
            with db.get_connection() as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT id FROM dog_predictions 
                    WHERE prediction_id = ? AND dog_index = ?
                ''', (prediction_id, dog_index))
                row = cursor.fetchone()
                if row:
                    dog_prediction_id = row['id']
                    
        return db.add_feedback(
            dog_prediction_id=dog_prediction_id,
            prediction_id=prediction_id,
            feedback_type=feedback_type,
            correct_breed=correct_breed,
            user_comment=user_comment
        )
    except Exception as e:
        print(f"Warning: Failed to add feedback: {e}")
        return None
