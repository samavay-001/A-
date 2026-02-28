#!/usr/bin/env python3
"""
ML训练准备 - 基于历史概率跟踪数据训练校准模型
"""
import pandas as pd
import numpy as np
import os
import sys
import logging
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score
import lightgbm as lgb

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.settings import SYSTEM_CONFIG

def setup_logging():
    """设置日志"""
    log_dir = SYSTEM_CONFIG['log_dir']
    os.makedirs(log_dir, exist_ok=True)
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(os.path.join(log_dir, 'system.log')),
            logging.StreamHandler()
        ]
    )

def prepare_training_data(tracking_file: str = None):
    """准备训练数据"""
    logger = logging.getLogger(__name__)
    
    if tracking_file is None:
        tracking_file = os.path.join(SYSTEM_CONFIG['output_dir'], 'probability_tracking.csv')
    
    if not os.path.exists(tracking_file):
        logger.error(f"Tracking file not found: {tracking_file}")
        return None, None
    
    try:
        # 读取跟踪数据
        df = pd.read_csv(tracking_file)
        logger.info(f"Loaded {len(df)} tracking records")
        
        # 过滤有效数据
        df = df[df['reached'].notna() & df['closed'].notna()]
        df = df[df['probability'].notna()]
        
        if len(df) == 0:
            logger.warning("No valid training data available")
            return None, None
        
        # 准备特征和标签
        X = df[['probability']].values
        y = df['reached'].astype(int).values  # 预测是否触及涨停
        
        logger.info(f"Prepared training data: {X.shape[0]} samples")
        return X, y
        
    except Exception as e:
        logger.error(f"Error preparing training data: {e}")
        return None, None

def train_logistic_regression(X, y):
    """训练逻辑回归模型"""
    logger = logging.getLogger(__name__)
    
    try:
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 训练模型
        model = LogisticRegression(random_state=42)
        model.fit(X_train, y_train)
        
        # 评估模型
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        accuracy = accuracy_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        logger.info(f"Logistic Regression - Accuracy: {accuracy:.4f}, AUC: {auc:.4f}")
        
        return model
        
    except Exception as e:
        logger.error(f"Error training logistic regression: {e}")
        return None

def train_lightgbm(X, y):
    """训练LightGBM模型"""
    logger = logging.getLogger(__name__)
    
    try:
        # 分割数据
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # 创建数据集
        train_data = lgb.Dataset(X_train, label=y_train)
        test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)
        
        # 设置参数
        params = {
            'objective': 'binary',
            'metric': 'auc',
            'boosting_type': 'gbdt',
            'num_leaves': 31,
            'learning_rate': 0.05,
            'feature_fraction': 0.9,
            'bagging_fraction': 0.8,
            'bagging_freq': 5,
            'verbose': -1,
            'random_state': 42
        }
        
        # 训练模型
        model = lgb.train(
            params,
            train_data,
            num_boost_round=100,
            valid_sets=[test_data],
            early_stopping_rounds=10,
            verbose_eval=False
        )
        
        # 评估模型
        y_pred_proba = model.predict(X_test, num_iteration=model.best_iteration)
        auc = roc_auc_score(y_test, y_pred_proba)
        
        logger.info(f"LightGBM - AUC: {auc:.4f}")
        
        return model
        
    except Exception as e:
        logger.error(f"Error training LightGBM: {e}")
        return None

def main():
    """主训练函数"""
    logger = logging.getLogger(__name__)
    
    try:
        # 准备数据
        X, y = prepare_training_data()
        if X is None or y is None:
            logger.error("Failed to prepare training data")
            return
        
        # 训练模型
        logger.info("Training Logistic Regression model...")
        lr_model = train_logistic_regression(X, y)
        
        logger.info("Training LightGBM model...")
        lgb_model = train_lightgbm(X, y)
        
        # 保存模型
        output_dir = SYSTEM_CONFIG['output_dir']
        os.makedirs(output_dir, exist_ok=True)
        
        if lr_model:
            lr_path = os.path.join(output_dir, 'probability_model_lr.pkl')
            joblib.dump(lr_model, lr_path)
            logger.info(f"Logistic Regression model saved to {lr_path}")
        
        if lgb_model:
            lgb_path = os.path.join(output_dir, 'probability_model_lgb.pkl')
            joblib.dump(lgb_model, lgb_path)
            logger.info(f"LightGBM model saved to {lgb_path}")
        
        logger.info("Model training completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in model training: {e}")
        raise

if __name__ == "__main__":
    setup_logging()
    main()