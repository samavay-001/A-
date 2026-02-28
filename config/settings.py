"""
系统配置文件
"""
import os

# 系统配置
SYSTEM_CONFIG = {
    'data_dir': 'data',
    'output_dir': 'output', 
    'log_dir': 'logs',
    'cache_enabled': True,
    'cache_dir': 'cache',
    'max_retries': 5,
    'retry_delay': 2,
    'request_interval': 1.0,  # 请求间隔(秒)，避免IP封禁
    'cache_ttl_days': 7       # 缓存有效期(天)
}

# 模型配置  
MODEL_CONFIG = {
    'probability_threshold': 0.5,
    'top_n': 5,
    'calibration_offset': 78.0,      # 默认偏移量（自适应时会被覆盖）
    'calibration_scale': 12.0,       # 默认缩放因子（自适应时会被覆盖）  
    'max_probability': 0.82,
    'use_adaptive_calibration': True  # 启用自适应校准
}