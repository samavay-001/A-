"""
生产环境配置 - 新浪数据源优化版
"""
import os

# 基础配置
PRODUCTION_CONFIG = {
    'cache_enabled': True,
    'cache_dir': 'data/cache',
    'log_dir': 'logs',
    'output_dir': 'output',
    
    # API重试配置
    'max_retries': 3,
    'retry_delays': [2, 4, 8],  # 指数退避
    
    # 请求频率控制（避免IP封禁）
    'request_delay_min': 0.5,   # 最小请求间隔(秒)
    'request_delay_max': 2.0,   # 最大请求间隔(秒)
    
    # 缓存过期时间
    'cache_expiry_hours': {
        'stock_list': 24,      # 股票列表缓存24小时
        'daily_data': 1,       # 日线数据缓存1小时  
        'history_data': 24,    # 历史数据缓存24小时
        'zt_pool': 1           # 涨停股池缓存1小时
    }
}

# 数据源优先级配置
DATA_SOURCE_CONFIG = {
    'primary': 'sina',      # 主数据源：新浪
    'fallback': 'eastmoney' # 备用数据源：东财
}