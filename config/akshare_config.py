"""
AkShare 配置文件 - 优化版
"""
import os

AKSHARE_CONFIG = {
    'cache_enabled': True,
    'cache_dir': os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'cache'),
    'retry_attempts': 5,  # 增加重试次数
    'retry_delay': 3,     # 增加重试延迟
    'timeout': 30,        # 增加超时时间
    'batch_size': 50,     # 批量处理大小
}

# 数据单位转换常量
UNIT_CONVERSION = {
    'amount_yuan_to_wan': 10000,      # 成交额: 元 → 万元
    'market_cap_yuan_to_yi': 100000000, # 市值: 元 → 亿元
    'volume_shares_to_hand': 100       # 成交量: 股 → 手 (AkShare已提供手数)
}