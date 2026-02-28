"""
活跃度因子计算模块
- 使用sqrt()压缩避免妖股统治
- 不给"0次涨停"奖励（首板加分在评分合成层处理）
- 仅用于妖股降权
"""
import numpy as np
import pandas as pd
from typing import List, Dict

def calculate_activity_score(df: pd.DataFrame, limit_up_counts: Dict[str, int]) -> np.ndarray:
    """
    计算活跃度因子评分（0-100分）
    
    Args:
        df: 股票数据DataFrame
        limit_up_counts: 近20日涨停次数字典 {ts_code: count}
        
    Returns:
        activity_scores: 活跃度评分数组 (0-100)
    """
    # 获取涨停次数
    ts_codes = df['ts_code'].tolist()
    counts = np.array([limit_up_counts.get(code, 0) for code in ts_codes])
    
    # 使用sqrt()压缩，避免极端值统治
    # sqrt(0)=0, sqrt(1)=1, sqrt(5)=2.24, sqrt(10)=3.16
    compressed_counts = np.sqrt(counts)
    
    # 归一化到0-100分
    if compressed_counts.max() > 0:
        normalized = (compressed_counts / compressed_counts.max()) * 100
    else:
        normalized = np.zeros_like(compressed_counts)
    
    # 确保分数在合理范围内
    activity_scores = np.clip(normalized, 0, 100)
    
    return activity_scores