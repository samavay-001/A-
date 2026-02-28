"""
收盘强度因子计算
公式: (close - low) / (high - low)
保护机制: 当 high == low 时返回1.0（极强信号）
"""
import numpy as np
import pandas as pd

def calculate_close_strength(df: pd.DataFrame) -> pd.Series:
    """
    计算收盘强度因子
    
    Args:
        df: 包含 OHLC 数据的 DataFrame
        
    Returns:
        pd.Series: 收盘强度评分 (0-1)
    """
    eps = 1e-8
    high = df['high']
    low = df['low'] 
    close = df['close']
    
    # 计算价格区间
    price_range = high - low
    
    # 处理极端窄幅情况 (high == low)
    close_strength = np.where(
        price_range < eps,
        1.0,  # 极强信号
        (close - low) / np.maximum(price_range, eps)
    )
    
    # 确保结果在合理范围内
    close_strength = np.clip(close_strength, 0.0, 1.0)
    
    return pd.Series(close_strength, index=df.index)