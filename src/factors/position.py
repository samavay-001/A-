"""
位置因子计算模块
计算股票距离20日新高的相对距离，避免单纯追高
"""
import numpy as np
import pandas as pd
from typing import Union

def calculate_position_score(df: pd.DataFrame, hist_data: dict) -> pd.Series:
    """
    计算位置因子评分 (0-1)
    
    Args:
        df: 当前行情数据DataFrame
        hist_data: 历史数据字典 {ts_code: historical_df}
        
    Returns:
        pd.Series: 位置因子评分 (0-1)
    """
    position_scores = []
    
    for idx, row in df.iterrows():
        ts_code = row['ts_code']
        current_close = row['close']
        
        if ts_code not in hist_data or hist_data[ts_code].empty:
            # 无历史数据，给中等分数
            position_scores.append(0.5)
            continue
            
        hist_df = hist_data[ts_code]
        if len(hist_df) < 20:
            # 历史数据不足，给中等分数
            position_scores.append(0.5)
            continue
            
        # 计算20日最高价
        hh20 = hist_df['high'].tail(20).max()
        
        if hh20 <= 0:
            position_scores.append(0.5)
            continue
            
        # 基础位置逻辑：距离20日新高的相对距离
        if current_close >= hh20:
            # 已创新高，给高分
            base_score = 1.0
        else:
            # 距离新高的相对距离
            distance_ratio = (hh20 - current_close) / hh20
            base_score = max(0.0, 1.0 - distance_ratio)
            
        # 风险控制：对"离新高太近且振幅很大"的股票结合分歧风险惩罚
        # 计算当日振幅
        if row['pre_close'] > 0:
            amplitude = (row['high'] - row['low']) / row['pre_close']
            # 如果接近新高（>90%）且振幅很大（>8%），适当降低分数
            if base_score > 0.9 and amplitude > 0.08:
                base_score *= 0.8
                
        position_scores.append(min(1.0, max(0.0, base_score)))
        
    return pd.Series(position_scores, index=df.index)