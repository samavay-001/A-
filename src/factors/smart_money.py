"""
主力资金因子计算
修正重点: 消除重复计权，优化结构
主力资金评分 = 0.4×异常放量 + 0.4×成交额分位数 + 0.2×实体强度
"""

import numpy as np
import pandas as pd
from typing import Dict, List

def calculate_smart_money_score(df: pd.DataFrame, hist_data: Dict[str, pd.DataFrame]) -> pd.Series:
    """
    计算主力资金评分 (0-50分)
    
    Args:
        df: 当日行情数据
        hist_data: 历史数据字典 {ts_code: historical_df}
        
    Returns:
        pd.Series: 主力资金评分
    """
    scores = []
    
    for idx, row in df.iterrows():
        ts_code = row['ts_code']
        current_vol = row['vol']  # 手
        current_amount = row['amount']  # 万元
        open_price = row['open']
        close_price = row['close']
        high_price = row['high']
        low_price = row['low']
        
        # 获取历史数据
        if ts_code in hist_data and not hist_data[ts_code].empty:
            hist_df = hist_data[ts_code]
            # 计算20日均量
            ma20_vol = hist_df['vol'].tail(20).mean() if len(hist_df) >= 20 else current_vol
            # 计算20日均成交额
            ma20_amount = hist_df['amount'].tail(20).mean() if len(hist_df) >= 20 else current_amount
        else:
            ma20_vol = current_vol
            ma20_amount = current_amount
        
        # 1. 异常放量: log(vol/ma20_vol)，截断到合理区间
        vol_ratio = current_vol / max(ma20_vol, 1e-8)
        abnormal_vol = np.log(max(vol_ratio, 1e-8))
        # 截断到合理区间 [-2, 3]
        abnormal_vol = np.clip(abnormal_vol, -2, 3)
        # 标准化到0-1
        abnormal_vol_norm = (abnormal_vol + 2) / 5
        
        # 2. 成交额分位数: 横截面成交额排名百分位
        amount_rank = (df['amount'] <= current_amount).sum() / len(df)
        amount_pct = amount_rank
        
        # 3. 实体强度: (close-open)/(high-low)，避免与收盘强度重复
        price_range = high_price - low_price
        if price_range < 1e-8:
            body_strength = 1.0 if close_price >= open_price else 0.0
        else:
            body_strength = (close_price - open_price) / price_range
        # 限制在合理范围
        body_strength = np.clip(body_strength, -1, 1)
        # 转换为0-1范围
        body_strength_norm = (body_strength + 1) / 2
        
        # 加权计算
        smart_score = (
            0.4 * abnormal_vol_norm +
            0.4 * amount_pct +
            0.2 * body_strength_norm
        )
        
        # 转换为0-50分
        final_score = smart_score * 50
        
        scores.append(final_score)
    
    return pd.Series(scores, index=df.index)