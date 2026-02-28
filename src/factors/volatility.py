"""
波动率因子计算模块
使用更稳健的ATR指标，避免异常值影响
"""
import numpy as np
import pandas as pd
from typing import Dict, List

def calculate_volatility_score(df: pd.DataFrame, hist_data: Dict[str, pd.DataFrame]) -> pd.Series:
    """
    计算波动率因子评分 (0-1标准化)
    
    Args:
        df: 当日快照数据
        hist_data: 历史K线数据字典 {ts_code: DataFrame}
        
    Returns:
        pd.Series: 波动率评分 (0-1)
    """
    scores = []
    
    for idx, row in df.iterrows():
        ts_code = row['ts_code']
        if ts_code not in hist_data or hist_data[ts_code].empty:
            scores.append(0.0)
            continue
            
        hist_df = hist_data[ts_code]
        if len(hist_df) < 20:
            scores.append(0.0)
            continue
            
        # 计算当日振幅
        current_amp = (row['high'] - row['low']) / row['pre_close']
        
        # 计算20日平均振幅 (ATR-like)
        hist_df = hist_df.sort_values('trade_date', ascending=False).head(20)
        hist_amp = (hist_df['high'] - hist_df['low']) / hist_df['close'].shift(1)
        hist_amp = hist_amp.dropna()
        
        if len(hist_amp) == 0:
            scores.append(0.0)
            continue
            
        ma20_amp = hist_amp.mean()
        ma20_amt = hist_df['amount'].mean() if 'amount' in hist_df.columns else row['amount']
        
        # 振幅扩张比 (clip到0~3)
        amp_ratio = current_amp / ma20_amp if ma20_amp > 0 else 1.0
        amp_ratio = np.clip(amp_ratio, 0, 3)
        
        # 成交额扩张比 (clip到合理范围)
        amt_ratio = row['amount'] / ma20_amt if ma20_amt > 0 else 1.0
        amt_ratio = np.clip(amt_ratio, 0, 5)
        
        # 综合评分: 0.6*amp_ratio_norm + 0.4*amt_ratio_norm
        amp_score = amp_ratio / 3.0  # normalize to 0-1
        amt_score = amt_ratio / 5.0  # normalize to 0-1
        
        volatility_score = 0.6 * amp_score + 0.4 * amt_score
        scores.append(np.clip(volatility_score, 0, 1))
    
    return pd.Series(scores, index=df.index)