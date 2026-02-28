"""
评分器 - 首板涨停专精版
修正重点：
1. 因子量纲统一（0-1标准化）
2. 消除重复计权
3. 首板加分平滑化
4. 连续型软惩罚
5. 完整分数分解输出
"""

import pandas as pd
import numpy as np
import logging
from typing import Tuple, Dict, Any

logger = logging.getLogger(__name__)

def calculate_final_score(
    df: pd.DataFrame,
    trade_date: str
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """
    计算最终评分并返回Top5
    
    Args:
        df: 候选池数据
        trade_date: 交易日期
        
    Returns:
        candidates: 包含完整分数分解的候选池
        stats: 统计信息
    """
    # 初始化统计信息
    stats = {
        'N0': len(df),  # 全市场
        'N1': 0,       # 剔除ST后
        'N2': 0,       # 成交额筛选后
        'N3': 0,       # 换手率筛选后  
        'N4': 0        # 最终候选池
    }
    
    # 1. 召回过滤（硬性条件）
    # 1.1 剔除ST股
    mask_st = ~df['name'].str.contains('ST', na=False)
    df = df[mask_st].copy()
    stats['N1'] = len(df)
    
    # 1.2 成交额门槛（亿元）
    mask_amount = df['amount'] >= 10000  # 1亿元 = 10000万元
    df = df[mask_amount].copy()
    stats['N2'] = len(df)
    
    # 1.3 换手率门槛
    mask_turnover = df['turnover_rate'] >= 0.5
    df = df[mask_turnover].copy()
    stats['N3'] = len(df)
    
    if len(df) == 0:
        logger.warning("No candidates after recall filtering")
        return df, stats
    
    # 2. 因子计算（确保所有必要字段存在）
    required_cols = ['smart_money_score', 'close_strength_score', 
                    'position_score', 'volatility_score', 'activity_score']
    
    for col in required_cols:
        if col not in df.columns:
            df[col] = 0.0
            logger.warning(f"Missing column {col}, filled with 0.0")
    
    # 3. 量纲统一（0-1标准化）
    def normalize_to_01(series: pd.Series) -> pd.Series:
        """将序列标准化到0-1范围"""
        min_val = series.min()
        max_val = series.max()
        if max_val == min_val:
            return pd.Series([0.5] * len(series), index=series.index)
        return (series - min_val) / (max_val - min_val)
    
    # 标准化各因子
    df['smart_money_norm'] = normalize_to_01(df['smart_money_score'])
    df['close_strength_norm'] = normalize_to_01(df['close_strength_score'])
    df['position_norm'] = normalize_to_01(df['position_score'])
    df['volatility_norm'] = normalize_to_01(df['volatility_score'])
    df['activity_norm'] = normalize_to_01(df['activity_score'])
    
    # 4. 加权基础分（量纲统一后）
    base_score = (
        0.35 * df['smart_money_norm'] +
        0.15 * df['close_strength_norm'] +
        0.20 * df['position_norm'] +
        0.20 * df['volatility_norm'] +
        0.10 * df['activity_norm']
    ) * 100  # 转换为0-100分制
    
    df['base_score'] = base_score
    
    # 5. 首板潜力加分（平滑函数）
    def sigmoid(x):
        return 1 / (1 + np.exp(-x))
    
    # 首板条件：历史涨停次数为0 且 主力资金评分>20
    smart_money_raw = df.get('smart_money_score', pd.Series([0]*len(df)))
    limit_up_count = df.get('limit_up_count_20d', pd.Series([999]*len(df)))
    
    # 平滑加分：bonus = 20 * sigmoid((smart_money_score - 20) / 5)
    bonus_raw = 20 * sigmoid((smart_money_raw - 20) / 5)
    bonus = np.where(limit_up_count == 0, bonus_raw, 0.0)
    df['bonus'] = bonus
    
    # 6. 软惩罚机制（连续型梯度）
    penalty_liquidity = np.ones(len(df))
    penalty_mktcap = np.ones(len(df))
    penalty_disagreement = np.ones(len(df))
    
    # 6.1 流动性惩罚（成交额和换手率梯度）
    amount = df['amount']  # 万元
    turnover = df['turnover_rate']  # %
    
    # 成交额惩罚：1-2亿区间线性过渡 (0.6→1.0倍)
    amount_penalty = np.where(
        amount < 10000,  # <1亿
        0.6,
        np.where(
            amount <= 20000,  # 1-2亿
            0.6 + 0.4 * (amount - 10000) / 10000,
            1.0
        )
    )
    
    # 换手率惩罚：0.5-2%区间线性过渡 (0.7→1.0倍)
    turnover_penalty = np.where(
        turnover < 0.5,  # <0.5%
        0.7,
        np.where(
            turnover <= 2.0,  # 0.5-2%
            0.7 + 0.3 * (turnover - 0.5) / 1.5,
            1.0
        )
    )
    
    penalty_liquidity = amount_penalty * turnover_penalty
    
    # 6.2 大市值惩罚
    float_mv = df.get('float_mv', pd.Series([0]*len(df)))  # 亿元
    penalty_mktcap = np.where(float_mv > 800, 0.7, 1.0)
    
    # 6.3 分歧风险惩罚
    disagreement_penalty = df.get('disagreement_penalty', pd.Series([1.0]*len(df)))
    penalty_disagreement = disagreement_penalty
    
    df['penalty_liquidity'] = penalty_liquidity
    df['penalty_mktcap'] = penalty_mktcap  
    df['penalty_disagreement'] = penalty_disagreement
    
    # 7. 最终分数
    final_score = (base_score + bonus) * penalty_liquidity * penalty_disagreement * penalty_mktcap
    df['final_score'] = final_score
    
    # 8. 排序和统计
    df = df.sort_values('final_score', ascending=False).reset_index(drop=True)
    stats['N4'] = len(df)
    
    logger.info(f"Recall filtering - N0:{stats['N0']} → N1:{stats['N1']} (ST removed) → "
                f"N2:{stats['N2']} (amount≥1亿) → N3:{stats['N3']} (turnover≥0.5%) → "
                f"N4:{stats['N4']} (final)")
    
    return df, stats

def add_probability_and_rank(candidates: pd.DataFrame) -> pd.DataFrame:
    """
    添加概率和排名
    """
    from src.core.probability_calibrator import add_probability
    
    # 使用自适应Sigmoid映射
    candidates = add_probability(candidates, score_col='final_score')
    
    # 确保Top5有足够数量
    top_n = min(5, len(candidates))
    if top_n == 0:
        logger.warning("No candidates to rank")
        return candidates
    
    top_candidates = candidates.head(top_n).copy()
    
    return top_candidates