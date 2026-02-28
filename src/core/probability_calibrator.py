import numpy as np
import pandas as pd
import logging
from scipy import stats
import math

logger = logging.getLogger(__name__)

def calculate_mad(data):
    """计算中位数绝对偏差(MAD)"""
    median = np.median(data)
    mad = np.median(np.abs(data - median))
    return mad if mad > 0 else 1.0

def sigmoid_probability(score, offset, scale):
    """Sigmoid概率转换"""
    z = (score - offset) / scale
    prob = 1.0 / (1.0 + math.exp(-z))
    return min(prob, 0.82)  # 限制最大概率为82%

def add_probability_and_rank(df, top_k=5):
    """
    为主力资金评分添加概率并排序
    
    Args:
        df: 包含rank_score列的DataFrame
        top_k: 返回Top K结果
        
    Returns:
        排序后的DataFrame，包含probability和rank列
    """
    if df.empty:
        logger.warning("Empty dataframe in probability calibration")
        return df
    
    candidates = df.copy()
    
    # 候选池统计
    n_candidates = len(candidates)
    logger.info(f"Candidate pool size: {n_candidates}")
    
    if n_candidates == 0:
        return candidates
    
    # 自适应映射参数
    scores = candidates['rank_score'].values
    offset = np.median(scores)
    scale = calculate_mad(scores)
    
    # 确保scale合理
    scale = max(scale, 5.0)  # 最小scale为5
    
    logger.info(f"Adaptive mapping params - offset: {offset:.2f}, scale: {scale:.2f}")
    logger.info(f"Candidate pool distribution - min: {scores.min():.2f}, median: {offset:.2f}, max: {scores.max():.2f}")
    
    # Sigmoid映射
    candidates['pseudo_prob'] = candidates['rank_score'].apply(
        lambda x: sigmoid_probability(x, offset, scale)
    )
    
    # 塌缩检测 - 使用TopK分数差作为主判据
    if len(candidates) >= top_k:
        top_scores = candidates.nlargest(top_k, 'rank_score')['rank_score'].values
        score_diff = top_scores[0] - top_scores[-1]
        adaptive_epsilon = max(2.0, scale * 0.1)  # epsilon与分数尺度自适应
        
        logger.info(f"Top{top_k} score diff: {score_diff:.2f}, adaptive epsilon: {adaptive_epsilon:.2f}, score_MAD: {scale:.2f}")
        
        collapse_triggered = score_diff < adaptive_epsilon
    else:
        collapse_triggered = False
    
    logger.info(f"Score distribution {'collapsed' if collapse_triggered else 'healthy'}, using {'percentile' if collapse_triggered else 'adaptive sigmoid'} mapping")
    
    if collapse_triggered:
        # 分位数校准（仅在确实塌缩时启用）
        candidates['probability'] = 0.05 + 0.75 * candidates['rank_score'].rank(pct=True)
        candidates['collapse_triggered'] = True
    else:
        # Sigmoid映射
        candidates['probability'] = candidates['pseudo_prob']
        candidates['collapse_triggered'] = False
    
    # 添加calibrated_prob列（留空，因为没有基于历史标签校准）
    candidates['calibrated_prob'] = np.nan
    
    # 按概率降序排序
    candidates = candidates.sort_values('probability', ascending=False)
    candidates['rank'] = range(1, len(candidates) + 1)
    
    # 记录关键统计信息
    candidates['offset'] = offset
    candidates['scale'] = scale
    
    return candidates.head(top_k)