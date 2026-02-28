"""
市场情绪分析模块 - 计算 market_heat (0-100)
"""
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def calculate_market_heat(market_summary: dict) -> float:
    """
    计算市场热度
    
    Args:
        market_summary: 市场概览数据字典
        
    Returns:
        float: market_heat (0-100)
    """
    try:
        limit_up_count = market_summary.get('limit_up_count', 0)
        limit_down_count = market_summary.get('limit_down_count', 0)
        
        # 基础热度：涨停家数
        base_heat = min(limit_up_count * 2, 60)  # 涨停50家以上得满分60分
        
        # 情绪修正：涨跌停比例
        if limit_down_count > 0:
            ratio = limit_up_count / limit_down_count
            sentiment_bonus = min(ratio * 10, 40)  # 最多40分
        else:
            sentiment_bonus = 40  # 无跌停时给满分
        
        market_heat = base_heat + sentiment_bonus
        
        return max(0.0, min(100.0, market_heat))
        
    except Exception as e:
        logger.warning(f"Error calculating market heat: {e}")
        return 50.0  # 默认中性情绪

def add_market_heat(df: pd.DataFrame, market_heat: float) -> pd.DataFrame:
    """
    为DataFrame添加market_heat列
    
    Args:
        df: 股票数据DataFrame
        market_heat: 市场热度值
        
    Returns:
        pd.DataFrame: 添加了market_heat列的DataFrame
    """
    df['market_heat'] = market_heat
    return df