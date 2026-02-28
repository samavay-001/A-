"""
市值弹性因子模块 - 根据流通市值计算弹性因子
"""
import pandas as pd
import logging

logger = logging.getLogger(__name__)

def mktcap_elasticity_factor(float_mktcap: float) -> float:
    """
    计算市值弹性因子
    
    Args:
        float_mktcap: 流通市值（单位：亿）
        
    Returns:
        float: 弹性因子
    """
    try:
        if pd.isna(float_mktcap) or float_mktcap <= 0:
            return 1.0
            
        if float_mktcap <= 100:
            return 1.2
        elif float_mktcap <= 300:
            return 1.1
        elif float_mktcap <= 800:
            return 1.0
        elif float_mktcap <= 2000:
            return 0.8
        elif float_mktcap <= 5000:
            return 0.6
        else:
            return 0.45
            
    except Exception as e:
        logger.warning(f"Error calculating elasticity factor for {float_mktcap}: {e}")
        return 1.0

def add_elasticity_factor(df: pd.DataFrame) -> pd.DataFrame:
    """
    为DataFrame添加elasticity_factor列
    
    Args:
        df: 股票数据DataFrame
        
    Returns:
        pd.DataFrame: 添加了elasticity_factor列的DataFrame
    """
    df['elasticity_factor'] = df['float_mv'].apply(mktcap_elasticity_factor)
    return df