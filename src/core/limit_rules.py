"""
涨停规则计算模块 - 使用 Decimal 精确计算涨跌停价格
"""
from decimal import Decimal, ROUND_HALF_UP
import logging

logger = logging.getLogger(__name__)

def calculate_limit_prices(pre_close: float) -> tuple:
    """
    计算下一交易日的涨跌停价格
    
    Args:
        pre_close: 前一交易日收盘价
        
    Returns:
        tuple: (up_limit, down_limit)
    """
    try:
        # 转换为Decimal以保证精度
        pre_close_dec = Decimal(str(pre_close))
        
        # 普通股票涨跌幅限制为10%
        up_limit = pre_close_dec * Decimal('1.1')
        down_limit = pre_close_dec * Decimal('0.9')
        
        # 四舍五入到小数点后2位（分）
        up_limit = up_limit.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
        down_limit = down_limit.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
        
        return float(up_limit), float(down_limit)
        
    except Exception as e:
        logger.error(f"Error calculating limit prices for {pre_close}: {e}")
        # 返回安全值
        return pre_close * 1.1, pre_close * 0.9

def calculate_st_board_limit_prices(pre_close: float) -> tuple:
    """
    计算ST股票的涨跌停价格（5%限制）
    
    Args:
        pre_close: 前一交易日收盘价
        
    Returns:
        tuple: (up_limit, down_limit)
    """
    try:
        pre_close_dec = Decimal(str(pre_close))
        up_limit = pre_close_dec * Decimal('1.05')
        down_limit = pre_close_dec * Decimal('0.95')
        
        up_limit = up_limit.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
        down_limit = down_limit.quantize(Decimal('0.01'), rounding=ROUND_HALF_UP)
        
        return float(up_limit), float(down_limit)
        
    except Exception as e:
        logger.error(f"Error calculating ST limit prices for {pre_close}: {e}")
        return pre_close * 1.05, pre_close * 0.95

def is_st_stock(ts_code: str, name: str) -> bool:
    """
    判断是否为ST股票
    
    Args:
        ts_code: 股票代码
        name: 股票名称
        
    Returns:
        bool: 是否为ST股票
    """
    st_keywords = ['ST', '*ST', '退市']
    stock_name = str(name).upper()
    return any(keyword in stock_name for keyword in st_keywords)

def get_next_limit_prices(ts_code: str, name: str, pre_close: float) -> tuple:
    """
    获取下一交易日涨跌停价格（自动判断ST状态）
    
    Args:
        ts_code: 股票代码
        name: 股票名称  
        pre_close: 前一交易日收盘价
        
    Returns:
        tuple: (up_limit, down_limit)
    """
    if is_st_stock(ts_code, name):
        return calculate_st_board_limit_prices(pre_close)
    else:
        return calculate_limit_prices(pre_close)