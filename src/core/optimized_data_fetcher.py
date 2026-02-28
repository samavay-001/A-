"""
优化的数据获取器 - 优先使用新浪接口，东财作为备用
"""
import pandas as pd
import numpy as np
import logging
import time
import random
from typing import List, Dict, Optional
import akshare as ak

logger = logging.getLogger(__name__)

class OptimizedDataFetcher:
    """优化的数据获取器"""
    
    def __init__(self):
        self.max_retries = 3
        self.retry_delay = 2
        
    def _api_call_with_retry(self, func, *args, **kwargs):
        """带重试机制的API调用"""
        for attempt in range(self.max_retries):
            try:
                result = func(*args, **kwargs)
                return result
            except Exception as e:
                logger.warning(f"API call failed (attempt {attempt + 1}): {e}")
                if attempt < self.max_retries - 1:
                    delay = self.retry_delay * (2 ** attempt) + random.uniform(0, 1)
                    time.sleep(delay)
                else:
                    raise e
    
    def get_stock_list(self) -> pd.DataFrame:
        """获取股票列表（东财接口，相对稳定）"""
        try:
            stock_list = self._api_call_with_retry(ak.stock_info_a_code_name)
            # 重命名列以匹配系统期望
            stock_list = stock_list.rename(columns={'code': 'ts_code', 'name': 'name'})
            return stock_list
        except Exception as e:
            logger.error(f"Failed to get stock list: {e}")
            # 返回空DataFrame
            return pd.DataFrame(columns=['ts_code', 'name'])
    
    def get_realtime_data(self) -> pd.DataFrame:
        """
        获取实时行情数据（优先新浪接口）
        """
        try:
            # 优先尝试新浪接口
            logger.info("尝试新浪实时行情接口...")
            spot_data = self._api_call_with_retry(ak.stock_zh_a_spot)
            
            if not spot_data.empty:
                # 重命名列
                spot_data = spot_data.rename(columns={
                    '代码': 'ts_code',
                    '名称': 'name', 
                    '最新价': 'close',
                    '今开': 'open',
                    '最高': 'high',
                    '最低': 'low',
                    '成交量': 'vol',      # 股
                    '成交额': 'amount',   # 元
                    '换手率': 'turnover_rate'
                })
                
                # 单位转换
                spot_data['vol'] = spot_data['vol'] / 100      # 股 → 手
                spot_data['amount'] = spot_data['amount'] / 10000  # 元 → 万元
                
                # 处理股票代码格式
                def format_ts_code(code):
                    if code.startswith('sh'):
                        return code[2:] + '.SH'
                    elif code.startswith('sz'):
                        return code[2:] + '.SZ'
                    elif code.startswith('bj'):
                        return code[2:] + '.BJ'
                    else:
                        return code
                
                spot_data['ts_code'] = spot_data['ts_code'].apply(format_ts_code)
                logger.info(f"成功获取 {len(spot_data)} 只股票的实时行情")
                return spot_data
                
        except Exception as e:
            logger.warning(f"新浪接口失败: {e}")
            
            # 尝试东财接口作为备用
            try:
                logger.info("尝试东财实时行情接口（备用）...")
                spot_data = self._api_call_with_retry(ak.stock_zh_a_spot_em)
                
                if not spot_data.empty:
                    # 东财接口列名处理
                    spot_data = spot_data.rename(columns={
                        '序号': 'index',
                        '代码': 'ts_code', 
                        '名称': 'name',
                        '最新价': 'close',
                        '今开': 'open',
                        '最高': 'high', 
                        '最低': 'low',
                        '成交量': 'vol',      # 手
                        '成交额': 'amount',   # 元
                        '换手率': 'turnover_rate'
                    })
                    
                    # 单位转换（东财成交额是元）
                    spot_data['amount'] = spot_data['amount'] / 10000  # 元 → 万元
                    
                    logger.info(f"成功通过东财接口获取 {len(spot_data)} 只股票的实时行情")
                    return spot_data
                    
            except Exception as e2:
                logger.error(f"所有实时行情接口都失败: {e2}")
                return pd.DataFrame()
        
        return pd.DataFrame()
    
    def get_history_data(self, symbol: str, start_date: str, end_date: str) -> pd.DataFrame:
        """
        获取历史数据（优先新浪接口）
        
        Args:
            symbol: 股票代码（如 'sh600000'）
            start_date: 开始日期 (YYYYMMDD)
            end_date: 结束日期 (YYYYMMDD)
        """
        try:
            # 新浪历史数据接口
            logger.debug(f"获取 {symbol} 的历史数据 ({start_date}-{end_date})")
            hist_data = self._api_call_with_retry(
                ak.stock_zh_a_daily,
                symbol=symbol,
                start_date=start_date,
                end_date=end_date,
                adjust=""  # 不复权
            )
            
            if not hist_data.empty:
                # 重命名列
                hist_data = hist_data.rename(columns={
                    'date': 'trade_date',
                    'open': 'open',
                    'high': 'high', 
                    'low': 'low',
                    'close': 'close',
                    'volume': 'vol',      # 股
                    'amount': 'amount',   # 元
                    'outstanding_share': 'float_shares',
                    'turnover': 'turnover_rate'
                })
                
                # 单位转换
                hist_data['vol'] = hist_data['vol'] / 100      # 股 → 手  
                hist_data['amount'] = hist_data['amount'] / 10000  # 元 → 万元
                hist_data['trade_date'] = hist_data['trade_date'].str.replace('-', '')
                
                return hist_data
                
        except Exception as e:
            logger.warning(f"新浪历史数据接口失败: {e}")
            
            # 尝试东财接口
            try:
                # 转换symbol格式（去掉交易所前缀）
                if symbol.startswith(('sh', 'sz', 'bj')):
                    eastmoney_symbol = symbol[2:]
                else:
                    eastmoney_symbol = symbol
                
                hist_data = self._api_call_with_retry(
                    ak.stock_zh_a_hist,
                    symbol=eastmoney_symbol,
                    period="daily",
                    start_date=start_date, 
                    end_date=end_date,
                    adjust=""
                )
                
                if not hist_data.empty:
                    # 东财接口列名处理
                    hist_data = hist_data.rename(columns={
                        '日期': 'trade_date',
                        '开盘': 'open',
                        '最高': 'high',
                        '最低': 'low', 
                        '收盘': 'close',
                        '成交量': 'vol',      # 手
                        '成交额': 'amount',   # 元
                        '换手率': 'turnover_rate'
                    })
                    
                    hist_data['amount'] = hist_data['amount'] / 10000  # 元 → 万元
                    hist_data['trade_date'] = hist_data['trade_date'].str.replace('-', '')
                    
                    return hist_data
                    
            except Exception as e2:
                logger.error(f"所有历史数据接口都失败: {e2}")
                return pd.DataFrame()
        
        return pd.DataFrame()
    
    def get_history_bars(self, ts_codes: List[str], trade_date: str, days: int = 60) -> Dict[str, pd.DataFrame]:
        """
        批量获取历史K线数据
        """
        history_data = {}
        start_date = self._calculate_start_date(trade_date, days)
        
        for ts_code in ts_codes[:20]:  # 限制数量避免超时
            try:
                # 转换为新浪接口需要的格式
                if ts_code.endswith('.SH'):
                    symbol = 'sh' + ts_code.split('.')[0]
                elif ts_code.endswith('.SZ'):
                    symbol = 'sz' + ts_code.split('.')[0]
                elif ts_code.endswith('.BJ'):
                    symbol = 'bj' + ts_code.split('.')[0]
                else:
                    symbol = ts_code
                
                hist_df = self.get_history_data(symbol, start_date, trade_date)
                if not hist_df.empty:
                    history_data[ts_code] = hist_df
                    
            except Exception as e:
                logger.warning(f"Failed to get history for {ts_code}: {e}")
                continue
        
        return history_data
    
    def _calculate_start_date(self, end_date: str, days: int) -> str:
        """计算开始日期"""
        from datetime import datetime, timedelta
        end_dt = datetime.strptime(end_date, '%Y%m%d')
        start_dt = end_dt - timedelta(days=days*2)  # 多获取一些以防节假日
        return start_dt.strftime('%Y%m%d')