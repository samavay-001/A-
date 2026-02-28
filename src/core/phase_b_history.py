"""
阶段B：候选池历史数据获取器
只对阶段A筛选出的候选股票获取历史数据
"""
import pandas as pd
import numpy as np
import logging
import time
import os
from typing import List, Dict
import akshare as ak

logger = logging.getLogger(__name__)

class PhaseBHistoryFetcher:
    """阶段B历史数据获取器"""
    
    def __init__(self, cache_dir: str = "data/cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
    def get_history_for_candidates(self, candidate_codes: List[str], 
                                 trade_date: str, days: int = 60) -> Dict[str, pd.DataFrame]:
        """
        获取候选股票的历史数据
        
        Args:
            candidate_codes: 候选股票代码列表（如 ['600519', '300750']）
            trade_date: 交易日期（YYYYMMDD格式）
            days: 获取天数
            
        Returns:
            dict: {stock_code: historical_dataframe}
        """
        history_data = {}
        cache_file = f"{self.cache_dir}/history_{trade_date}.pkl"
        
        # 检查缓存
        if os.path.exists(cache_file):
            try:
                cached_data = pd.read_pickle(cache_file)
                # 检查是否包含所有候选股票
                cached_codes = set(cached_data.keys())
                if cached_codes.issuperset(set(candidate_codes)):
                    logger.info(f"使用缓存的历史数据: {cache_file}")
                    for code in candidate_codes:
                        if code in cached_data:
                            history_data[code] = cached_data[code]
                    return history_data
            except Exception as e:
                logger.warning(f"缓存文件读取失败: {e}")
        
        # 计算日期范围
        end_date = trade_date
        start_date = self._calculate_start_date(trade_date, days)
        
        logger.info(f"获取 {len(candidate_codes)} 只候选股票的历史数据")
        logger.info(f"日期范围: {start_date} - {end_date}")
        
        # 分批获取，避免API限制
        batch_size = 10
        for i in range(0, len(candidate_codes), batch_size):
            batch_codes = candidate_codes[i:i+batch_size]
            logger.info(f"处理批次 {i//batch_size + 1}/{(len(candidate_codes)-1)//batch_size + 1}")
            
            for code in batch_codes:
                try:
                    # 东财接口需要不带市场标识的代码
                    symbol = code if '.' not in code else code.split('.')[0]
                    
                    # 获取历史数据（后复权）
                    hist_df = ak.stock_zh_a_hist(
                        symbol=symbol,
                        period="daily",
                        start_date=start_date,
                        end_date=end_date,
                        adjust="hfq"  # 后复权，量化研究推荐
                    )
                    
                    if not hist_df.empty:
                        # 重命名列以匹配系统期望
                        hist_df = hist_df.rename(columns={
                            '日期': 'trade_date',
                            '开盘': 'open',
                            '最高': 'high', 
                            '最低': 'low',
                            '收盘': 'close',
                            '成交量': 'vol',      # 东财接口成交量单位是"手"
                            '成交额': 'amount',   # 东财接口成交额单位是"元"
                            '换手率': 'turnover_rate'
                        })
                        
                        # 数据类型转换
                        hist_df['trade_date'] = hist_df['trade_date'].str.replace('-', '')
                        hist_df['amount'] = hist_df['amount'] / 10000  # 元 → 万元
                        
                        history_data[code] = hist_df
                        logger.debug(f"成功获取 {code} 的历史数据: {len(hist_df)} 条记录")
                        
                    else:
                        logger.warning(f"未获取到 {code} 的历史数据")
                        
                except Exception as e:
                    logger.warning(f"获取 {code} 历史数据失败: {e}")
                    continue
                
                # 添加延迟，避免API限制
                time.sleep(0.5)
            
            # 批次间延迟
            time.sleep(1.0)
        
        # 保存缓存
        try:
            pd.to_pickle(history_data, cache_file)
            logger.info(f"历史数据已缓存: {cache_file}")
        except Exception as e:
            logger.warning(f"缓存保存失败: {e}")
            
        return history_data
    
    def _calculate_start_date(self, end_date: str, days: int) -> str:
        """计算开始日期"""
        from datetime import datetime, timedelta
        end_dt = datetime.strptime(end_date, "%Y%m%d")
        start_dt = end_dt - timedelta(days=days * 2)  # 多获取一些以防节假日
        return start_dt.strftime("%Y%m%d")
    
    def calculate_technical_indicators(self, history_data: Dict[str, pd.DataFrame]) -> Dict[str, dict]:
        """
        计算技术指标
        
        Returns:
            dict: {stock_code: {'ma20_vol': float, 'hh20': float, 'atr20': float, 'limit_up_count_20d': int}}
        """
        technical_indicators = {}
        
        for code, df in history_data.items():
            if len(df) < 20:
                logger.warning(f"{code} 历史数据不足20天，跳过技术指标计算")
                continue
                
            try:
                # MA20成交量
                ma20_vol = df['vol'].tail(20).mean()
                
                # HH20最高价
                hh20 = df['high'].tail(20).max()
                
                # ATR20 (平均真实波幅)
                tr = np.maximum(
                    df['high'] - df['low'],
                    np.abs(df['high'] - df['close'].shift(1)),
                    np.abs(df['low'] - df['close'].shift(1))
                )
                atr20 = tr.tail(20).mean()
                
                # 近20日涨停次数（简化版：涨幅>=9.5%）
                df_sorted = df.sort_values('trade_date')
                recent_20 = df_sorted.tail(20)
                limit_up_count_20d = sum(recent_20['close'] / recent_20['close'].shift(1) - 1 >= 0.095)
                
                technical_indicators[code] = {
                    'ma20_vol': ma20_vol,
                    'hh20': hh20,
                    'atr20': atr20,
                    'limit_up_count_20d': limit_up_count_20d
                }
                
            except Exception as e:
                logger.warning(f"计算 {code} 技术指标失败: {e}")
                continue
                
        return technical_indicators