#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第二阶段：历史数据获取器
对第一阶段筛选出的421只候选股票，获取60天历史数据
"""

import akshare as ak
import pandas as pd
import numpy as np
import os
import time
import logging
from pathlib import Path
from typing import List, Dict, Optional

# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class PhaseBHistoryFetcher:
    """第二阶段历史数据获取器"""
    
    def __init__(self, cache_dir: str = "cache/history"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        
    def get_cache_path(self, trade_date: str, symbol: str) -> Path:
        """获取缓存文件路径"""
        date_dir = self.cache_dir / trade_date
        date_dir.mkdir(exist_ok=True)
        return date_dir / f"{symbol}.csv"
    
    def _api_call_with_retry(self, func, max_retries: int = 3, delay: float = 2.0):
        """带重试机制的API调用"""
        for attempt in range(max_retries):
            try:
                result = func()
                return result
            except Exception as e:
                logger.warning(f"API call failed (attempt {attempt + 1}): {e}")
                if attempt == max_retries - 1:
                    raise
                time.sleep(delay * (attempt + 1))
        return None
    
    def fetch_single_stock_history(self, symbol: str, trade_date: str, days: int = 60) -> Optional[pd.DataFrame]:
        """
        获取单只股票的历史数据
        
        Args:
            symbol: 股票代码（如 '600000'）
            trade_date: 交易日期（YYYYMMDD）
            days: 获取天数
            
        Returns:
            历史数据DataFrame
        """
        # 检查缓存
        cache_path = self.get_cache_path(trade_date, symbol)
        if cache_path.exists():
            try:
                return pd.read_csv(cache_path)
            except Exception as e:
                logger.warning(f"Cache read failed for {symbol}: {e}")
        
        # 计算日期范围
        end_date = trade_date
        # 简单计算开始日期（实际应用中需要考虑交易日历）
        start_date = str(int(trade_date) - 10000)  # 粗略估计1年
        
        def _fetch_data():
            return ak.stock_zh_a_daily(
                symbol=f"sh{symbol}" if symbol.startswith(('6', '9')) else f"sz{symbol}",
                start_date=start_date,
                end_date=end_date,
                adjust="hfq"  # 后复权
            )
        
        try:
            hist_df = self._api_call_with_retry(_fetch_data)
            if hist_df is not None and not hist_df.empty:
                # 保存到缓存
                hist_df.to_csv(cache_path, index=False)
                return hist_df
        except Exception as e:
            logger.error(f"Failed to fetch history for {symbol}: {e}")
            return None
        
        return None
    
    def fetch_batch_history(self, candidates_df: pd.DataFrame, trade_date: str) -> Dict[str, pd.DataFrame]:
        """
        批量获取历史数据
        
        Args:
            candidates_df: 候选股票DataFrame
            trade_date: 交易日期
            
        Returns:
            {symbol: history_df}
        """
        history_data = {}
        total = len(candidates_df)
        
        for idx, row in candidates_df.iterrows():
            symbol = row['代码']
            # 提取纯数字代码（去掉交易所前缀）
            if symbol.startswith(('sh', 'sz', 'bj')):
                pure_symbol = symbol[2:]
            else:
                pure_symbol = symbol
                
            logger.info(f"Fetching history for {symbol} ({idx + 1}/{total})")
            
            try:
                hist_df = self.fetch_single_stock_history(pure_symbol, trade_date)
                if hist_df is not None:
                    history_data[symbol] = hist_df
                else:
                    logger.warning(f"No history data for {symbol}")
            except Exception as e:
                logger.error(f"Error fetching {symbol}: {e}")
                continue
            
            # 添加请求间隔，避免被限流
            time.sleep(0.5)
        
        logger.info(f"Fetched history data for {len(history_data)} out of {total} candidates")
        return history_data

def main():
    """测试函数"""
    # 读取第一阶段候选池
    candidates_df = pd.read_csv("phase_a_candidates.csv")
    logger.info(f"Loaded {len(candidates_df)} candidates from phase A")
    
    # 初始化历史数据获取器
    fetcher = PhaseBHistoryFetcher()
    
    # 获取历史数据（使用今天的日期作为示例）
    trade_date = "20260228"
    history_data = fetcher.fetch_batch_history(candidates_df, trade_date)
    
    logger.info(f"Successfully fetched history data for {len(history_data)} stocks")
    
    # 保存汇总结果
    summary_data = []
    for symbol, hist_df in history_data.items():
        if not hist_df.empty:
            summary_data.append({
                'symbol': symbol,
                'data_points': len(hist_df),
                'date_range': f"{hist_df['date'].min()} to {hist_df['date'].max()}"
            })
    
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv("phase_b_history_summary.csv", index=False)
    logger.info("Saved history summary to phase_b_history_summary.csv")

if __name__ == "__main__":
    main()