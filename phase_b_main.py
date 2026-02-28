#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股首板涨停预测系统 - 第二阶段：历史数据获取与精排
"""

import os
import sys
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import akshare as ak
import logging

# 添加项目根目录到Python路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.ranker.scorer import Scorer
from src.core.probability_calibrator import ProbabilityCalibrator

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

class PhaseBProcessor:
    """第二阶段处理器：历史数据获取与精排"""
    
    def __init__(self, cache_dir="data/cache"):
        self.cache_dir = cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        
    def get_history_data(self, candidates_df, trade_date, days=60):
        """
        获取候选池的历史数据
        
        Args:
            candidates_df: 第一阶段筛选的候选池
            trade_date: 交易日期 (YYYYMMDD)
            days: 获取天数
            
        Returns:
            dict: {code: historical_dataframe}
        """
        history_data = {}
        cache_file = os.path.join(self.cache_dir, f"history_{trade_date}.pkl")
        
        # 检查缓存
        if os.path.exists(cache_file):
            logger.info(f"Loading cached history data from {cache_file}")
            return pd.read_pickle(cache_file)
        
        # 计算日期范围
        end_date = trade_date
        start_date = self._calculate_start_date(trade_date, days)
        logger.info(f"Fetching history data from {start_date} to {end_date}")
        
        # 逐个获取历史数据（带重试）
        success_count = 0
        for idx, row in candidates_df.iterrows():
            code = row['代码']
            try:
                # 转换为东财接口需要的格式
                symbol = self._convert_code_to_symbol(code)
                if not symbol:
                    continue
                    
                # 获取历史数据（带重试）
                hist_df = self._fetch_with_retry(symbol, start_date, end_date)
                if hist_df is not None and not hist_df.empty:
                    history_data[code] = hist_df
                    success_count += 1
                    
                # 添加延迟避免被封
                if success_count % 10 == 0:
                    logger.info(f"Fetched {success_count}/{len(candidates_df)} stocks")
                    
            except Exception as e:
                logger.warning(f"Failed to get history for {code}: {e}")
                continue
        
        logger.info(f"Successfully fetched history for {success_count} stocks")
        
        # 保存缓存
        if history_data:
            pd.to_pickle(history_data, cache_file)
            logger.info(f"Saved history cache to {cache_file}")
            
        return history_data
    
    def _convert_code_to_symbol(self, code):
        """转换股票代码为东财接口格式"""
        if code.startswith('sh') or code.startswith('sz') or code.startswith('bj'):
            return code[2:]  # 去掉交易所前缀
        return code
    
    def _calculate_start_date(self, end_date, days):
        """计算开始日期"""
        end_dt = datetime.strptime(end_date, '%Y%m%d')
        start_dt = end_dt - timedelta(days=days*2)  # 多获取一些天数以防节假日
        return start_dt.strftime('%Y%m%d')
    
    def _fetch_with_retry(self, symbol, start_date, end_date, max_retries=3):
        """带重试的历史数据获取"""
        for attempt in range(max_retries):
            try:
                hist_df = ak.stock_zh_a_daily(
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=""
                )
                if not hist_df.empty:
                    return hist_df
            except Exception as e:
                logger.warning(f"Attempt {attempt + 1} failed for {symbol}: {e}")
                if attempt < max_retries - 1:
                    import time
                    time.sleep(2 ** attempt)  # 指数退避
        
        return None
    
    def calculate_technical_factors(self, candidates_df, history_data):
        """计算技术因子"""
        results = []
        
        for idx, row in candidates_df.iterrows():
            code = row['代码']
            if code not in history_data:
                continue
                
            hist_df = history_data[code]
            if len(hist_df) < 20:
                continue
                
            # 计算MA20
            ma20_vol = hist_df['volume'].tail(20).mean()
            ma20_price = hist_df['close'].tail(20).mean()
            
            # 计算HH20 (20日最高价)
            hh20 = hist_df['high'].tail(20).max()
            
            # 计算ATR20
            tr = np.maximum(
                hist_df['high'] - hist_df['low'],
                np.abs(hist_df['high'] - hist_df['close'].shift(1)),
                np.abs(hist_df['low'] - hist_df['close'].shift(1))
            )
            atr20 = tr.tail(20).mean()
            
            # 计算近20日涨停次数
            limit_up_count = self._count_limit_ups(hist_df.tail(20), code)
            
            # 计算近60日相对强弱
            if len(hist_df) >= 60:
                recent_return = (hist_df['close'].iloc[-1] - hist_df['close'].iloc[-60]) / hist_df['close'].iloc[-60]
                market_return = 0.0  # 简化处理，实际可计算市场平均收益
                relative_strength = recent_return - market_return
            else:
                relative_strength = 0.0
            
            result_row = row.copy()
            result_row['ma20_vol'] = ma20_vol
            result_row['ma20_price'] = ma20_price
            result_row['hh20'] = hh20
            result_row['atr20'] = atr20
            result_row['limit_up_count_20d'] = limit_up_count
            result_row['relative_strength_60d'] = relative_strength
            
            results.append(result_row)
        
        return pd.DataFrame(results) if results else pd.DataFrame()
    
    def _count_limit_ups(self, hist_df, code):
        """计算涨停次数"""
        count = 0
        for idx, row in hist_df.iterrows():
            # 简化涨停判断：当日涨幅 >= 9.5%
            if 'change_pct' in row:
                if abs(row['change_pct']) >= 9.5:
                    count += 1
            else:
                # 如果没有涨跌幅，用价格计算
                if idx > 0:
                    prev_close = hist_df.iloc[idx-1]['close']
                    change_pct = (row['close'] - prev_close) / prev_close * 100
                    if abs(change_pct) >= 9.5:
                        count += 1
        return count
    
    def run_phase_b(self, phase_a_file, trade_date):
        """运行第二阶段"""
        logger.info("Starting Phase B: Historical Data Fetching and Ranking")
        
        # 加载第一阶段结果
        candidates_df = pd.read_csv(phase_a_file)
        logger.info(f"Loaded {len(candidates_df)} candidates from Phase A")
        
        # 获取历史数据
        history_data = self.get_history_data(candidates_df, trade_date)
        if not history_data:
            logger.error("No historical data fetched, exiting Phase B")
            return None
        
        # 计算技术因子
        technical_df = self.calculate_technical_factors(candidates_df, history_data)
        if technical_df.empty:
            logger.error("No technical factors calculated, exiting Phase B")
            return None
        
        logger.info(f"Calculated technical factors for {len(technical_df)} stocks")
        
        # 应用评分和排序
        scorer = Scorer()
        ranked_df = scorer.add_probability_and_rank(technical_df)
        
        # 概率校准
        calibrator = ProbabilityCalibrator()
        final_df = calibrator.add_probability(ranked_df)
        
        # 保存结果
        output_file = f"output/phase_b_results_{trade_date}.csv"
        final_df.to_csv(output_file, index=False, encoding='utf-8-sig')
        logger.info(f"Phase B completed, results saved to {output_file}")
        
        return final_df

def main():
    """主函数"""
    processor = PhaseBProcessor()
    
    # 使用当前日期
    today = datetime.now().strftime('%Y%m%d')
    phase_a_file = "phase_a_candidates.csv"
    
    if not os.path.exists(phase_a_file):
        logger.error(f"Phase A file {phase_a_file} not found")
        return
    
    results = processor.run_phase_b(phase_a_file, today)
    if results is not None:
        print("\n=== Phase B Top 5 Results ===")
        top5 = results.head(5)
        for idx, row in top5.iterrows():
            print(f"{idx+1}. {row['代码']} {row['名称']}")
            print(f"   Final Score: {row['final_score']:.2f}")
            print(f"   Probability: {row['pseudo_prob']:.2%}")

if __name__ == "__main__":
    main()