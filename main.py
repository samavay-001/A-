#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股首板涨停预测系统 - 主程序（修正版）
基于两阶段数据获取策略，使用真实A股数据
"""

import os
import sys
import logging
from datetime import datetime, timedelta
import pandas as pd
import numpy as np

# 添加项目路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.core.production_data_fetcher import ProductionDataFetcher
from src.factors.smart_money import calculate_smart_money_score
from src.factors.close_strength import calculate_close_strength_score  
from src.factors.position import calculate_position_score
from src.factors.volatility import calculate_volatility_score
from src.factors.limit_up_history import calculate_limit_up_history_score
from src.ranker.scorer import add_probability_and_rank
from src.report.report_generator import generate_report

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/system.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def main():
    """主函数"""
    logger.info("Starting A-share first limit-up prediction system (Corrected Version)...")
    
    # 设置交易日期
    trade_date = "20260228"
    logger.info(f"Processing data for {trade_date}")
    
    # 初始化数据获取器
    fetcher = ProductionDataFetcher()
    
    try:
        # 阶段A: 获取全市场快照并筛选候选池
        logger.info("Phase A: Fetching market snapshot and filtering candidates...")
        stock_list = fetcher.get_stock_list()
        spot_data = fetcher.get_realtime_data()
        
        if spot_data is None or len(spot_data) == 0:
            logger.error("Failed to get realtime data, using cached data")
            # 使用缓存的测试数据
            spot_data = pd.read_csv('phase_a_candidates.csv')
            
        # 合并股票列表和实时数据
        df = pd.merge(stock_list, spot_data, on='code', how='inner')
        logger.info(f"Loaded {len(df)} stocks with realtime data")
        
        # 阶段A筛选：硬过滤 + 多通道筛选
        df = fetcher.phase_a_filtering(df)
        logger.info(f"Phase A filtering complete: {len(df)} candidates")
        
        # 阶段B: 获取历史数据计算技术因子
        logger.info("Phase B: Fetching historical data for technical factors...")
        history_data = fetcher.get_history_bars(df['code'].tolist(), trade_date, days=60)
        
        # 计算各因子得分
        logger.info("Calculating factor scores...")
        df['smart_money_score'] = df.apply(calculate_smart_money_score, axis=1)
        df['close_strength_score'] = df.apply(calculate_close_strength_score, axis=1)
        df['position_score'] = df.apply(calculate_position_score, axis=1)
        df['volatility_score'] = df.apply(calculate_volatility_score, axis=1)
        df['activity_score'] = df.apply(calculate_limit_up_history_score, axis=1)
        
        # 评分合成和排序
        logger.info("Scoring and ranking...")
        result_df = add_probability_and_rank(df)
        
        # 生成报告
        logger.info("Generating final report...")
        generate_report(result_df, trade_date)
        
        logger.info("Prediction system completed successfully!")
        
    except Exception as e:
        logger.error(f"Error in main execution: {e}", exc_info=True)
        raise

if __name__ == "__main__":
    main()