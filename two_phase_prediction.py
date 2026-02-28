#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
A股首板涨停预测系统 - 两阶段数据获取版
阶段A: 全市场快照筛选（一次请求）
阶段B: 候选池历史数据（小批量）
"""

import logging
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import akshare as ak

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """主函数：执行两阶段预测"""
    logger.info("🚀 启动A股首板涨停预测系统（两阶段版）...")
    
    # 阶段A: 获取全市场快照并筛选
    logger.info("=== 阶段A: 全市场快照筛选 ===")
    try:
        from src.core.phase_a_snapshot import get_market_snapshot_and_filter
        candidates_df = get_market_snapshot_and_filter()
        
        if candidates_df.empty:
            logger.error("❌ 阶段A筛选后无候选股票")
            return
            
        logger.info(f"✅ 阶段A完成，筛选出 {len(candidates_df)} 只候选股票")
        
    except Exception as e:
        logger.error(f"❌ 阶段A失败: {e}")
        return
    
    # 阶段B: 获取候选池历史数据
    logger.info("=== 阶段B: 候选池历史数据获取 ===")
    try:
        from src.core.phase_b_history import get_historical_data_for_candidates
        candidates_with_hist = get_historical_data_for_candidates(candidates_df)
        
        if candidates_with_hist.empty:
            logger.error("❌ 阶段B获取历史数据失败")
            return
            
        logger.info(f"✅ 阶段B完成，成功获取 {len(candidates_with_hist)} 只股票的历史数据")
        
    except Exception as e:
        logger.error(f"❌ 阶段B失败: {e}")
        return
    
    # 计算因子和评分
    logger.info("=== 因子计算和评分 ===")
    try:
        from src.factors.smart_money import calculate_smart_money_score
        from src.factors.close_strength import calculate_close_strength
        from src.factors.position import calculate_position_score  
        from src.factors.volatility import calculate_volatility_score
        from src.factors.limit_up_history import calculate_limit_up_activity
        
        # 计算各因子
        candidates_with_hist = calculate_smart_money_score(candidates_with_hist)
        candidates_with_hist = calculate_close_strength(candidates_with_hist)
        candidates_with_hist = calculate_position_score(candidates_with_hist)
        candidates_with_hist = calculate_volatility_score(candidates_with_hist)
        candidates_with_hist = calculate_limit_up_activity(candidates_with_hist)
        
        # 计算最终评分
        from src.ranker.scorer import calculate_final_score, add_probability_and_rank
        candidates_scored = calculate_final_score(candidates_with_hist)
        final_predictions = add_probability_and_rank(candidates_scored)
        
        # 输出Top5
        top5 = final_predictions.head(5)
        logger.info("🏆 Top 5 首板涨停预测结果:")
        logger.info("=" * 120)
        for idx, row in top5.iterrows():
            logger.info(f"{idx+1}. {row['code']} {row['name']}")
            logger.info(f"   最终分: {row['rank_score']:.1f} | 概率: {row['pseudo_prob']*100:.1f}% | 历史涨停: {row.get('limit_up_cnt_20d', 0)}次")
            
        logger.info("✅ 预测完成！")
        
    except Exception as e:
        logger.error(f"❌ 因子计算失败: {e}")
        return

if __name__ == "__main__":
    main()