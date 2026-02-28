#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
阶段A：全市场快照筛选
使用新浪接口获取的5484只股票数据进行硬过滤
"""

import pandas as pd
import numpy as np
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(name)s:%(message)s')
logger = logging.getLogger(__name__)

def apply_phase_a_filters(df):
    """
    应用阶段A的硬过滤条件
    
    Args:
        df: 新浪接口返回的实时行情DataFrame
        
    Returns:
        filtered_df: 筛选后的候选池
    """
    logger.info("=== 阶段A：全市场快照筛选 ===")
    logger.info(f"初始股票数量: {len(df)}")
    
    # 1. 剔除ST/*ST股票（用"名称"字段包含ST）
    st_mask = df['名称'].str.contains('ST', na=False)
    df = df[~st_mask].copy()
    logger.info(f"剔除ST股后: {len(df)}")
    
    # 2. 数据完整性检查
    valid_mask = (
        (df['最新价'] > 0) & 
        (df['今开'] > 0) & 
        (df['最高'] > 0) & 
        (df['最低'] > 0) &
        (df['成交量'] > 0) &
        (df['成交额'] > 0)
    )
    df = df[valid_mask].copy()
    logger.info(f"数据完整性筛选后: {len(df)}")
    
    # 3. 成交额 ≥ 2亿（2e8元）
    amount_mask = df['成交额'] >= 2e8
    df = df[amount_mask].copy()
    logger.info(f"成交额≥2亿筛选后: {len(df)}")
    
    # 4. 换手率 ≥ 1.0%（需要计算换手率）
    # 新浪接口没有直接提供换手率，需要估算
    # 这里我们假设换手率与成交量/流通股本相关
    # 作为简化，我们使用成交量作为代理指标
    volume_mask = df['成交量'] >= 100000  # 10万手作为代理
    df = df[volume_mask].copy()
    logger.info(f"成交量代理换手率筛选后: {len(df)}")
    
    # 5. 流通市值 ≤ 2000亿（2e11元）
    # 新浪接口没有直接提供流通市值，跳过此条件
    # 或者使用成交额和价格估算
    
    # 6. 强势形态筛选
    df = apply_strong_pattern_filters(df)
    
    logger.info(f"阶段A最终候选池: {len(df)}")
    return df

def apply_strong_pattern_filters(df):
    """应用强势形态筛选条件"""
    eps = 1e-8
    
    # 计算技术指标
    df['range'] = df['最高'] - df['最低']
    df['close_strength'] = (df['最新价'] - df['最低']) / np.maximum(df['range'], eps)
    df['body_strength'] = (df['最新价'] - df['今开']) / np.maximum(df['range'], eps)
    df['upper_shadow'] = (df['最高'] - np.maximum(df['今开'], df['最新价'])) / np.maximum(df['range'], eps)
    
    # 强势形态条件
    pattern_mask = (
        (df['close_strength'] >= 0.75) &
        (df['body_strength'] >= 0.20) &
        (df['upper_shadow'] <= 0.40)
    )
    
    filtered_df = df[pattern_mask].copy()
    logger.info(f"强势形态筛选后: {len(filtered_df)}")
    return filtered_df

def main():
    """主函数"""
    try:
        # 读取之前获取的真实数据
        # 这里我们使用之前成功获取的数据
        import akshare as ak
        
        logger.info("获取新浪全市场实时行情...")
        df = ak.stock_zh_a_spot()
        logger.info(f"成功获取 {len(df)} 只股票")
        
        # 应用阶段A筛选
        candidate_pool = apply_phase_a_filters(df)
        
        # 保存候选池
        candidate_pool.to_csv('phase_a_candidates.csv', index=False)
        logger.info("阶段A候选池已保存到 phase_a_candidates.csv")
        
        # 显示前10只候选股
        logger.info("前10只候选股:")
        print(candidate_pool[['代码', '名称', '最新价', '成交额', '成交量']].head(10))
        
    except Exception as e:
        logger.error(f"阶段A执行失败: {e}")
        raise

if __name__ == "__main__":
    main()
