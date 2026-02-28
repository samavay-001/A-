#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第一阶段验证 - 使用真实新浪数据
调整筛选条件以适应数据字段限制
"""

import pandas as pd
import numpy as np
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def calculate_limit_up_price(close, pre_close, code):
    """计算涨停价"""
    if code.startswith(('30', '68')):  # 创业板、科创板
        limit_up = pre_close * 1.20
    else:  # 主板
        limit_up = pre_close * 1.10
    return limit_up

def main():
    """主函数"""
    logger.info("开始第一阶段验证 - 使用真实新浪数据")
    
    # 读取真实数据
    try:
        df = pd.read_csv('real_market_data.csv')
        logger.info(f"成功加载 {len(df)} 只股票的真实数据")
    except Exception as e:
        logger.error(f"加载数据失败: {e}")
        return
    
    # 显示前几行数据结构
    logger.info("数据列名: " + ", ".join(df.columns.tolist()))
    logger.info("前5只股票:")
    print(df[['代码', '名称', '最新价', '成交额']].head())
    
    # 阶段A硬过滤（调整后的条件）
    initial_count = len(df)
    
    # 1. 剔除ST/*ST
    mask_st = ~df['名称'].str.contains('ST', na=False)
    df = df[mask_st]
    logger.info(f"剔除ST后: {len(df)} 只股票 (原{initial_count})")
    
    # 2. 成交额 ≥ 2亿 (单位: 元)
    mask_amount = df['成交额'] >= 2e8
    df = df[mask_amount]
    logger.info(f"成交额≥2亿后: {len(df)} 只股票")
    
    # 3. 价格完整性检查
    mask_price = (
        (df['最新价'] > 0) & 
        (df['最高'] > 0) & 
        (df['最低'] > 0) & 
        (df['今开'] > 0) &
        (df['昨收'] > 0)
    )
    df = df[mask_price]
    logger.info(f"价格完整后: {len(df)} 只股票")
    
    # 4. 强势形态筛选
    eps = 1e-8
    price_range = df['最高'] - df['最低']
    close_strength = (df['最新价'] - df['最低']) / np.maximum(price_range, eps)
    body_strength = (df['最新价'] - df['今开']) / np.maximum(price_range, eps)
    upper_shadow = (df['最高'] - np.maximum(df['今开'], df['最新价'])) / np.maximum(price_range, eps)
    
    mask_strong = (
        (close_strength >= 0.75) & 
        (body_strength >= 0.20) & 
        (upper_shadow <= 0.40)
    )
    df_strong = df[mask_strong]
    logger.info(f"强势形态候选: {len(df_strong)} 只股票")
    
    # 5. 触板特殊通道
    df['limit_up_price'] = df.apply(
        lambda row: calculate_limit_up_price(row['最新价'], row['昨收'], row['代码']), 
        axis=1
    )
    mask_touch = (df['最新价'] >= 0.98 * df['limit_up_price'])
    df_touch = df[mask_touch]
    logger.info(f"触板候选: {len(df_touch)} 只股票")
    
    # 6. 合并候选池
    final_candidates = pd.concat([df_strong, df_touch]).drop_duplicates()
    logger.info(f"最终候选池: {len(final_candidates)} 只股票")
    
    # 输出Top 10候选
    logger.info("Top 10候选股票:")
    top10 = final_candidates.head(10)
    for idx, row in top10.iterrows():
        print(f"{row['代码']} {row['名称']}: "
              f"价格={row['最新价']:.2f}, "
              f"成交额={row['成交额']/1e8:.1f}亿, "
              f"close_strength={close_strength.loc[idx]:.2f}")
    
    # 保存候选池用于第二阶段
    final_candidates.to_csv('phase_a_candidates.csv', index=False)
    logger.info("候选池已保存到 phase_a_candidates.csv")

if __name__ == "__main__":
    main()