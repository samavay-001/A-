#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第一阶段验证 - 修正版
修正内容:
1. 完整的涨停价计算规则（包含北交所30%）
2. 增加振幅过滤（1%-18%）
3. 增加涨跌幅过滤（按板块区分）
4. 强势形态通道增加range下限
"""

import pandas as pd
import numpy as np
import logging
import os

# 配置日志
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def get_market_type(code):
    """根据股票代码判断市场类型和涨停幅度"""
    if code.startswith(('8', '4', '43', '83', '92')):
        return 'bj', 0.30  # 北交所 30%
    elif code.startswith('300'):
        return 'cy', 0.20  # 创业板 20%
    elif code.startswith('688'):
        return 'kc', 0.20  # 科创板 20%
    else:
        return 'main', 0.10  # 主板 10%

def calculate_limit_up_price(close, limit_pct):
    """计算涨停价"""
    return close * (1 + limit_pct)

def phase_a_filtering(df):
    """第一阶段筛选"""
    logger.info("开始第一阶段筛选...")
    
    # 1. 剔除ST/*ST
    mask_st = ~df['名称'].str.contains('ST', na=False)
    df = df[mask_st]
    logger.info(f"剔除ST后: {len(df)} 只股票")
    
    # 2. 成交额 ≥ 2亿
    mask_amount = df['成交额'] >= 2e8
    df = df[mask_amount]
    logger.info(f"成交额≥2亿后: {len(df)} 只股票")
    
    # 3. 价格完整性检查
    mask_price = (df['最新价'] > 0) & (df['最高'] > 0) & (df['最低'] > 0) & (df['今开'] > 0)
    df = df[mask_price]
    logger.info(f"价格完整后: {len(df)} 只股票")
    
    # 4. 计算振幅%
    df['振幅_pct'] = ((df['最高'] - df['最低']) / df['昨收']) * 100
    
    # 5. 振幅过滤: 1% ≤ 振幅 ≤ 18%
    mask_amplitude = (df['振幅_pct'] >= 1.0) & (df['振幅_pct'] <= 18.0)
    df = df[mask_amplitude]
    logger.info(f"振幅过滤后: {len(df)} 只股票")
    
    # 6. 涨跌幅过滤（按板块）
    def get_min_change_pct(code):
        market_type, _ = get_market_type(code)
        if market_type == 'main':
            return 3.0
        elif market_type in ['cy', 'kc']:
            return 4.0
        else:  # bj
            return 5.0
    
    df['min_change_pct'] = df['代码'].apply(get_min_change_pct)
    mask_change = df['涨跌幅'] >= df['min_change_pct']
    df = df[mask_change]
    logger.info(f"涨跌幅过滤后: {len(df)} 只股票")
    
    # 7. 强势形态通道
    eps = 1e-8
    range_val = df['最高'] - df['最低']
    range_ratio = range_val / df['昨收']  # range / last_close
    
    # 强势形态前加range下限：range / last_close ≥ 0.8%
    mask_range_min = range_ratio >= 0.008
    
    close_strength = (df['最新价'] - df['最低']) / np.maximum(range_val, eps)
    body_strength = (df['最新价'] - df['今开']) / np.maximum(range_val, eps)
    upper_shadow = (df['最高'] - np.maximum(df['今开'], df['最新价'])) / np.maximum(range_val, eps)
    
    mask_strong = (
        mask_range_min &
        (close_strength >= 0.75) & 
        (body_strength >= 0.20) & 
        (upper_shadow <= 0.40)
    )
    df_strong = df[mask_strong]
    logger.info(f"强势形态候选: {len(df_strong)} 只股票")
    
    # 8. 触板特殊通道
    def calculate_touch_mask(row):
        market_type, limit_pct = get_market_type(row['代码'])
        limit_up_price = calculate_limit_up_price(row['昨收'], limit_pct)
        return row['最新价'] >= 0.98 * limit_up_price
    
    df['touch_limit'] = df.apply(calculate_touch_mask, axis=1)
    mask_touch = df['touch_limit']
    df_touch = df[mask_touch]
    logger.info(f"触板候选: {len(df_touch)} 只股票")
    
    # 9. 合并候选池
    final_candidates = pd.concat([df_strong, df_touch]).drop_duplicates()
    logger.info(f"最终候选池: {len(final_candidates)} 只股票")
    
    return final_candidates, df_strong, df_touch

def main():
    """主函数"""
    logger.info("🚀 开始第一阶段验证 - 修正版")
    
    # 读取真实数据
    if not os.path.exists('real_market_data.csv'):
        logger.error("❌ 真实数据文件不存在")
        return
    
    df = pd.read_csv('real_market_data.csv')
    logger.info(f"✅ 成功加载 {len(df)} 只股票的真实数据")
    logger.info(f"数据列名: {', '.join(df.columns)}")
    
    # 显示前5只股票
    logger.info("前5只股票:")
    print(df[['代码', '名称', '最新价', '成交额']].head().to_string())
    
    # 执行筛选
    final_candidates, df_strong, df_touch = phase_a_filtering(df)
    
    # 输出结果分析
    logger.info("\n📊 第一阶段筛选结果分析:")
    logger.info(f"强势形态贡献: {len(df_strong)} 只")
    logger.info(f"触板通道贡献: {len(df_touch)} 只")
    
    # 显示Top 10候选
    logger.info("\n🏆 Top 10候选股票:")
    top_10 = final_candidates.head(10)
    print(top_10[['代码', '名称', '最新价', '成交额', '涨跌幅', '振幅_pct']].to_string())
    
    # 保存候选池
    final_candidates.to_csv('phase_a_candidates_fixed.csv', index=False)
    logger.info("✅ 候选池已保存到 phase_a_candidates_fixed.csv")
    
    logger.info("✅ 第一阶段验证完成！")

if __name__ == "__main__":
    main()