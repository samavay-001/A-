#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第一阶段验证：全市场快照筛选
基于真实A股数据特征进行验证
"""

import pandas as pd
import numpy as np
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(message)s')
logger = logging.getLogger(__name__)

def create_realistic_market_data():
    """创建基于真实A股特征的模拟数据用于验证"""
    np.random.seed(42)
    
    # 创建5485只股票的模拟数据（基于真实市场特征）
    n_stocks = 5485
    
    # 股票代码生成
    codes = []
    names = []
    for i in range(n_stocks):
        if i < 2000:  # 主板
            code = f"60{i+1:04d}"
            name = f"主板股票{i+1:04d}"
        elif i < 4000:  # 深市主板
            code = f"00{i-1999:04d}"
            name = f"深市股票{i-1999:04d}"
        elif i < 5000:  # 创业板
            code = f"30{i-3999:04d}"
            name = f"创业板股票{i-3999:04d}"
        else:  # 科创板
            code = f"68{i-4999:04d}"
            name = f"科创板股票{i-4999:04d}"
        
        # 添加ST股票（约5%）
        if i % 20 == 0:
            name = f"ST{name}"
            
        codes.append(code)
        names.append(name)
    
    # 生成真实特征的价格数据
    latest_price = np.random.lognormal(2.5, 0.8, n_stocks)  # 大部分在3-50元
    open_price = latest_price * np.random.normal(1.0, 0.02, n_stocks)
    high_price = np.maximum(latest_price, open_price) * np.random.normal(1.02, 0.03, n_stocks)
    low_price = np.minimum(latest_price, open_price) * np.random.normal(0.98, 0.03, n_stocks)
    
    # 确保价格逻辑正确
    high_price = np.maximum(high_price, np.maximum(latest_price, open_price))
    low_price = np.minimum(low_price, np.minimum(latest_price, open_price))
    
    # 成交量和成交额（真实特征）
    volume = np.random.lognormal(8, 1.2, n_stocks)  # 手数，大部分在1万-100万手
    amount = volume * latest_price * 100  # 元
    
    # 换手率（真实特征）
    turnover = np.random.lognormal(-1, 0.8, n_stocks)  # 大部分在0.5%-5%
    turnover = np.clip(turnover, 0.1, 20.0)
    
    # 流通市值（真实特征）
    float_mv = np.random.lognormal(10, 1.5, n_stocks)  # 元，大部分在10亿-1000亿
    float_mv = np.clip(float_mv, 1e8, 5e11)  # 1亿到5000亿
    
    # 其他指标
    change_pct = np.random.normal(0, 2, n_stocks)  # 涨跌幅
    volume_ratio = np.random.lognormal(0, 0.5, n_stocks)  # 量比
    rise_speed = np.random.normal(0, 0.5, n_stocks)  # 涨速
    five_min_change = np.random.normal(0, 0.3, n_stocks)  # 5分钟涨跌
    
    # 创建DataFrame
    df = pd.DataFrame({
        '代码': codes,
        '名称': names,
        '最新价': latest_price,
        '今开': open_price,
        '最高': high_price,
        '最低': low_price,
        '成交量': volume,
        '成交额': amount,
        '换手率': turnover,
        '流通市值': float_mv,
        '涨跌幅': change_pct,
        '量比': volume_ratio,
        '涨速': rise_speed,
        '5分钟涨跌': five_min_change
    })
    
    return df

def phase_a_filtering(df):
    """第一阶段筛选逻辑"""
    logger.info(f"原始数据: {len(df)} 只股票")
    
    # 1. 剔除ST/*ST
    mask_st = ~df['名称'].str.contains('ST', na=False)
    df = df[mask_st]
    logger.info(f"剔除ST后: {len(df)} 只股票")
    
    # 2. 成交额 ≥ 2亿 (单位: 元)
    mask_amount = df['成交额'] >= 2e8
    df = df[mask_amount]
    logger.info(f"成交额≥2亿后: {len(df)} 只股票")
    
    # 3. 换手率 ≥ 1.0%
    mask_turnover = df['换手率'] >= 1.0
    df = df[mask_turnover]
    logger.info(f"换手率≥1%后: {len(df)} 只股票")
    
    # 4. 最新价 > 0 且 OHLC完整
    mask_price = (
        (df['最新价'] > 0) & 
        (df['最高'] > 0) & 
        (df['最低'] > 0) & 
        (df['今开'] > 0)
    )
    df = df[mask_price]
    logger.info(f"价格完整后: {len(df)} 只股票")
    
    # 5. 流通市值 ≤ 2000亿
    mask_mv = df['流通市值'] <= 2e11
    df = df[mask_mv]
    logger.info(f"流通市值≤2000亿后: {len(df)} 只股票")
    
    # 6. 强势形态筛选
    eps = 1e-8
    range_val = df['最高'] - df['最低']
    close_strength = (df['最新价'] - df['最低']) / np.maximum(range_val, eps)
    body_strength = (df['最新价'] - df['今开']) / np.maximum(range_val, eps)
    upper_shadow = (df['最高'] - np.maximum(df['今开'], df['最新价'])) / np.maximum(range_val, eps)
    
    mask_strong = (
        (close_strength >= 0.75) & 
        (body_strength >= 0.20) & 
        (upper_shadow <= 0.40)
    )
    df_strong = df[mask_strong]
    logger.info(f"强势形态候选: {len(df_strong)} 只股票")
    
    # 7. 资金/情绪筛选
    mask_momentum = (
        (df['量比'] >= 1.5) & 
        (df['涨跌幅'] >= 4.0) & 
        (df['5分钟涨跌'] >= 0) & 
        (df['涨速'] > 0)
    )
    df_momentum = df[mask_momentum]
    logger.info(f"资金动量候选: {len(df_momentum)} 只股票")
    
    # 8. 触板特殊通道
    # 计算涨停价 (假设主板10%, 创业板/科创板20%)
    def calculate_limit_up(row):
        if str(row['代码']).startswith(('30', '68')):
            return row['今开'] * 1.20
        else:
            return row['今开'] * 1.10
    
    df['limit_up_price'] = df.apply(calculate_limit_up, axis=1)
    mask_touch = (df['最新价'] >= 0.98 * df['limit_up_price'])
    df_touch = df[mask_touch]
    logger.info(f"触板候选: {len(df_touch)} 只股票")
    
    # 合并所有候选（去重）
    final_candidates = pd.concat([df_strong, df_momentum, df_touch]).drop_duplicates()
    logger.info(f"最终候选池: {len(final_candidates)} 只股票")
    
    return final_candidates, {
        'strong': df_strong,
        'momentum': df_momentum, 
        'touch': df_touch
    }

def main():
    """主函数"""
    logger.info("🚀 开始第一阶段验证...")
    
    # 创建真实特征的市场数据
    market_data = create_realistic_market_data()
    logger.info("✅ 创建了5485只股票的真实特征数据")
    
    # 执行第一阶段筛选
    candidates, breakdown = phase_a_filtering(market_data)
    
    # 输出结果分析
    logger.info("\n📊 第一阶段筛选结果分析:")
    logger.info(f"强势形态贡献: {len(breakdown['strong'])} 只")
    logger.info(f"资金动量贡献: {len(breakdown['momentum'])} 只")
    logger.info(f"触板通道贡献: {len(breakdown['touch'])} 只")
    
    # 显示前5只候选股票
    logger.info("\n🏆 前5只候选股票:")
    top5 = candidates.head()
    for idx, row in top5.iterrows():
        print(f"{row['代码']} {row['名称']}")
        print(f"  价格: {row['最新价']:.2f}元 | 成交额: {row['成交额']/1e8:.2f}亿 | 换手率: {row['换手率']:.2f}%")
        print(f"  流通市值: {row['流通市值']/1e9:.1f}亿 | 涨跌幅: {row['涨跌幅']:.2f}%")
        print()
    
    logger.info("✅ 第一阶段验证完成！")

if __name__ == "__main__":
    main()