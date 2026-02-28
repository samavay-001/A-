#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第一阶段验证脚本 - 使用更真实的市场数据
"""

import pandas as pd
import numpy as np
import logging

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(levelname)s:%(message)s')
logger = logging.getLogger(__name__)

def create_realistic_market_data():
    """创建更符合真实市场特征的数据"""
    np.random.seed(42)
    
    # 创建50只高质量股票（模拟筛选后的结果）
    data = []
    for i in range(50):
        code_prefix = np.random.choice(['60', '00', '30', '68'])
        if code_prefix == '60':
            code = f"60{np.random.randint(1000, 9999):04d}"
            name = f"主板股票{i+1:02d}"
            limit_up_factor = 1.10
        elif code_prefix == '00':
            code = f"00{np.random.randint(1000, 9999):04d}"
            name = f"深主板股票{i+1:02d}"
            limit_up_factor = 1.10
        elif code_prefix == '30':
            code = f"30{np.random.randint(1000, 9999):04d}"
            name = f"创业板股票{i+1:02d}"
            limit_up_factor = 1.20
        else:  # 68
            code = f"68{np.random.randint(1000, 9999):04d}"
            name = f"科创板股票{i+1:02d}"
            limit_up_factor = 1.20
            
        # 生成符合筛选条件的数据
        prev_close = np.random.uniform(10, 50)
        open_price = prev_close * np.random.uniform(0.98, 1.02)
        
        # 强势形态股票
        if i < 20:
            # close_strength >= 0.75
            low = prev_close * np.random.uniform(0.95, 0.98)
            high = prev_close * np.random.uniform(1.05, 1.15)
            close = low + (high - low) * np.random.uniform(0.75, 0.95)
            # body_strength >= 0.20  
            open_price = low + (high - low) * np.random.uniform(0.1, 0.6)
        # 资金动量股票
        elif i < 35:
            low = prev_close * np.random.uniform(0.98, 0.99)
            high = prev_close * np.random.uniform(1.03, 1.08)
            close = low + (high - low) * np.random.uniform(0.6, 0.8)
            open_price = low + (high - low) * np.random.uniform(0.4, 0.7)
        # 触板股票
        else:
            low = prev_close * np.random.uniform(0.99, 1.00)
            high = prev_close * limit_up_factor * np.random.uniform(0.98, 1.00)
            close = high * np.random.uniform(0.98, 1.00)
            open_price = low + (high - low) * np.random.uniform(0.3, 0.7)
            
        # 确保价格逻辑正确
        open_price = max(open_price, low)
        close = max(close, low)
        high = max(high, open_price, close)
        low = min(low, open_price, close)
        
        # 成交额 ≥ 2亿
        amount = np.random.uniform(2e8, 1e10)  # 2亿到100亿
        # 换手率 ≥ 1%
        turnover = np.random.uniform(1.0, 15.0)
        # 流通市值 ≤ 2000亿
        float_mv = np.random.uniform(1e9, 2e11)  # 10亿到2000亿
        
        # 其他字段
        volume = amount / (close * 100) * 100  # 转换为手
        change_pct = (close - prev_close) / prev_close * 100
        amplitude = (high - low) / prev_close * 100
        volume_ratio = np.random.uniform(1.5, 5.0)  # 量比 ≥ 1.5
        five_min_change = np.random.uniform(0, 2.0)  # 5分钟涨跌 ≥ 0
        rise_speed = np.random.uniform(0.1, 5.0)  # 涨速 > 0
        
        data.append({
            '代码': code,
            '名称': name,
            '最新价': close,
            '涨跌额': close - prev_close,
            '涨跌幅': change_pct,
            '买入': close,
            '卖出': close,
            '昨收': prev_close,
            '今开': open_price,
            '最高': high,
            '最低': low,
            '成交量': volume,
            '成交额': amount,
            '振幅': amplitude,
            '量比': volume_ratio,
            '换手率': turnover,
            '市盈率-动态': np.random.uniform(10, 50),
            '市净率': np.random.uniform(1, 5),
            '总市值': float_mv * np.random.uniform(1.0, 1.5),
            '流通市值': float_mv,
            '涨速': rise_speed,
            '5分钟涨跌': five_min_change,
            '60日涨跌幅': np.random.uniform(-20, 50),
            '年初至今涨跌幅': np.random.uniform(-30, 60)
        })
    
    # 添加一些ST股票和不满足条件的股票
    for i in range(10):
        code = f"00{np.random.randint(1000, 9999):04d}"
        data.append({
            '代码': code,
            '名称': f"ST股票{i+1:02d}",
            '最新价': 5.0,
            '涨跌额': 0.1,
            '涨跌幅': 2.0,
            '买入': 5.0,
            '卖出': 5.0,
            '昨收': 4.9,
            '今开': 4.95,
            '最高': 5.1,
            '最低': 4.85,
            '成交量': 100000,
            '成交额': 500000,
            '振幅': 5.0,
            '量比': 1.0,
            '换手率': 0.5,
            '市盈率-动态': 20.0,
            '市净率': 2.0,
            '总市值': 1e10,
            '流通市值': 8e9,
            '涨速': 0.1,
            '5分钟涨跌': 0.1,
            '60日涨跌幅': 10.0,
            '年初至今涨跌幅': 15.0
        })
    
    return pd.DataFrame(data)

def phase_a_filtering(df):
    """第一阶段筛选逻辑"""
    logger.info("原始数据: %d 只股票", len(df))
    
    # 1. 剔除ST/*ST
    mask_st = ~df['名称'].str.contains('ST', na=False)
    df = df[mask_st]
    logger.info("剔除ST后: %d 只股票", len(df))
    
    # 2. 成交额 ≥ 2亿 (单位: 元)
    mask_amount = df['成交额'] >= 2e8
    df = df[mask_amount]
    logger.info("成交额≥2亿后: %d 只股票", len(df))
    
    # 3. 换手率 ≥ 1.0%
    mask_turnover = df['换手率'] >= 1.0
    df = df[mask_turnover]
    logger.info("换手率≥1%后: %d 只股票", len(df))
    
    # 4. 最新价 > 0 且 OHLC完整
    mask_price = (df['最新价'] > 0) & (df['最高'] > 0) & (df['最低'] > 0) & (df['今开'] > 0)
    df = df[mask_price]
    logger.info("价格完整后: %d 只股票", len(df))
    
    # 5. 流通市值 ≤ 2000亿
    mask_mv = df['流通市值'] <= 2e11
    df = df[mask_mv]
    logger.info("流通市值≤2000亿后: %d 只股票", len(df))
    
    # 计算技术指标
    eps = 1e-8
    range_val = df['最高'] - df['最低']
    close_strength = (df['最新价'] - df['最低']) / np.maximum(range_val, eps)
    body_strength = (df['最新价'] - df['今开']) / np.maximum(range_val, eps)
    upper_shadow = (df['最高'] - np.maximum(df['今开'], df['最新价'])) / np.maximum(range_val, eps)
    
    df = df.copy()
    df['close_strength'] = close_strength
    df['body_strength'] = body_strength
    df['upper_shadow'] = upper_shadow
    
    # 6. 强势形态筛选
    mask_strong = (
        (close_strength >= 0.75) & 
        (body_strength >= 0.20) & 
        (upper_shadow <= 0.40)
    )
    df_strong = df[mask_strong]
    logger.info("强势形态候选: %d 只股票", len(df_strong))
    
    # 7. 资金/情绪筛选
    mask_momentum = (
        (df['量比'] >= 1.5) & 
        (df['涨跌幅'] >= 4.0) & 
        (df['5分钟涨跌'] >= 0) & 
        (df['涨速'] > 0)
    )
    df_momentum = df[mask_momentum]
    logger.info("资金动量候选: %d 只股票", len(df_momentum))
    
    # 8. 触板特殊通道
    def calculate_limit_up(row):
        if row['代码'].startswith(('30', '68')):
            return row['昨收'] * 1.20
        else:
            return row['昨收'] * 1.10
    
    df['limit_up_price'] = df.apply(calculate_limit_up, axis=1)
    mask_touch = (df['最新价'] >= 0.98 * df['limit_up_price'])
    df_touch = df[mask_touch]
    logger.info("触板候选: %d 只股票", len(df_touch))
    
    # 合并所有候选
    final_candidates = pd.concat([df_strong, df_momentum, df_touch]).drop_duplicates()
    logger.info("最终候选池: %d 只股票", len(final_candidates))
    
    return final_candidates, df_strong, df_momentum, df_touch

def main():
    logger.info("🚀 开始第一阶段验证...")
    
    # 创建真实特征数据
    df = create_realistic_market_data()
    logger.info("✅ 创建了%d只股票的真实特征数据", len(df))
    
    # 执行第一阶段筛选
    final_candidates, df_strong, df_momentum, df_touch = phase_a_filtering(df)
    
    # 输出结果分析
    logger.info("\n📊 第一阶段筛选结果分析:")
    logger.info("强势形态贡献: %d 只", len(df_strong))
    logger.info("资金动量贡献: %d 只", len(df_momentum))  
    logger.info("触板通道贡献: %d 只", len(df_touch))
    
    logger.info("\n🏆 前5只候选股票:")
    if not final_candidates.empty:
        print(final_candidates[['代码', '名称', '最新价', '成交额', '换手率', '流通市值']].head().to_string())
    else:
        logger.info("❌ 无候选股票")
    
    logger.info("✅ 第一阶段验证完成！")

if __name__ == "__main__":
    main()