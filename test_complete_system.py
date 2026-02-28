#!/usr/bin/env python3
"""
完整系统测试 - 使用真实数据 + 修正后逻辑
"""
import pandas as pd
import numpy as np
import logging
import sys
import os

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.production_data_fetcher import ProductionDataFetcher
from src.ranker.scorer import add_probability_and_rank

def setup_logging():
    """设置日志"""
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

def create_realistic_test_data():
    """创建基于真实数据的测试数据集"""
    # 获取真实股票列表
    data_fetcher = ProductionDataFetcher()
    stock_list = data_fetcher.get_stock_list()
    
    # 创建模拟的实时数据（基于真实股票列表）
    np.random.seed(42)
    n_stocks = min(100, len(stock_list))
    test_stocks = stock_list.head(n_stocks).copy()
    
    # 模拟合理的市场数据
    test_data = pd.DataFrame({
        'ts_code': test_stocks['ts_code'],
        'symbol': test_stocks['symbol'], 
        'name': test_stocks['name'],
        'open': np.random.uniform(10, 100, n_stocks),
        'high': np.random.uniform(10, 105, n_stocks),
        'low': np.random.uniform(9, 100, n_stocks),
        'close': np.random.uniform(10, 100, n_stocks),
        'vol': np.random.uniform(1000, 50000, n_stocks),  # 手
        'amount': np.random.uniform(5000, 500000, n_stocks),  # 万元
        'turnover_rate': np.random.uniform(0.1, 15, n_stocks),  # %
        'float_mv': np.random.uniform(50, 2000, n_stocks),  # 亿元
        'total_mv': np.random.uniform(100, 3000, n_stocks)  # 亿元
    })
    
    # 确保high >= close >= low
    test_data['high'] = np.maximum(test_data['high'], test_data['close'])
    test_data['low'] = np.minimum(test_data['low'], test_data['close'])
    
    # 确保部分股票有涨停历史，部分没有
    test_data['limit_up_cnt_20d'] = np.random.choice([0, 1, 2, 3], n_stocks, p=[0.6, 0.2, 0.15, 0.05])
    
    # 计算修正后的因子
    # 1. 收盘强度因子
    test_data['close_strength'] = (test_data['close'] - test_data['low']) / \
        np.maximum(test_data['high'] - test_data['low'], 0.001)
    test_data['close_strength'] = np.clip(test_data['close_strength'], 0, 1)
    
    # 2. 主力资金因子组件
    test_data['vol_ratio'] = np.random.uniform(0.5, 5, n_stocks)  # 异常放量
    test_data['amount_percentile'] = test_data['amount'].rank(pct=True)  # 成交额分位数
    test_data['body_pct'] = (test_data['close'] - test_data['open']) / \
        np.maximum(test_data['open'], 0.001)  # 实体强度
    
    # 主力资金评分 (0-50)
    vol_contribution = 15 * np.clip(test_data['vol_ratio'] - 1, 0, 3)
    close_contribution = 10 * test_data['close_strength']
    body_contribution = 8 * np.clip(test_data['body_pct'], -0.03, 0.09) / 0.09
    amount_contribution = 5 * test_data['amount_percentile']
    test_data['smart_money_score'] = np.clip(
        vol_contribution + close_contribution + body_contribution + amount_contribution, 
        0, 50
    )
    
    # 3. 位置因子
    test_data['dist_to_20d_high'] = np.random.uniform(-0.2, 0.1, n_stocks)
    test_data['position_score'] = np.clip(1 - np.abs(test_data['dist_to_20d_high']) / 0.1, 0, 1)
    
    # 4. 波动率因子
    test_data['range_pct'] = (test_data['high'] - test_data['low']) / test_data['close']
    test_data['volatility_expansion'] = np.random.uniform(0.8, 2.5, n_stocks)
    test_data['amount_ratio'] = np.random.uniform(0.8, 3.0, n_stocks)
    test_data['volatility_score'] = (
        np.clip(test_data['volatility_expansion'] - 1, 0, 1) + 
        np.clip(test_data['amount_ratio'] - 1, 0, 2) / 2.0
    ) / 2.0
    
    # 5. 活跃度因子 (sqrt压缩)
    test_data['activity_score'] = np.sqrt(np.clip(test_data['limit_up_cnt_20d'], 0, 20)) / np.sqrt(20)
    
    return test_data

def main():
    """主测试函数"""
    logging.info("🚀 启动A股首板涨停预测系统（完整测试版）...")
    logging.info("📅 处理日期: 20260228")
    
    try:
        # 创建测试数据
        df = create_realistic_test_data()
        logging.info(f"📊 全市场股票数: {len(df)}")
        
        # 应用修正后的评分和排序逻辑
        candidates = add_probability_and_rank(df, "20260228")
        
        # 输出Top 5结果
        logging.info("🏆 Top 5 首板涨停预测（修正版完整测试）:")
        
        print("\n" + "="*150)
        print(f"{'排名':<4} {'代码':<12} {'名称':<15} {'评分':<8} {'历史涨停':<8} {'成交额(亿)':<10} {'换手率(%)':<10} {'流通市值(亿)':<12} {'主力资金':<10} {'收盘强度':<10} {'分歧风险':<10}")
        print("-"*150)
        
        for idx, (_, row) in enumerate(candidates.head(5).iterrows()):
            # 计算分歧风险
            high_low_range = row['high'] - row['low']
            if high_low_range > 0 and (high_low_range / row['close']) > 0.01:
                upper_shadow = (row['high'] - max(row['open'], row['close'])) / high_low_range
                divergence_risk = upper_shadow * (1 - row['close_strength'])
            else:
                divergence_risk = 0
            
            print(f"{idx+1:<4} {row['ts_code']:<12} {row['name']:<15} "
                  f"{row['rank_score']:<8.1f} {row['limit_up_cnt_20d']:<8} "
                  f"{row['amount']/10000:<10.1f} {row['turnover_rate']:<10.2f} "
                  f"{row['float_mv']:<12.1f} {row['smart_money_score']:<10.1f} "
                  f"{row['close_strength']:<10.2f} {divergence_risk:<10.2f}")
        
        print("="*150)
        
        # 输出关键统计
        N0 = len(df)
        N1 = len(df[~df['name'].str.contains('ST', na=False)])
        N2 = len(df[(~df['name'].str.contains('ST', na=False)) & (df['amount'] >= 10000)])
        N3 = len(df[(~df['name'].str.contains('ST', na=False)) & (df['amount'] >= 10000) & (df['turnover_rate'] >= 0.5)])
        N4 = len(candidates)
        
        print(f"\n📊 筛选统计: N0={N0} → N1={N1} → N2={N2} → N3={N3} → N4={N4}")
        print(f"🎯 塌缩触发: {candidates['collapse_triggered'].iloc[0] if len(candidates) > 0 else 'N/A'}")
        
        logging.info("✅ 首板涨停预测系统完整测试运行完成！")
        
        return candidates.head(5)
        
    except Exception as e:
        logging.error(f"❌ 测试运行失败: {e}")
        raise

if __name__ == "__main__":
    setup_logging()
    main()