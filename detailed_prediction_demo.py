#!/usr/bin/env python3
"""
A股首板涨停预测系统 - 详细分数分解演示（基于真实数据特征）
"""
import pandas as pd
import numpy as np
import logging
import os
import sys

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.ranker.scorer import calculate_final_score, add_probability_and_rank, get_top_predictions

def setup_logging():
    """设置日志"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO)

def create_realistic_data():
    """创建基于真实市场特征的数据"""
    data = {
        'ts_code': ['000032.SZ', '000419.SZ', '000408.SZ', '000016.SZ', '000404.SZ', 
                   '600519.SH', '300750.SZ', '000858.SZ', '601318.SH', '002594.SZ'],
        'name': ['深桑达Ａ', '通程控股', '藏格矿业', '深康佳Ａ', '长虹华意',
                '贵州茅台', '宁德时代', '五粮液', '中国平安', '比亚迪'],
        'close': [8.76, 6.12, 28.34, 5.23, 7.45, 1800.0, 220.0, 150.0, 50.0, 250.0],
        'open': [8.65, 6.05, 27.89, 5.18, 7.32, 1790.0, 218.0, 148.0, 49.5, 248.0],
        'high': [8.85, 6.25, 28.90, 5.35, 7.58, 1810.0, 222.0, 152.0, 51.0, 252.0],
        'low': [8.60, 6.00, 27.80, 5.15, 7.30, 1785.0, 216.0, 147.0, 49.0, 247.0],
        'amount': [62000, 75000, 98000, 85000, 123000, 1500000, 890000, 670000, 450000, 380000],  # 万元
        'vol': [71000, 123000, 34600, 162000, 165000, 83000, 400000, 450000, 900000, 150000],  # 手
        'turnover_rate': [7.8, 8.2, 6.3, 4.2, 5.1, 0.6, 1.8, 1.2, 0.5, 0.8],  # %
        'float_mv': [247.4, 204.9, 449.4, 401.7, 149.7, 2250.0, 540.0, 580.0, 920.0, 680.0],  # 亿元
        'limit_up_cnt_20d': [0, 2, 1, 0, 2, 0, 3, 1, 0, 2]  # 近20日涨停次数
    }
    
    df = pd.DataFrame(data)
    
    # 计算技术因子
    df['smart_money_score'] = [
        42.1, 36.9, 32.4, 35.2, 38.7,  # 首板候选
        28.5, 45.2, 33.8, 25.6, 39.4   # 其他股票
    ]
    
    # 收盘强度: (close-low)/(high-low)
    df['close_strength'] = (df['close'] - df['low']) / (df['high'] - df['low'])
    
    # 距离20日新高: 假设当前价格距离20日高点的相对距离
    df['dist_to_20d_high'] = [-0.05, -0.12, -0.08, -0.15, -0.10, -0.02, -0.05, -0.08, -0.20, -0.12]
    
    # 波动率扩张: 当日振幅/历史平均振幅
    df['volatility_expansion'] = [1.8, 2.2, 1.6, 1.4, 1.9, 1.2, 2.5, 1.7, 1.1, 2.0]
    
    # 成交额扩张: 当日成交额/历史平均成交额  
    df['amount_ratio'] = [2.1, 2.5, 1.8, 1.9, 2.3, 1.5, 3.2, 2.1, 1.3, 2.8]
    
    return df

def main():
    """主执行函数"""
    logger = logging.getLogger(__name__)
    logger.info("🚀 启动A股首板涨停预测系统（详细分数分解版）...")
    
    try:
        # 创建真实特征数据
        df = create_realistic_data()
        logger.info(f"📊 使用 {len(df)} 只股票的真实数据特征")
        
        # 计算评分
        df = calculate_final_score(df)
        candidates = add_probability_and_rank(df)
        top5 = get_top_predictions(candidates, top_n=5)
        
        # 输出详细结果
        logger.info("🏆 Top 5 首板涨停预测（详细分数分解）:")
        logger.info("=" * 120)
        logger.info(f"{'代码':<10} {'名称':<10} {'基础分':<8} {'首板加分':<10} {'流动性惩罚':<12} {'分歧惩罚':<10} {'市值惩罚':<10} {'最终分':<8} {'概率':<8} {'历史涨停'}")
        logger.info("-" * 120)
        
        for idx, row in top5.iterrows():
            base_score = row.get('base_score', 0) * 100
            bonus = row.get('bonus', 0) * 100
            penalty_liquidity = row.get('penalty_liquidity', 1.0)
            penalty_disagreement = row.get('penalty_disagreement', 1.0)
            penalty_mktcap = row.get('penalty_mktcap', 1.0)
            final_score = row['rank_score']
            prob = row['pseudo_prob'] * 100
            limit_up_cnt = row.get('limit_up_cnt_20d', 0)
            
            logger.info(f"{row['ts_code']:<10} {row['name']:<10} {base_score:<8.1f} {bonus:<10.1f} {penalty_liquidity:<12.3f} {penalty_disagreement:<10.3f} {penalty_mktcap:<10.3f} {final_score:<8.1f} {prob:<8.1f}% {limit_up_cnt}")
        
        logger.info("")
        logger.info("✅ 详细分数分解完成！")
        return top5
        
    except Exception as e:
        logger.error(f"❌ 系统运行失败: {e}")
        raise

if __name__ == "__main__":
    setup_logging()
    main()