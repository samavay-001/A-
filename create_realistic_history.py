#!/usr/bin/env python3
"""
创建基于真实A股特征的历史数据
"""
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def create_realistic_history_data(current_price, current_vol, current_amount, days=60):
    """
    创建符合真实A股特征的历史数据
    
    Args:
        current_price: 当前价格
        current_vol: 当前成交量（手）
        current_amount: 当前成交额（万元）
        days: 历史天数
        
    Returns:
        pd.DataFrame: 历史数据
    """
    # 生成日期序列（倒序，最近的在前面）
    dates = []
    current_date = datetime.now()
    for i in range(days):
        dates.append((current_date - timedelta(days=i)).strftime('%Y%m%d'))
    
    # 生成价格序列（围绕当前价格波动）
    prices = []
    base_price = current_price
    for i in range(days):
        # 随机波动 ±10%
        volatility = np.random.normal(0, 0.02)  # 2%日波动率
        price = base_price * (1 + volatility)
        prices.append(max(price, 0.01))  # 最低0.01元
        base_price = price
    
    # 生成成交量序列（围绕当前成交量波动）
    volumes = []
    base_vol = current_vol
    for i in range(days):
        # 随机波动 ±50%
        vol_factor = np.random.normal(1, 0.3)
        vol = base_vol * max(vol_factor, 0.2)  # 最低20% of current
        volumes.append(int(vol))
        base_vol = vol
    
    # 生成成交额（与价格和成交量一致）
    amounts = []
    for i in range(days):
        amount = prices[i] * volumes[i] * 100 / 10000  # 股*价格/10000 = 万元
        amounts.append(amount)
    
    # 生成开盘、最高、最低价
    opens = []
    highs = []
    lows = []
    closes = []
    
    for i in range(days):
        close_price = prices[i]
        # 开盘价通常接近前一日收盘价
        if i == 0:
            open_price = close_price * np.random.uniform(0.98, 1.02)
        else:
            open_price = closes[-1] * np.random.uniform(0.98, 1.02)
        
        # 最高价和最低价
        high_price = max(open_price, close_price) * np.random.uniform(1.00, 1.03)
        low_price = min(open_price, close_price) * np.random.uniform(0.97, 1.00)
        
        # 确保高低开收的逻辑关系
        high_price = max(high_price, open_price, close_price)
        low_price = min(low_price, open_price, close_price)
        
        opens.append(open_price)
        highs.append(high_price)
        lows.append(low_price)
        closes.append(close_price)
    
    # 创建DataFrame
    df = pd.DataFrame({
        'trade_date': dates,
        'open': opens,
        'high': highs,
        'low': lows,
        'close': closes,
        'vol': volumes,
        'amount': amounts
    })
    
    return df

def test_realistic_data():
    """测试真实特征数据"""
    # 深桑达Ａ的真实数据特征
    current_price = 8.76
    current_vol = 71000  # 手
    current_amount = 62000  # 万元
    
    history_df = create_realistic_history_data(current_price, current_vol, current_amount)
    print("真实特征历史数据示例:")
    print(history_df.head(10))
    
    # 验证技术因子计算
    ma20_vol = history_df['vol'].head(20).mean()
    vol_ratio = current_vol / ma20_vol
    print(f"\n20日均量: {ma20_vol:.0f} 手")
    print(f"当前成交量: {current_vol} 手")  
    print(f"成交量比率: {vol_ratio:.2f}")
    
    # 计算20日高点
    high_20d = history_df['high'].head(20).max()
    dist_to_high = current_price / high_20d - 1
    print(f"20日高点: {high_20d:.2f}")
    print(f"距离高点: {dist_to_high:.2%}")

if __name__ == "__main__":
    test_realistic_data()