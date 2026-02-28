#!/usr/bin/env python3
"""
每日数据获取脚本 - 一次性获取全市场数据并缓存
"""
import akshare as ak
import pandas as pd
import os
from datetime import datetime

def fetch_and_save_daily_data():
    """获取并保存当日全市场数据"""
    print("=== 获取全市场股票列表 ===")
    stock_list = ak.stock_info_a_code_name()
    print(f"✅ 成功获取 {len(stock_list)} 只股票列表")
    
    print("=== 获取全市场实时行情 ===")
    # 添加适当延迟避免反爬虫
    import time
    time.sleep(2)
    
    spot_data = ak.stock_zh_a_spot()
    print(f"✅ 成功获取 {len(spot_data)} 只股票实时行情")
    
    # 保存数据
    data_dir = "data/daily"
    os.makedirs(data_dir, exist_ok=True)
    
    today = datetime.now().strftime('%Y%m%d')
    stock_list_file = f"{data_dir}/stock_list_{today}.csv"
    spot_data_file = f"{data_dir}/spot_data_{today}.csv"
    
    stock_list.to_csv(stock_list_file, index=False, encoding='utf-8-sig')
    spot_data.to_csv(spot_data_file, index=False, encoding='utf-8-sig')
    
    print(f"✅ 数据已保存到:")
    print(f"   股票列表: {stock_list_file}")
    print(f"   实时行情: {spot_data_file}")
    
    return stock_list, spot_data

if __name__ == "__main__":
    fetch_and_save_daily_data()