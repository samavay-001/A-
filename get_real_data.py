#!/usr/bin/env python3
"""
获取真实A股行情数据
"""
import pandas as pd
import akshare as ak
import logging

# 设置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def get_real_market_data():
    """获取真实A股市场数据"""
    try:
        logger.info("尝试获取真实行情数据...")
        
        # 获取股票列表
        stock_list = ak.stock_info_a_code_name()
        logger.info(f"成功获取 {len(stock_list)} 只股票列表")
        
        # 获取实时行情
        spot_data = ak.stock_zh_a_spot()
        logger.info(f"成功获取 {len(spot_data)} 只股票的实时行情")
        
        # 查看列名
        print("股票列表列名:", stock_list.columns.tolist())
        print("实时行情列名:", spot_data.columns.tolist())
        
        # 显示前几行数据
        print("\n股票列表前5行:")
        print(stock_list.head())
        print("\n实时行情前5行:")
        print(spot_data.head())
        
        # 保存数据
        stock_list.to_csv('stock_list.csv', index=False)
        spot_data.to_csv('spot_data.csv', index=False)
        
        return stock_list, spot_data
        
    except Exception as e:
        logger.error(f"获取数据失败: {e}")
        return None, None

if __name__ == "__main__":
    get_real_market_data()