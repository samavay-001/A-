#!/usr/bin/env python3
"""
测试东财历史数据接口
"""
import akshare as ak
import pandas as pd
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_eastmoney_hist():
    """测试东财历史数据接口"""
    logger.info("=== 测试东财历史数据接口 ===")
    
    try:
        # 测试单只股票
        symbol = "000001"  # 平安银行，不带市场标识
        start_date = "20260201"
        end_date = "20260228"
        
        logger.info(f"获取 {symbol} 的历史数据 ({start_date} - {end_date})")
        
        # 使用后复权
        hist_df = ak.stock_zh_a_hist(
            symbol=symbol,
            period="daily",
            start_date=start_date,
            end_date=end_date,
            adjust="hfq"
        )
        
        if not hist_df.empty:
            logger.info(f"✅ 成功获取 {len(hist_df)} 条历史数据")
            logger.info(f"数据列: {list(hist_df.columns)}")
            logger.info(f"最近数据:\n{hist_df.head()}")
            
            # 检查关键字段
            required_cols = ['日期', '开盘', '最高', '最低', '收盘', '成交量', '成交额', '换手率']
            missing_cols = [col for col in required_cols if col not in hist_df.columns]
            if missing_cols:
                logger.warning(f"缺失列: {missing_cols}")
            else:
                logger.info("✅ 所有必需列都存在")
                
            # 检查数据单位
            logger.info(f"成交量单位: {hist_df['成交量'].iloc[0]} (应该是手)")
            logger.info(f"成交额单位: {hist_df['成交额'].iloc[0]} (应该是元)")
            
        else:
            logger.error("❌ 获取的数据为空")
            
    except Exception as e:
        logger.error(f"❌ 接口调用失败: {e}")

if __name__ == "__main__":
    test_eastmoney_hist()