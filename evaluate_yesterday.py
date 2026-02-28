#!/usr/bin/env python3
"""
评估昨日预测结果 - 计算命中率和可交易涨停统计
"""
import pandas as pd
import os
import sys
import logging
from datetime import datetime, timedelta
import akshare as ak

# 添加项目路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

def setup_logging():
    """设置日志"""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    logging.basicConfig(level=logging.INFO)

def get_previous_trading_date(date_str: str) -> str:
    """获取前一个交易日期"""
    from src.core.limit_rules import get_previous_trading_dates
    dates = get_previous_trading_dates(date_str, days=1)
    return dates[0] if dates else None

def load_prediction_results(trade_date: str) -> pd.DataFrame:
    """加载预测结果"""
    output_dir = "output"
    filename = f"final_{trade_date}.csv"
    filepath = os.path.join(output_dir, filename)
    
    if not os.path.exists(filepath):
        logging.warning(f"Prediction file not found: {filepath}")
        return pd.DataFrame()
    
    try:
        df = pd.read_csv(filepath)
        return df.head(5)  # 只取Top5
    except Exception as e:
        logging.error(f"Error loading prediction results: {e}")
        return pd.DataFrame()

def get_actual_limit_up_data(trade_date: str) -> pd.DataFrame:
    """获取实际涨停数据"""
    try:
        # 获取涨停股池
        zt_pool = ak.stock_zt_pool_em(date=trade_date)
        if zt_pool is None or zt_pool.empty:
            logging.warning(f"No actual limit-up data for {trade_date}")
            return pd.DataFrame()
        
        # 提取必要字段
        actual_df = pd.DataFrame({
            'ts_code': zt_pool['代码'].astype(str),
            'name': zt_pool['名称'],
            'close': zt_pool['最新价'],
            'high': zt_pool['最新价'],  # 涨停股最高价等于收盘价
            'open': zt_pool['开盘价'] if '开盘价' in zt_pool.columns else zt_pool['最新价'],
            'pre_close': zt_pool['昨收'] if '昨收' in zt_pool.columns else zt_pool['最新价'] / 1.1
        })
        
        # 判断是否为一字板（开盘即涨停）
        actual_df['is_yiziban'] = (actual_df['open'] >= actual_df['pre_close'] * 1.095)
        
        return actual_df
        
    except Exception as e:
        logging.error(f"Error getting actual limit-up data: {e}")
        return pd.DataFrame()

def calculate_hit_statistics(predictions: pd.DataFrame, actual: pd.DataFrame, trade_date: str) -> dict:
    """计算命中统计"""
    if predictions.empty or actual.empty:
        return {
            'date': trade_date,
            'limit_up_hits': 0,
            'tradable_limit_up_hits': 0,
            'total_predictions': len(predictions),
            'actual_limit_up_count': len(actual)
        }
    
    # 转换股票代码格式（添加交易所后缀）
    def format_ts_code(code):
        code_str = str(code)
        if code_str.startswith('6'):
            return f"{code_str}.SH"
        elif code_str.startswith('8') or code_str.startswith('4'):
            return f"{code_str}.BJ"
        else:
            return f"{code_str}.SZ"
    
    pred_codes = set(predictions['ts_code'].apply(lambda x: str(x).split('.')[0]))
    actual_codes = set(actual['ts_code'])
    
    # 涨停命中数
    limit_up_hits = len(pred_codes & actual_codes)
    
    # 可交易涨停命中数（排除一字板）
    tradable_actual = actual[~actual['is_yiziban']]
    tradable_codes = set(tradable_actual['ts_code'])
    tradable_limit_up_hits = len(pred_codes & tradable_codes)
    
    return {
        'date': trade_date,
        'limit_up_hits': limit_up_hits,
        'tradable_limit_up_hits': tradable_limit_up_hits,
        'total_predictions': len(predictions),
        'actual_limit_up_count': len(actual)
    }

def calculate_rolling_statistics(days: int = 30) -> dict:
    """计算滚动统计"""
    tracking_file = "output/probability_tracking.csv"
    if not os.path.exists(tracking_file):
        return {}
    
    try:
        df = pd.read_csv(tracking_file)
        if df.empty:
            return {}
        
        # 假设tracking文件包含历史命中信息
        # 这里简化处理，实际应该从专门的评估文件读取
        recent_data = df.tail(days)
        
        if len(recent_data) == 0:
            return {}
        
        limit_up_mean = recent_data.get('limit_up_hits', pd.Series()).mean()
        limit_up_std = recent_data.get('limit_up_hits', pd.Series()).std()
        tradable_mean = recent_data.get('tradable_limit_up_hits', pd.Series()).mean()
        tradable_std = recent_data.get('tradable_limit_up_hits', pd.Series()).std()
        
        total_pred = recent_data.get('total_predictions', pd.Series()).iloc[-1] if len(recent_data) > 0 else 5
        
        return {
            'limit_up_mean': limit_up_mean,
            'limit_up_std': limit_up_std,
            'tradable_limit_up_mean': tradable_mean,
            'tradable_limit_up_std': tradable_std,
            'limit_up_hit_rate': limit_up_mean / total_pred if total_pred > 0 else 0,
            'tradable_hit_rate': tradable_mean / total_pred if total_pred > 0 else 0,
            'days': min(days, len(recent_data))
        }
        
    except Exception as e:
        logging.error(f"Error calculating rolling statistics: {e}")
        return {}

def main():
    """主函数"""
    setup_logging()
    logger = logging.getLogger(__name__)
    
    try:
        # 获取今日日期（用于评估昨日预测）
        today = datetime.now().strftime('%Y%m%d')
        yesterday = get_previous_trading_date(today)
        
        if not yesterday:
            logger.error("Could not determine yesterday's trading date")
            return
        
        logger.info(f"Evaluating predictions for {yesterday} using actual data from {today}")
        
        # 加载预测结果
        predictions = load_prediction_results(yesterday)
        if predictions.empty:
            logger.warning("No prediction results to evaluate")
            return
        
        # 获取实际涨停数据
        actual_data = get_actual_limit_up_data(today)
        
        # 计算命中统计
        stats = calculate_hit_statistics(predictions, actual_data, yesterday)
        
        # 输出结果
        print("\n📊 昨日预测评估结果")
        print("=" * 50)
        print(f"评估日期: {yesterday}")
        print(f"实际涨停数: {stats['actual_limit_up_count']}")
        print(f"预测数量: {stats['total_predictions']}")
        print()
        print("🎯 命中统计:")
        print(f"  涨停命中数: {stats['limit_up_hits']}")
        print(f"  可交易涨停命中数: {stats['tradable_limit_up_hits']}")
        print(f"  涨停命中率: {stats['limit_up_hits']/stats['total_predictions']*100:.1f}%")
        print(f"  可交易涨停命中率: {stats['tradable_limit_up_hits']/stats['total_predictions']*100:.1f}%")
        
        # 计算滚动统计
        rolling_stats = calculate_rolling_statistics(30)
        if rolling_stats:
            print("\n📈 30日滚动统计:")
            print(f"  涨停命中均值: {rolling_stats['limit_up_mean']:.2f} ± {rolling_stats['limit_up_std']:.2f}")
            print(f"  可交易涨停均值: {rolling_stats['tradable_limit_up_mean']:.2f} ± {rolling_stats['tradable_limit_up_std']:.2f}")
            print(f"  涨停命中率: {rolling_stats['limit_up_hit_rate']*100:.1f}%")
            print(f"  可交易命中率: {rolling_stats['tradable_hit_rate']*100:.1f}%")
        
        # 保存评估结果
        eval_file = "output/evaluation_history.csv"
        eval_df = pd.DataFrame([stats])
        
        if os.path.exists(eval_file):
            existing_df = pd.read_csv(eval_file)
            combined_df = pd.concat([existing_df, eval_df], ignore_index=True)
        else:
            combined_df = eval_df
        
        combined_df.to_csv(eval_file, index=False, encoding='utf-8-sig')
        logger.info(f"Evaluation results saved to {eval_file}")
        
    except Exception as e:
        logger.error(f"Error in evaluation: {e}")
        raise

if __name__ == "__main__":
    main()