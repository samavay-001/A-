#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
第二阶段：基于第一阶段候选池的历史数据拉取与完整因子计算
"""

import pandas as pd
import numpy as np
import akshare as ak
import os
import time
import logging
from datetime import datetime, timedelta

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def get_trade_date(days_ago=1):
    """获取交易日期"""
    today = datetime.now()
    target_date = today - timedelta(days=days_ago)
    return target_date.strftime('%Y%m%d')

def calculate_ma20(prices):
    """计算20日均线"""
    if len(prices) < 20:
        return None
    return np.mean(prices[-20:])

def calculate_hh20(highs):
    """计算20日最高价"""
    if len(highs) < 20:
        return None
    return np.max(highs[-20:])

def calculate_atr20(highs, lows, closes):
    """计算20日平均真实波幅(ATR)"""
    if len(highs) < 21:
        return None
    
    tr_values = []
    for i in range(1, min(21, len(highs))):
        tr1 = highs[i] - lows[i]
        tr2 = abs(highs[i] - closes[i-1])
        tr3 = abs(lows[i] - closes[i-1])
        tr = max(tr1, tr2, tr3)
        tr_values.append(tr)
    
    return np.mean(tr_values)

def count_limit_ups(closes, opens, limit_pct=0.099):
    """计算近20日涨停次数（简化版）"""
    if len(closes) < 21:
        return 0
    
    limit_up_count = 0
    for i in range(max(0, len(closes)-20), len(closes)):
        if i == 0:
            continue
        prev_close = closes[i-1]
        today_open = opens[i]
        today_close = closes[i]
        
        # 简化涨停判断：收盘价接近开盘价的1.1倍
        if today_close >= prev_close * (1 + limit_pct):
            limit_up_count += 1
    
    return limit_up_count

def get_symbol_from_code(code):
    """从代码提取symbol（去掉交易所前缀）"""
    if code.startswith('bj'):
        return code[2:]
    elif code.startswith(('sh', 'sz')):
        return code[2:]
    else:
        return code

def fetch_history_with_retry(symbol, end_date, days=60, max_retries=3):
    """带重试机制的历史数据获取"""
    start_date = (datetime.strptime(end_date, '%Y%m%d') - timedelta(days=days+10)).strftime('%Y%m%d')
    
    for attempt in range(max_retries):
        try:
            # 使用新浪历史数据接口
            hist_df = ak.stock_zh_a_daily(
                symbol=f"sh{symbol}" if symbol.startswith('6') else f"sz{symbol}",
                start_date=start_date,
                end_date=end_date,
                adjust=""
            )
            
            if not hist_df.empty:
                return hist_df
            else:
                logger.warning(f"Empty data for {symbol}, attempt {attempt + 1}")
                
        except Exception as e:
            logger.warning(f"Failed to get history for {symbol}: {e}, attempt {attempt + 1}")
            if attempt < max_retries - 1:
                time.sleep(2 ** attempt)  # 指数退避
        
    return None

def main():
    """主函数"""
    logger.info("开始第二阶段：历史数据拉取与因子计算")
    
    # 加载第一阶段候选池
    candidates_df = pd.read_csv('phase_a_candidates.csv')
    logger.info(f"加载第一阶段候选池: {len(candidates_df)} 只股票")
    
    # 获取交易日期
    trade_date = get_trade_date(1)
    logger.info(f"处理交易日期: {trade_date}")
    
    # 创建缓存目录
    cache_dir = f"cache/{trade_date}"
    os.makedirs(cache_dir, exist_ok=True)
    
    # 存储结果
    results = []
    
    # 处理每只候选股票
    for idx, row in candidates_df.iterrows():
        code = row['代码']
        name = row['名称']
        
        logger.info(f"处理 {idx+1}/{len(candidates_df)}: {code} {name}")
        
        # 构建缓存文件路径
        cache_file = f"{cache_dir}/{code}.csv"
        
        # 检查缓存
        if os.path.exists(cache_file):
            try:
                hist_df = pd.read_csv(cache_file)
                logger.info(f"使用缓存数据: {code}")
            except Exception as e:
                logger.warning(f"缓存读取失败 {code}: {e}")
                hist_df = None
        else:
            # 获取历史数据
            symbol = get_symbol_from_code(code)
            hist_df = fetch_history_with_retry(symbol, trade_date, days=60)
            
            # 保存到缓存
            if hist_df is not None:
                hist_df.to_csv(cache_file, index=False)
                logger.info(f"保存缓存: {code}")
        
        # 计算技术因子
        if hist_df is not None and len(hist_df) >= 20:
            # 提取价格数据
            closes = hist_df['close'].values
            opens = hist_df['open'].values  
            highs = hist_df['high'].values
            lows = hist_df['low'].values
            volumes = hist_df['volume'].values  # 股
            
            # 计算技术指标
            ma20_vol = calculate_ma20(volumes)
            hh20 = calculate_hh20(highs)
            atr20 = calculate_atr20(highs, lows, closes)
            limit_up_count = count_limit_ups(closes, opens)
            
            # 当前数据
            current_close = row['最新价']
            current_open = row['今开']
            current_high = row['最高']
            current_low = row['最低']
            current_volume = row['成交量'] * 100  # 手转股
            current_amount = row['成交额']
            
            # 计算因子
            # 1. 异常放量
            if ma20_vol and ma20_vol > 0:
                vol_ratio = current_volume / ma20_vol
                abnormal_vol = np.log(vol_ratio) if vol_ratio > 0 else 0
                abnormal_vol = np.clip(abnormal_vol, -2, 3)  # 截断
            else:
                abnormal_vol = 0
            
            # 2. 成交额分位数（在候选池中计算）
            amount_rank = (candidates_df['成交额'] <= current_amount).mean()
            
            # 3. 实体强度
            range_val = current_high - current_low
            if range_val > 0:
                body_strength = (current_close - current_open) / range_val
            else:
                body_strength = 0
            
            # 4. 收盘强度
            if range_val > 0:
                close_strength = (current_close - current_low) / range_val
            else:
                close_strength = 1.0
            
            # 5. 位置因子
            if hh20 and hh20 > 0:
                position_score = 1 - (hh20 - current_close) / hh20
                position_score = np.clip(position_score, 0, 1)
            else:
                position_score = 0
            
            # 6. 波动率因子
            if atr20 and atr20 > 0:
                current_amp = range_val / current_open if current_open > 0 else 0
                amp_ratio = current_amp / (atr20 / current_open) if current_open > 0 else 0
                amp_ratio = np.clip(amp_ratio, 0, 3)
            else:
                amp_ratio = 1
            
            # 7. 活跃度因子
            activity_score = np.sqrt(limit_up_count) if limit_up_count > 0 else 0
            
            # 8. 分歧风险
            if range_val > 0 and (range_val / current_open) > 0.01:
                upper_shadow = (current_high - max(current_open, current_close)) / range_val
                disagreement_penalty = upper_shadow * (1 - close_strength)
                disagreement_penalty = np.clip(disagreement_penalty, 0, 1)
            else:
                disagreement_penalty = 0
            
            # 存储结果
            result_row = {
                '代码': code,
                '名称': name,
                '最新价': current_close,
                '成交额': current_amount,
                '换手率': row['换手率'],
                '流通市值': row['流通市值'],
                'abnormal_vol': abnormal_vol,
                'amount_rank': amount_rank,
                'body_strength': body_strength,
                'close_strength': close_strength,
                'position_score': position_score,
                'amp_ratio': amp_ratio,
                'activity_score': activity_score,
                'disagreement_penalty': disagreement_penalty,
                'limit_up_count': limit_up_count,
                'hit_pattern_channel': row['hit_pattern_channel'],
                'hit_touch_channel': row['hit_touch_channel'],
                'is_new_stock': row['is_new_stock'],
                'mega_liquidity': row['mega_liquidity']
            }
            results.append(result_row)
            
        else:
            logger.warning(f"历史数据不足，跳过: {code}")
    
    # 转换为DataFrame
    if results:
        results_df = pd.DataFrame(results)
        logger.info(f"成功处理 {len(results_df)} 只股票")
        
        # 保存第二阶段结果
        results_df.to_csv(f'phase_b_results_{trade_date}.csv', index=False)
        logger.info(f"第二阶段结果已保存: phase_b_results_{trade_date}.csv")
        
        return results_df
    else:
        logger.error("没有成功处理任何股票")
        return None

if __name__ == "__main__":
    main()