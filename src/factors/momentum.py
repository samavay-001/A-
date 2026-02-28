"""
动量/趋势/位置/波动率因子计算
"""
import pandas as pd
import numpy as np
import logging

logger = logging.getLogger(__name__)

def calculate_momentum_factors(df: pd.DataFrame, history_data: dict) -> pd.DataFrame:
    """
    计算动量、趋势、位置、波动率等因子
    
    Args:
        df: 当日数据DataFrame
        history_data: 历史数据字典 {ts_code: historical_df}
        
    Returns:
        pd.DataFrame: 添加了新因子的DataFrame
    """
    try:
        # 初始化新因子列
        new_factors = {
            'ret_1d': [],
            'ret_3d': [],
            'ret_5d': [],
            'ma20_slope': [],
            'dist_to_20d_high': [],
            'dist_to_20d_low': [],
            'range_pct': [],
            'atr14_pct': [],
            'volatility_expansion': [],
            'amount_ratio': [],
            'amount_percentile': []
        }
        
        # 计算成交额分位数（横截面）
        amount_percentiles = df['amount'].rank(pct=True)
        
        for idx, row in df.iterrows():
            ts_code = row['ts_code']
            close_today = row['close']
            high_today = row['high']
            low_today = row['low']
            amount_today = row['amount']
            
            if ts_code in history_data and len(history_data[ts_code]) >= 20:
                hist_df = history_data[ts_code].copy()
                hist_df = hist_df.sort_values('trade_date', ascending=False)
                
                # 1. 动量/趋势因子
                if len(hist_df) >= 2:
                    ret_1d = close_today / hist_df.iloc[1]['close'] - 1
                else:
                    ret_1d = 0
                
                if len(hist_df) >= 4:
                    ret_3d = close_today / hist_df.iloc[3]['close'] - 1
                else:
                    ret_3d = 0
                    
                if len(hist_df) >= 6:
                    ret_5d = close_today / hist_df.iloc[5]['close'] - 1
                else:
                    ret_5d = 0
                
                # MA20斜率
                if len(hist_df) >= 20:
                    ma20_current = hist_df['close'].head(20).mean()
                    ma20_5days_ago = hist_df['close'].iloc[5:25].mean() if len(hist_df) >= 25 else ma20_current
                    ma20_slope = ma20_current / ma20_5days_ago - 1 if ma20_5days_ago != 0 else 0
                else:
                    ma20_slope = 0
                
                # 2. 位置因子
                if len(hist_df) >= 20:
                    high_20d = hist_df['high'].head(20).max()
                    low_20d = hist_df['low'].head(20).min()
                    dist_to_20d_high = close_today / high_20d - 1 if high_20d != 0 else 0
                    dist_to_20d_low = close_today / low_20d - 1 if low_20d != 0 else 0
                else:
                    dist_to_20d_high = 0
                    dist_to_20d_low = 0
                
                # 3. 波动率/振幅因子
                range_pct = (high_today - low_today) / close_today if close_today != 0 else 0
                
                # ATR14计算
                if len(hist_df) >= 14:
                    tr_values = []
                    for i in range(min(14, len(hist_df))):
                        if i == 0:
                            tr = high_today - low_today
                        else:
                            prev_close = hist_df.iloc[i-1]['close']
                            tr = max(
                                hist_df.iloc[i]['high'] - hist_df.iloc[i]['low'],
                                abs(hist_df.iloc[i]['high'] - prev_close),
                                abs(hist_df.iloc[i]['low'] - prev_close)
                            )
                        tr_values.append(tr)
                    atr14 = np.mean(tr_values)
                    atr14_pct = atr14 / close_today if close_today != 0 else 0
                else:
                    atr14_pct = 0
                
                # 波动率扩张
                if len(hist_df) >= 20:
                    atr5 = np.mean(tr_values[:5]) if len(tr_values) >= 5 else atr14
                    atr20 = np.mean(tr_values) if len(tr_values) >= 20 else atr14
                    volatility_expansion = atr5 / atr20 if atr20 != 0 else 1
                else:
                    volatility_expansion = 1
                
                # 4. 成交额/流动性因子
                if len(hist_df) >= 20:
                    amount_20d_mean = hist_df['amount'].head(20).mean()
                    amount_ratio = amount_today / amount_20d_mean if amount_20d_mean != 0 else 1
                else:
                    amount_ratio = 1
                
                amount_percentile = amount_percentiles.iloc[idx]
                
            else:
                # 缺失历史数据时使用默认值
                ret_1d = ret_3d = ret_5d = ma20_slope = 0
                dist_to_20d_high = dist_to_20d_low = 0
                range_pct = atr14_pct = volatility_expansion = 0
                amount_ratio = 1
                amount_percentile = amount_percentiles.iloc[idx]
            
            # 添加到新因子字典
            new_factors['ret_1d'].append(ret_1d)
            new_factors['ret_3d'].append(ret_3d)
            new_factors['ret_5d'].append(ret_5d)
            new_factors['ma20_slope'].append(ma20_slope)
            new_factors['dist_to_20d_high'].append(dist_to_20d_high)
            new_factors['dist_to_20d_low'].append(dist_to_20d_low)
            new_factors['range_pct'].append(range_pct)
            new_factors['atr14_pct'].append(atr14_pct)
            new_factors['volatility_expansion'].append(volatility_expansion)
            new_factors['amount_ratio'].append(amount_ratio)
            new_factors['amount_percentile'].append(amount_percentile)
        
        # 添加新因子到DataFrame
        for factor_name, values in new_factors.items():
            df[factor_name] = values
        
        return df
        
    except Exception as e:
        logger.error(f"Error calculating momentum factors: {e}")
        # 添加默认值
        for factor_name in ['ret_1d', 'ret_3d', 'ret_5d', 'ma20_slope', 
                           'dist_to_20d_high', 'dist_to_20d_low', 'range_pct',
                           'atr14_pct', 'volatility_expansion', 'amount_ratio', 'amount_percentile']:
            df[factor_name] = 0
        return df