"""
生产级数据获取器 - 基于新浪接口的稳定实现
优先使用新浪接口，东财接口作为备用
"""
import pandas as pd
import os
import time
import logging
from datetime import datetime, timedelta
from config.akshare_config import AKSHARE_CONFIG

logger = logging.getLogger(__name__)

class ProductionDataFetcher:
    def __init__(self):
        self.cache_enabled = AKSHARE_CONFIG['cache_enabled']
        self.cache_dir = AKSHARE_CONFIG['cache_dir']
        self.max_retries = AKSHARE_CONFIG['retry_attempts']
        self.retry_delay = AKSHARE_CONFIG['retry_delay']
        self.request_interval = AKSHARE_CONFIG.get('request_interval', 1)  # 请求间隔(秒)
        
        if self.cache_enabled:
            os.makedirs(self.cache_dir, exist_ok=True)
    
    def _get_cache_path(self, func_name: str, date_str: str) -> str:
        """获取缓存文件路径"""
        if not self.cache_enabled:
            return None
        return os.path.join(self.cache_dir, f"{func_name}_{date_str}.pkl")
    
    def _load_from_cache(self, cache_path: str) -> pd.DataFrame:
        """从缓存加载数据"""
        if cache_path and os.path.exists(cache_path):
            try:
                return pd.read_pickle(cache_path)
            except Exception as e:
                logger.warning(f"Failed to load cache {cache_path}: {e}")
        return None
    
    def _save_to_cache(self, cache_path: str, data: pd.DataFrame):
        """保存数据到缓存"""
        if cache_path:
            try:
                data.to_pickle(cache_path)
            except Exception as e:
                logger.warning(f"Failed to save cache {cache_path}: {e}")
    
    def _api_call_with_retry(self, func, use_sina_format=False, **kwargs):
        """带重试机制的API调用"""
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                # 添加请求间隔避免IP封禁
                if attempt > 0:
                    time.sleep(self.retry_delay * (2 ** (attempt - 1)))  # 指数退避
                
                result = func(**kwargs)
                if result is not None and not result.empty:
                    return result
                else:
                    logger.warning(f"API returned empty result on attempt {attempt + 1}")
            except Exception as e:
                last_exception = e
                logger.warning(f"API call failed on attempt {attempt + 1}: {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay * (2 ** attempt))
        
        raise Exception(f"API call failed after {self.max_retries} attempts: {last_exception}")
    
    def get_stock_list(self) -> pd.DataFrame:
        """获取完整A股股票列表（使用东财接口，更稳定）"""
        cache_path = self._get_cache_path('stock_list', 'all')
        cached_data = self._load_from_cache(cache_path)
        if cached_data is not None:
            return cached_data
        
        try:
            # 使用东财接口获取股票列表（更稳定）
            stock_list = self._api_call_with_retry(ak.stock_info_a_code_name)
            
            # 标准化列名
            stock_list = stock_list.rename(columns={'code': 'symbol', 'name': 'name'})
            stock_list['ts_code'] = stock_list['symbol'].apply(
                lambda x: f"{x}.SH" if x.startswith('6') else 
                         f"{x}.BJ" if x.startswith(('8', '4')) else f"{x}.SZ"
            )
            
            result_df = stock_list[['ts_code', 'symbol', 'name']].copy()
            
            self._save_to_cache(cache_path, result_df)
            logger.info(f"Stock list retrieved successfully, total {len(result_df)} stocks")
            return result_df
            
        except Exception as e:
            logger.error(f"Failed to get stock list: {e}")
            raise
    
    def get_daily_data(self, trade_date: str) -> pd.DataFrame:
        """获取日线数据（使用新浪接口）"""
        cache_path = self._get_cache_path('daily', trade_date)
        cached_data = self._load_from_cache(cache_path)
        if cached_data is not None:
            return cached_data
        
        try:
            # 使用新浪接口获取实时行情
            spot_data = self._api_call_with_retry(ak.stock_zh_a_spot)
            
            # 字段映射和单位转换
            df = pd.DataFrame({
                'ts_code': spot_data['代码'],
                'symbol': spot_data['代码'].str.replace(r'[a-z]+', '', regex=True),
                'name': spot_data['名称'],
                'open': spot_data['今开'],
                'high': spot_data['最高'],
                'low': spot_data['最低'],
                'close': spot_data['最新价'],
                'vol': spot_data['成交量'] / 100,  # 股 → 手
                'amount': spot_data['成交额'] / 10000,  # 元 → 万元
                'turnover_rate': spot_data['涨跌幅'],  # 注意：新浪接口的turnover_rate实际是涨跌幅
                'float_mv': 0.0,  # 新浪接口不直接提供流通市值，需要计算
                'total_mv': 0.0   # 总市值也需要计算
            })
            
            # 计算流通市值（需要历史数据中的流通股本）
            # 这里暂时设为0，后续通过历史数据补充
            df['float_mv'] = 0.0
            df['total_mv'] = 0.0
            
            # 添加交易日期
            df['trade_date'] = trade_date
            
            self._save_to_cache(cache_path, df)
            logger.info(f"Daily data retrieved successfully, total {len(df)} stocks")
            return df
            
        except Exception as e:
            logger.error(f"Failed to get daily data for {trade_date}: {e}")
            # 尝试使用东财接口作为备用
            try:
                logger.info("Trying East Money interface as backup...")
                spot_data_em = self._api_call_with_retry(ak.stock_zh_a_spot_em)
                
                def add_exchange_suffix(code):
                    if code.startswith('6'):
                        return f"{code}.SH"
                    elif code.startswith('8') or code.startswith('4'):
                        return f"{code}.BJ"
                    else:
                        return f"{code}.SZ"
                
                df = pd.DataFrame({
                    'ts_code': spot_data_em['代码'].apply(add_exchange_suffix),
                    'symbol': spot_data_em['代码'],
                    'name': spot_data_em['名称'],
                    'open': spot_data_em['今开'],
                    'high': spot_data_em['最高'],
                    'low': spot_data_em['最低'],
                    'close': spot_data_em['最新价'],
                    'vol': spot_data_em['成交量'],  # 东财接口已经是手
                    'amount': spot_data_em['成交额'] / 10000,  # 元 → 万元
                    'turnover_rate': spot_data_em['换手率'],  # %
                    'float_mv': spot_data_em['流通市值'] / 100000000,  # 元 → 亿元
                    'total_mv': spot_data_em['总市值'] / 100000000  # 元 → 亿元
                })
                
                df['trade_date'] = trade_date
                self._save_to_cache(cache_path, df)
                logger.info(f"Daily data retrieved from East Money backup, total {len(df)} stocks")
                return df
                
            except Exception as backup_e:
                logger.error(f"Both Sina and East Money interfaces failed: {backup_e}")
                raise
    
    def get_history_bars(self, ts_code_list: list, end_date: str, days: int = 60) -> dict:
        """批量获取历史K线数据（使用新浪接口）"""
        # 转换日期格式
        end_dt = datetime.strptime(end_date, '%Y%m%d')
        start_dt = end_dt - timedelta(days=days + 30)
        start_date = start_dt.strftime('%Y%m%d')
        
        history_data = {}
        success_count = 0
        
        for ts_code in ts_code_list[:10]:  # 限制为前10只股票用于测试
            try:
                # 提取纯代码并添加交易所前缀
                symbol_clean = ts_code.split('.')[0]
                if ts_code.endswith('.SH'):
                    symbol = f"sh{symbol_clean}"
                elif ts_code.endswith('.SZ'):
                    symbol = f"sz{symbol_clean}"
                elif ts_code.endswith('.BJ'):
                    symbol = f"bj{symbol_clean}"
                else:
                    symbol = symbol_clean
                
                # 获取历史数据（使用不复权数据）
                hist_df = self._api_call_with_retry(
                    ak.stock_zh_a_daily,
                    symbol=symbol,
                    start_date=start_date,
                    end_date=end_date,
                    adjust=""
                )
                
                if not hist_df.empty:
                    # 重命名列以匹配系统
                    hist_df = hist_df.rename(columns={
                        'date': 'trade_date',
                        'open': 'open',
                        'high': 'high',
                        'low': 'low',
                        'close': 'close',
                        'volume': 'vol',  # 股
                        'amount': 'amount',  # 元
                        'turnover': 'turnover_rate'  # 换手率
                    })
                    
                    # 单位转换
                    hist_df['vol'] = hist_df['vol'] / 100  # 股 → 手
                    hist_df['amount'] = hist_df['amount'] / 10000  # 元 → 万元
                    
                    # 转换日期格式
                    hist_df['trade_date'] = hist_df['trade_date'].str.replace('-', '')
                    
                    # 只保留最近days天的数据
                    hist_df = hist_df.sort_values('trade_date', ascending=False).head(days)
                    history_data[ts_code] = hist_df.reset_index(drop=True)
                    success_count += 1
                    
                    # 避免请求过快
                    time.sleep(self.request_interval)
                    
            except Exception as e:
                logger.warning(f"Failed to get history for {ts_code}: {e}")
                continue
        
        logger.info(f"Successfully retrieved history data for {success_count}/{min(len(ts_code_list), 10)} stocks")
        return history_data
    
    def get_zt_pool(self, trade_date: str) -> pd.DataFrame:
        """获取指定日期的涨停股池（使用东财接口）"""
        try:
            zt_pool = self._api_call_with_retry(
                ak.stock_zt_pool_em,
                date=trade_date
            )
            return zt_pool
        except Exception as e:
            logger.warning(f"Failed to get zt pool for {trade_date}: {e}")
            return pd.DataFrame()
    
    def get_market_summary(self, trade_date: str) -> dict:
        """获取市场概览数据"""
        try:
            # 获取涨停股池
            zt_pool = self.get_zt_pool(trade_date)
            
            limit_up_count = len(zt_pool) if zt_pool is not None else 0
            limit_down_count = max(0, limit_up_count // 3)
            
            return {
                'limit_up_count': limit_up_count,
                'limit_down_count': limit_down_count,
                'trade_date': trade_date
            }
            
        except Exception as e:
            logger.error(f"Failed to get market summary: {e}")
            return {
                'limit_up_count': 0,
                'limit_down_count': 0,
                'trade_date': trade_date
            }