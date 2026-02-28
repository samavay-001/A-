"""
阶段A：全市场快照筛选器
使用东财接口一次性获取全市场实时行情，进行硬过滤
"""
import pandas as pd
import numpy as np
import logging
import akshare as ak
from typing import List, Dict, Optional

logger = logging.getLogger(__name__)

class PhaseASnapshotFilter:
    """阶段A快照筛选器"""
    
    def __init__(self):
        self.hard_filters = {
            'min_amount': 2e8,      # 成交额 >= 2亿 (元)
            'min_turnover': 1.0,    # 换手率 >= 1.0%
            'max_float_mv': 2e11,   # 流通市值 <= 2000亿 (元)
            'min_price': 0.01       # 最新价 > 0
        }
        
        self.strong_pattern_filters = {
            'min_close_strength': 0.75,
            'min_body_strength': 0.20,
            'max_upper_shadow': 0.40
        }
        
        self.momentum_filters = {
            'min_volume_ratio': 1.5,
            'min_change_pct_main': 4.0,    # 主板
            'min_change_pct_growth': 6.0,  # 创业板/科创板
            'min_5min_change': 0.0,
            'min_rise_speed': 0.0
        }
    
    def get_full_market_snapshot(self) -> pd.DataFrame:
        """
        获取全市场实时行情快照
        使用东财接口一次性获取所有A股数据
        """
        try:
            logger.info("📡 获取全市场实时行情快照...")
            df = ak.stock_zh_a_spot_em()
            logger.info(f"✅ 成功获取 {len(df)} 只股票的实时行情")
            return df
            
        except Exception as e:
            logger.error(f"❌ 获取全市场快照失败: {e}")
            raise
    
    def apply_hard_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        应用硬过滤条件
        """
        logger.info("🔧 应用硬过滤条件...")
        
        # 基础数据检查
        df = df.dropna(subset=['最新价', '最高', '最低', '今开', '成交额', '换手率', '流通市值'])
        
        # ST股票剔除
        st_mask = ~df['名称'].str.contains('ST', na=False)
        df = df[st_mask].copy()
        logger.info(f"🗑️  剔除ST股票后: {len(df)} 只")
        
        # 成交额过滤 (单位: 元)
        amount_mask = df['成交额'] >= self.hard_filters['min_amount']
        df = df[amount_mask].copy()
        logger.info(f"💰 成交额≥2亿后: {len(df)} 只")
        
        # 换手率过滤 (单位: %)
        turnover_mask = df['换手率'] >= self.hard_filters['min_turnover']
        df = df[turnover_mask].copy()
        logger.info(f"🔄 换手率≥1%后: {len(df)} 只")
        
        # 流通市值过滤 (单位: 元)
        float_mv_mask = df['流通市值'] <= self.hard_filters['max_float_mv']
        df = df[float_mv_mask].copy()
        logger.info(f"📊 流通市值≤2000亿后: {len(df)} 只")
        
        # 价格过滤
        price_mask = df['最新价'] > self.hard_filters['min_price']
        df = df[price_mask].copy()
        logger.info(f"📈 价格>0后: {len(df)} 只")
        
        return df
    
    def calculate_technical_patterns(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        计算技术形态指标
        """
        df = df.copy()
        
        # 计算价格范围
        df['range'] = df['最高'] - df['最低']
        eps = 1e-8
        
        # 收盘强度: (latest - low) / max(range, eps)
        df['close_strength'] = (df['最新价'] - df['最低']) / np.maximum(df['range'], eps)
        
        # 实体强度: (latest - open) / max(range, eps)
        df['body_strength'] = (df['最新价'] - df['今开']) / np.maximum(df['range'], eps)
        
        # 上影线比例: (high - max(open, latest)) / max(range, eps)
        df['upper_shadow'] = (df['最高'] - np.maximum(df['今开'], df['最新价'])) / np.maximum(df['range'], eps)
        
        return df
    
    def apply_strong_pattern_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        应用强势形态过滤
        """
        logger.info("🎯 应用强势形态过滤...")
        
        df = self.calculate_technical_patterns(df)
        
        # 收盘强度 >= 0.75
        close_strength_mask = df['close_strength'] >= self.strong_pattern_filters['min_close_strength']
        
        # 实体强度 >= 0.20 (阴线可降权或剔除)
        body_strength_mask = df['body_strength'] >= self.strong_pattern_filters['min_body_strength']
        
        # 上影线比例 <= 0.40
        upper_shadow_mask = df['upper_shadow'] <= self.strong_pattern_filters['max_upper_shadow']
        
        strong_pattern_df = df[close_strength_mask & body_strength_mask & upper_shadow_mask].copy()
        logger.info(f"💪 强势形态过滤后: {len(strong_pattern_df)} 只")
        
        return strong_pattern_df
    
    def apply_momentum_filters(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        应用资金/情绪过滤
        """
        logger.info("⚡ 应用资金/情绪过滤...")
        
        # 量比 >= 1.5
        volume_ratio_mask = df['量比'] >= self.momentum_filters['min_volume_ratio']
        
        # 涨跌幅过滤 (区分主板和创业板/科创板)
        def get_min_change_pct(code):
            if code.startswith(('30', '68')):
                return self.momentum_filters['min_change_pct_growth']
            else:
                return self.momentum_filters['min_change_pct_main']
        
        df['min_change_pct'] = df['代码'].apply(get_min_change_pct)
        change_pct_mask = df['涨跌幅'] >= df['min_change_pct']
        
        # 5分钟涨跌 >= 0
        min5_change_mask = df['5分钟涨跌'] >= self.momentum_filters['min_5min_change']
        
        # 涨速 > 0
        rise_speed_mask = df['涨速'] > self.momentum_filters['min_rise_speed']
        
        momentum_df = df[volume_ratio_mask & change_pct_mask & min5_change_mask & rise_speed_mask].copy()
        logger.info(f"🚀 资金/情绪过滤后: {len(momentum_df)} 只")
        
        return momentum_df
    
    def check_touch_limit_board(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        检查接近涨停/触板的特殊通道
        """
        logger.info("🎯 检查接近涨停/触板特殊通道...")
        
        # 计算涨停价 (简化版，实际需要考虑ST、新股等特殊情况)
        def calculate_limit_up_price(row):
            code = row['代码']
            last_close = row['昨收']
            
            if pd.isna(last_close) or last_close <= 0:
                return np.nan
                
            # 主板: ±10%, ST: ±5%, 科创板/创业板: ±20%
            if 'ST' in row['名称']:
                limit_pct = 0.05
            elif code.startswith(('30', '68')):
                limit_pct = 0.20
            else:
                limit_pct = 0.10
                
            return last_close * (1 + limit_pct)
        
        df['limit_up_price'] = df.apply(calculate_limit_up_price, axis=1)
        df['touch_limit'] = False
        
        # 检查是否接近涨停 (>= 98% 涨停价)
        valid_limit_mask = ~pd.isna(df['limit_up_price'])
        close_to_limit_mask = valid_limit_mask & (df['最新价'] >= 0.98 * df['limit_up_price'])
        df.loc[close_to_limit_mask, 'touch_limit'] = True
        
        # 筛选触板股票 (需要满足最低流动性要求)
        touch_limit_candidates = df[
            df['touch_limit'] & 
            (df['成交额'] >= self.hard_filters['min_amount']) & 
            (df['换手率'] >= self.hard_filters['min_turnover'])
        ].copy()
        
        logger.info(f"🔥 触板候选股: {len(touch_limit_candidates)} 只")
        
        return touch_limit_candidates
    
    def run_phase_a_filtering(self) -> Dict[str, pd.DataFrame]:
        """
        执行完整的阶段A筛选
        返回: {'strong_pattern': DataFrame, 'momentum': DataFrame, 'touch_limit': DataFrame}
        """
        logger.info("🚀 开始阶段A全市场快照筛选...")
        
        # 获取全市场快照
        full_snapshot = self.get_full_market_snapshot()
        
        # 应用硬过滤
        hard_filtered = self.apply_hard_filters(full_snapshot)
        
        # 分别应用不同策略的过滤
        strong_pattern_candidates = self.apply_strong_pattern_filters(hard_filtered)
        momentum_candidates = self.apply_momentum_filters(hard_filtered)
        touch_limit_candidates = self.check_touch_limit_board(hard_filtered)
        
        # 合并所有候选股 (去重)
        all_candidates = pd.concat([
            strong_pattern_candidates,
            momentum_candidates, 
            touch_limit_candidates
        ]).drop_duplicates().reset_index(drop=True)
        
        logger.info(f"📋 阶段A最终候选池: {len(all_candidates)} 只股票")
        
        return {
            'all_candidates': all_candidates,
            'strong_pattern': strong_pattern_candidates,
            'momentum': momentum_candidates,
            'touch_limit': touch_limit_candidates
        }