"""
报告生成模块 - 生成预测结果和跟踪文件（改造版）
"""
import pandas as pd
import os
import json
from datetime import datetime
import logging
import numpy as np

logger = logging.getLogger(__name__)

def generate_final_report(df: pd.DataFrame, output_dir: str, trade_date: str, 
                         collapse_triggered: bool = False,
                         offset: float = None, scale: float = None) -> str:
    """
    生成最终预测报告
    
    Args:
        df: 预测结果DataFrame
        output_dir: 输出目录
        trade_date: 交易日期 (YYYYMMDD)
        collapse_triggered: 是否触发塌缩校准
        offset: 当日offset值
        scale: 当日scale值
        
    Returns:
        str: 报告文件路径
    """
    try:
        # 添加board字段（简化：根据股票代码判断）
        def get_board(ts_code):
            if ts_code.startswith('688'):
                return '科创板'
            elif ts_code.startswith('300'):
                return '创业板'
            elif ts_code.startswith('002') or ts_code.startswith('003'):
                return '中小板'
            else:
                return '主板'
        
        df['board'] = df['ts_code'].apply(get_board)
        
        # 确保所有必要的列都存在
        required_columns = [
            'ts_code', 'symbol', 'name', 'pseudo_prob', 'rank_score', 'final_score',
            'float_mv', 'turnover_rate', 'close_strength', 'limit_up_cnt_20d',
            'smart_money_score', 'board', 'close', 'up_limit_next', 'amount'
        ]
        
        for col in required_columns:
            if col not in df.columns:
                df[col] = 0.0
        
        # 添加collapse_triggered列
        df['collapse_triggered'] = collapse_triggered
        
        report_df = df[required_columns + ['collapse_triggered']].copy()
        
        # 生成文件名
        filename = f"final_{trade_date}.csv"
        filepath = os.path.join(output_dir, filename)
        
        # 保存CSV，保留足够的小数位数
        report_df.to_csv(filepath, index=False, encoding='utf-8-sig', float_format='%.6f')
        
        logger.info(f"Final report saved to {filepath}")
        
        # 打印调试信息
        if 'rank_score' in df.columns and len(df) > 0:
            rank_scores = df['rank_score'].dropna()
            if len(rank_scores) > 0:
                logger.info(f"rank_score min/max: {rank_scores.min():.4f}/{rank_scores.max():.4f}")
        
        if 'pseudo_prob' in df.columns and len(df) > 0:
            pseudo_probs = df['pseudo_prob'].dropna()
            if len(pseudo_probs) > 0:
                logger.info(f"pseudo_prob min/max: {pseudo_probs.min():.4f}/{pseudo_probs.max():.4f}")
        
        # 打印Top5的关键指标
        top5_amount = df.head(5)['amount'].tolist() if len(df) >= 5 else df['amount'].tolist()
        top5_turnover = df.head(5)['turnover_rate'].tolist() if len(df) >= 5 else df['turnover_rate'].tolist()
        top5_mv = df.head(5)['float_mv'].tolist() if len(df) >= 5 else df['float_mv'].tolist()
        
        logger.info(f"Top5 amount(万元): {[round(x, 2) for x in top5_amount]}")
        logger.info(f"Top5 turnover(%): {[round(x, 2) for x in top5_turnover]}")
        logger.info(f"Top5 float_mv(亿元): {[round(x, 2) for x in top5_mv]}")
        
        return filepath
        
    except Exception as e:
        logger.error(f"Error generating final report: {e}")
        raise

def update_probability_tracking(df: pd.DataFrame, output_dir: str, trade_date: str,
                              collapse_triggered: bool = False):
    """
    更新概率跟踪文件
    
    Args:
        df: 预测结果DataFrame
        output_dir: 输出目录
        trade_date: 交易日期 (YYYYMMDD)
        collapse_triggered: 是否触发塌缩校准
    """
    try:
        tracking_file = os.path.join(output_dir, 'probability_tracking.csv')
        
        # 准备跟踪数据（注意：calibrated_prob暂时留空，因为没有历史标签校准）
        tracking_data = {
            'date': trade_date,
            'ts_code': df['ts_code'],
            'rank_score': df.get('rank_score', df.get('final_score', pd.Series([0.0]*len(df)))),
            'pseudo_prob': df.get('pseudo_prob', df.get('probability', pd.Series([0.0]*len(df)))),
            'calibrated_prob': '',  # 暂时空值，需要历史标签校准后才能填充
            'collapse_triggered': collapse_triggered,
            'reached': False,  # 默认未触及
            'closed': False    # 默认未收盘涨停
        }
        
        tracking_df = pd.DataFrame(tracking_data)
        
        # 如果文件存在，追加数据；否则创建新文件
        if os.path.exists(tracking_file):
            existing_df = pd.read_csv(tracking_file)
            combined_df = pd.concat([existing_df, tracking_df], ignore_index=True)
        else:
            combined_df = tracking_df
        
        # 保存跟踪文件
        combined_df.to_csv(tracking_file, index=False, encoding='utf-8-sig')
        
        logger.info(f"Probability tracking updated: {tracking_file}")
        
    except Exception as e:
        logger.error(f"Error updating probability tracking: {e}")
        raise

def write_heartbeat(output_dir: str, stats: dict = None):
    """
    写入heartbeat文件
    
    Args:
        output_dir: 输出目录
        stats: 统计信息字典
    """
    try:
        heartbeat_file = os.path.join(output_dir, 'heartbeat.json')
        
        # 构建heartbeat数据
        heartbeat_data = {
            'timestamp': datetime.now().isoformat(),
            'system_status': 'OK'
        }
        
        # 添加统计信息（确保JSON可序列化）
        if stats:
            for key, value in stats.items():
                if isinstance(value, (bool, np.bool_)):
                    heartbeat_data[key] = bool(value)
                elif isinstance(value, (int, float, str, list, dict)) or value is None:
                    heartbeat_data[key] = value
                else:
                    # 转换其他类型为字符串或基本类型
                    try:
                        heartbeat_data[key] = float(value) if np.isscalar(value) else str(value)
                    except (ValueError, TypeError):
                        heartbeat_data[key] = str(value)
        
        # 保存为JSON
        with open(heartbeat_file, 'w', encoding='utf-8') as f:
            json.dump(heartbeat_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Heartbeat written to {heartbeat_file}")
        
        # 同时输出关键统计到日志
        if stats:
            logger.info(f"N0={stats.get('N0', 'N/A')}, N1={stats.get('N1', 'N/A')}, "
                       f"N2={stats.get('N2', 'N/A')}, N3={stats.get('N3', 'N/A')}, "
                       f"N4={stats.get('N4', 'N/A')}")
            if 'offset' in stats and 'scale' in stats:
                logger.info(f"offset={stats['offset']:.2f}, scale={stats['scale']:.2f}")
            logger.info(f"collapse_triggered={stats.get('collapse_triggered', False)}")
            
    except Exception as e:
        logger.error(f"Error writing heartbeat: {e}")