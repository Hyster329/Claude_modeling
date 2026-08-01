import pandas as pd
import numpy as np
import os
from .metric_calc import cal_psi, cal_iv, cal_corr
from .feature_gen import auto_feature_derivation

def _single_pass_filter(trn, oot, candidate_features, target_col, month_col, log_prefix=""):
    """执行单次筛选"""
    filter_log = []
    current_cols = candidate_features
    
    # 1. 数值型
    numeric_cols = trn[current_cols].select_dtypes(include=[np.number]).columns.tolist()
    drop_non = list(set(current_cols) - set(numeric_cols))
    if drop_non:
        filter_log.append({'筛选步骤': f'{log_prefix}非数值型', '特征数量': len(numeric_cols), '剔除特征': str(len(drop_non))})
    current_cols = numeric_cols
    
    # 2. 缺失/单值
    drop_s2 = []
    for col in current_cols:
        if trn[col].nunique() <= 1 or trn[col].value_counts(normalize=True).iloc[0] > 0.95 or trn[col].isnull().mean() > 0.85:
            drop_s2.append(col)
    current_cols = [c for c in current_cols if c not in drop_s2]
    filter_log.append({'筛选步骤': f'{log_prefix}高单值/缺失', '特征数量': len(current_cols), '剔除特征': str(len(drop_s2))})
    
    # 3. 逐月PSI
    drop_s3 = []
    months = sorted(trn[month_col].unique())
    for col in current_cols:
        max_psi = 0
        for i in range(len(months)-1):
            m1 = trn[trn[month_col]==months[i]][col].fillna(-999)
            m2 = trn[trn[month_col]==months[i+1]][col].fillna(-999)
            if len(m1) > 10 and len(m2) > 10:
                max_psi = max(max_psi, cal_psi(m1, m2))
        if max_psi > 0.1: drop_s3.append(col)
    current_cols = [c for c in current_cols if c not in drop_s3]
    filter_log.append({'筛选步骤': f'{log_prefix}逐月PSI>0.1', '特征数量': len(current_cols), '剔除特征': str(len(drop_s3))})

    # 4. OOT PSI
    drop_s4 = []
    for col in current_cols:
        if cal_psi(trn[col].fillna(-999), oot[col].fillna(-999)) > 0.1: drop_s4.append(col)
    current_cols = [c for c in current_cols if c not in drop_s4]
    filter_log.append({'筛选步骤': f'{log_prefix}OOT PSI>0.1', '特征数量': len(current_cols), '剔除特征': str(len(drop_s4))})
    
    # 5. 相关性
    drop_s5 = cal_corr(trn, current_cols, target_col, threshold=0.85)
    current_cols = [c for c in current_cols if c not in drop_s5]
    filter_log.append({'筛选步骤': f'{log_prefix}高相关性', '特征数量': len(current_cols), '剔除特征': str(len(drop_s5))})
    
    # 6. IV
    drop_s6 = [col for col in current_cols if cal_iv(trn, col, target_col) < 0.02]
    current_cols = [c for c in current_cols if c not in drop_s6]
    filter_log.append({'筛选步骤': f'{log_prefix}IV<0.02', '特征数量': len(current_cols), '剔除特征': str(len(drop_s6))})
    
    return current_cols, filter_log

def feature_filter(trn, val, oot, target_col, month_col, output_dir):
    """特征筛选主流程"""
    os.makedirs(output_dir, exist_ok=True)
    all_logs = []
    
    initial_cols = [c for c in trn.columns if c not in [target_col, month_col]]
    all_logs.append({'筛选步骤': '原始特征池', '特征数量': len(initial_cols), '剔除特征': '-'})
    
    # 第一轮筛选
    print("执行第一轮特征筛选...")
    final_cols, logs = _single_pass_filter(trn, oot, initial_cols, target_col, month_col, "[R1] ")
    all_logs.extend(logs)
    
    # 判断是否触发 LLM 衍生
    if len(final_cols) < 20:
        # 触发衍生 (inplace 修改数据集)
        trn, val, oot, derived_cols = auto_feature_derivation(trn, val, oot, final_cols, output_dir)
        
        # 第二轮筛选 (仅筛选衍生特征)
        if derived_cols:
            print("执行衍生特征筛选...")
            kept_derived, logs_r2 = _single_pass_filter(trn, oot, derived_cols, target_col, month_col, "[衍生] ")
            all_logs.extend(logs_r2)
            
            # 合并并再次去重
            final_cols = list(set(final_cols + kept_derived))
            drop_corr = cal_corr(trn, final_cols, target_col, 0.95)
            final_cols = [c for c in final_cols if c not in drop_corr]
            
            all_logs.append({'筛选步骤': '最终汇总去重', '特征数量': len(final_cols), '剔除特征': str(len(drop_corr))})

    # 保存
    pd.DataFrame(all_logs).to_csv(os.path.join(output_dir, 'feature_filter_log.csv'), index=False, encoding='gbk')
    pd.DataFrame({'入模特征': final_cols}).to_csv(os.path.join(output_dir, 'final_features.csv'), index=False, encoding='gbk')
    
    return final_cols, pd.DataFrame(all_logs)