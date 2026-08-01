import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve
import warnings
warnings.filterwarnings('ignore')

def cal_ks(y_true, y_pred):
    if len(y_true) == 0: return 0
    fpr, tpr, _ = roc_curve(y_true, y_pred)
    return round(max(tpr - fpr), 4)

def cal_auc(y_true, y_pred):
    if len(y_true) == 0: return 0
    try:
        return round(roc_auc_score(y_true, y_pred), 4)
    except:
        return 0.5

def cal_psi(expected, actual, bins=10):
    if len(expected) == 0 or len(actual) == 0: return 0
    try:
        _, bin_edges = pd.qcut(expected, q=bins, retbins=True, duplicates='drop')
    except:
        return 0
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    
    e_counts = pd.cut(expected, bins=bin_edges).value_counts().sort_index()
    a_counts = pd.cut(actual, bins=bin_edges).value_counts().sort_index()
    
    e_dist = (e_counts / len(expected)).replace(0, 0.0001)
    a_dist = (a_counts / len(actual)).replace(0, 0.0001)
    
    return round(((e_dist - a_dist) * np.log(e_dist / a_dist)).sum(), 4)

def cal_score_psi(train_scores, oot_df, month_col, bins=10):
    try:
        _, bin_edges = pd.qcut(train_scores, q=bins, retbins=True, duplicates='drop')
    except:
        return 999, pd.DataFrame()
        
    bin_edges[0] = -np.inf
    bin_edges[-1] = np.inf
    
    e_dist = (pd.cut(train_scores, bins=bin_edges).value_counts().sort_index() / len(train_scores)).replace(0, 0.0001)
    
    max_psi = 0
    psi_details = []
    
    for m in sorted(oot_df[month_col].unique()):
        monthly_scores = oot_df[oot_df[month_col]==m]['pred_score']
        if len(monthly_scores) < 10: continue
        
        a_dist = (pd.cut(monthly_scores, bins=bin_edges).value_counts().sort_index() / len(monthly_scores)).replace(0, 0.0001)
        psi_val = round(((e_dist - a_dist) * np.log(e_dist / a_dist)).sum(), 4)
        
        max_psi = max(max_psi, psi_val)
        psi_details.append({'月份': m, 'PSI': psi_val})
        
    return round(max_psi, 4), pd.DataFrame(psi_details)

def cal_lift(y_true, y_pred, bins=10):
    if len(y_true) == 0: return pd.DataFrame(), False
    df = pd.DataFrame({'y_true': y_true, 'y_pred': y_pred})
    try:
        df['bin'] = pd.qcut(df['y_pred'], bins, labels=False, duplicates='drop')
    except:
        return pd.DataFrame(), False
        
    actual_bins = df['bin'].nunique()
    if actual_bins < 2: return pd.DataFrame(), False
    
    df['bin'] = actual_bins - 1 - df['bin']
    bin_stats = df.groupby('bin')['y_true'].agg(['count', 'sum'])
    bin_stats['bad_rate'] = bin_stats['sum'] / bin_stats['count']
    bin_stats['lift'] = (bin_stats['bad_rate'] / (df['y_true'].mean() + 1e-9)).round(4)
    
    lift_vals = bin_stats['lift'].tolist()
    is_monotonic = True
    violators = 0
    for i in range(len(lift_vals)-1):
        if lift_vals[i] < lift_vals[i+1] - 0.05:
            violators += 1
    if violators > 1: is_monotonic = False
        
    return bin_stats[['lift']], is_monotonic

def cal_iv(df, feature, target):
    temp_df = df[[feature, target]].copy().fillna(-999)
    try:
        temp_df['bin'] = pd.qcut(temp_df[feature], 10, duplicates='drop')
    except:
        try:
            temp_df['bin'] = pd.cut(temp_df[feature], 10, duplicates='drop')
        except:
            return 0
            
    g = temp_df.groupby('bin')[target].agg(['count', 'sum'])
    g['bad'] = g['sum']
    g['good'] = g['count'] - g['bad']
    g['bad_rate'] = (g['bad'] / (g['bad'].sum() + 1e-9))
    g['good_rate'] = (g['good'] / (g['good'].sum() + 1e-9))
    g['iv'] = (g['good_rate'] - g['bad_rate']) * np.log((g['good_rate'] + 1e-9) / (g['bad_rate'] + 1e-9))
    return round(g['iv'].sum(), 4)

def cal_corr(df, features, target_col, threshold=0.85):
    valid_feats = [f for f in features if f in df.columns]
    if not valid_feats: return []
    corr = df[valid_feats].corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    
    to_drop = []
    iv_dict = {f: cal_iv(df, f, target_col) for f in valid_feats}
    
    for col in upper.columns:
        for row in upper.index[upper[col] > threshold]:
            to_drop.append(col if iv_dict.get(col,0) < iv_dict.get(row,0) else row)
    return list(set(to_drop))