import pandas as pd
import numpy as np
import joblib
import os
import json
import re
import random
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression
from .metric_calc import cal_ks, cal_auc, cal_lift, cal_score_psi

# 引入官方SDK
try:
    import anthropic
except ImportError:
    raise ImportError("请先安装依赖: pip install anthropic")

def parse_json_from_response(text):
    """从LLM返回的文本中提取JSON"""
    try:
        # 尝试直接解析
        return json.loads(text)
    except:
        # 尝试提取 ```json ... ``` 代码块
        match = re.search(r"```json(.*?)```", text, re.DOTALL)
        if match:
            return json.loads(match.group(1).strip())
        # 尝试提取 { ... }
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            return json.loads(match.group(0).strip())
    return None

class LLMTuner:
    """
    LLM驱动的超参数优化器 (Real Agent Loop)
    """
    def __init__(self, model_type, output_dir):
        self.model_type = model_type
        self.output_dir = output_dir
        self.history = [] 
        
        # --- 配置 API (GLM-4.6 via BigModel) ---
        self.client = anthropic.Anthropic(
            api_key="172e6b8870994877a8c2ff19c2e2ec32.jnWVhmQltL79smHn",
            base_url="https://open.bigmodel.cn/api/anthropic"
        )

    def get_initial_params(self):
        """返回初始参数"""
        if self.model_type == 'xgboost':
            return {
                "max_depth": 3, "learning_rate": 0.1, "n_estimators": 200, 
                "subsample": 0.8, "colsample_bytree": 0.8, "eval_metric": "auc", 
                "random_state": 42, "n_jobs": -1
            }
        elif self.model_type == 'lightgbm':
            return {
                "num_leaves": 31, "learning_rate": 0.1, "min_child_samples": 20,
                "subsample": 0.8, "colsample_bytree": 0.8, "verbose": -1,
                "random_state": 42, "n_jobs": -1
            }
        return {"C": 1.0, "penalty": "l2", "solver": "lbfgs", "max_iter": 1000}

    def call_llm_for_next_params(self):
        """
        调用真实LLM分析历史并生成参数
        """
        # 构造精简的历史记录
        history_str = json.dumps([{
            'trial': h['trial'],
            'params': {k: v for k, v in h['params'].items() if k not in ['n_jobs', 'random_state', 'verbose', 'eval_metric']},
            'metrics': {
                'trn_ks': h['metrics']['trn_ks'],
                'oot_ks': h['metrics']['oot_ks'],
                'ks_diff': h['metrics']['ks_diff'],
                'lift_mono': h['metrics']['oot_lift_monotonic'] # 告诉LLM Lift是否单调
            }
        } for h in self.history], indent=2)

        prompt = f"""
        You are an expert AutoML Agent optimizing a {self.model_type} binary classification model for credit risk.
        
        GOALS:
        1. **Strict Constraint**: Lift Curve MUST be Monotonic (lift_mono=True). If False, increase regularization.
        2. Maximize OOT KS (Target: >=0.35).
        3. Minimize Overfitting: |Train KS - OOT KS| must be <= 0.03.
        4. Stability: Score PSI <= 0.12.
        
        HISTORY (JSON):
        {history_str}
        
        INSTRUCTIONS:
        - Analyze the history. 
        - If `lift_mono` is False, the model is likely unstable or learning noise -> Try reducing depth or increasing min_child_samples.
        - If overfitting (Train >> OOT), increase regularization.
        - Suggest the NEXT set of hyperparameters.
        - Return ONLY a valid JSON object.
        
        JSON FORMAT EXAMPLE:
        {{
            "learning_rate": 0.05,
            "max_depth": 3,
            "n_estimators": 300,
            "subsample": 0.8
        }}
        """
        
        print(f"🤖 [Agent] 正在调用 GLM-4.6 思考第 {len(self.history)+1} 组参数...")
        
        try:
            message = self.client.messages.create(
                model="GLM-4.6",
                max_tokens=1024,
                temperature=0.5,
                messages=[{"role": "user", "content": prompt}]
            )
            
            response_text = message.content[0].text
            new_params = parse_json_from_response(response_text)
            
            if not new_params:
                print("⚠️ LLM 返回格式错误，使用随机微调策略。")
                return self._fallback_strategy()
                
            base_defaults = self.get_initial_params()
            for k, v in base_defaults.items():
                if k not in new_params:
                    new_params[k] = v
            
            print(f"   -> LLM 建议参数: {new_params}")
            return new_params
            
        except Exception as e:
            print(f"⚠️ API 调用失败: {e}，切换回本地策略。")
            return self._fallback_strategy()

    def _fallback_strategy(self):
        """API失败时的兜底策略"""
        last_run = self.history[-1]
        last_params = last_run['params'].copy()
        if 'learning_rate' in last_params:
            last_params['learning_rate'] = round(last_params['learning_rate'] * random.uniform(0.8, 1.2), 3)
        return last_params

def model_tune_and_adjust(trn, val, oot, features, target_col, month_col, model_type, output_dir):
    """LLM Agent 调参主流程"""
    os.makedirs(output_dir, exist_ok=True)
    
    # 填补
    X_trn = trn[features].fillna(-999)
    y_trn = trn[target_col]
    X_oot = oot[features].fillna(-999)
    y_oot = oot[target_col]
    
    tuner = LLMTuner(model_type, output_dir)
    best_run = None
    best_score = -999
    
    # Agent 迭代循环
    MAX_TRIALS = 3 
    
    for trial in range(MAX_TRIALS):
        if trial == 0:
            params = tuner.get_initial_params()
        else:
            params = tuner.call_llm_for_next_params()
            
        # 训练
        if model_type == 'xgboost':
            model = XGBClassifier(**params)
        elif model_type == 'lightgbm':
            model = LGBMClassifier(**params)
        else:
            model = LogisticRegression(**params)
            
        model.fit(X_trn, y_trn)
        
        # 评估预测
        p_trn = model.predict_proba(X_trn)[:, 1]
        p_oot = model.predict_proba(X_oot)[:, 1]
        
        # 1. 计算 KS
        trn_ks = cal_ks(y_trn, p_trn)
        oot_ks = cal_ks(y_oot, p_oot)
        
        # 2. 计算 PSI
        oot_scored = oot.copy()
        oot_scored['pred_score'] = p_oot
        max_psi, psi_details = cal_score_psi(p_trn, oot_scored, month_col)
        
        # 3. 计算 Lift (新增)
        lift_trn, mono_trn = cal_lift(y_trn, p_trn)
        lift_oot, mono_oot = cal_lift(y_oot, p_oot)
        
        metrics = {
            'trn_ks': trn_ks,
            'oot_ks': oot_ks,
            'trn_auc': cal_auc(y_trn, p_trn),
            'oot_auc': cal_auc(y_oot, p_oot),
            'ks_diff': round(abs(trn_ks - oot_ks), 4),
            'max_psi': max_psi,
            'trn_lift_monotonic': mono_trn, # 记录单调性
            'oot_lift_monotonic': mono_oot
        }
        
        tuner.history.append({'trial': trial, 'params': params, 'metrics': metrics})
        print(f"Trial {trial}: KS(Trn={metrics['trn_ks']}, OOT={metrics['oot_ks']}), LiftMono={mono_oot}, Diff={metrics['ks_diff']}")
        
        # 评分逻辑 (必须 Lift 单调才算通过)
        accept = (metrics['trn_ks']>=0.35) and (metrics['oot_ks']>=0.35) and \
                 (metrics['ks_diff']<=0.03) and (metrics['max_psi']<=0.12) and \
                 metrics['trn_lift_monotonic'] and metrics['oot_lift_monotonic']
        
        score = metrics['oot_ks'] - (metrics['ks_diff'] * 2) 
        if not metrics['oot_lift_monotonic']:
            score -= 0.5 # 严重惩罚 Lift 不单调
        if accept: score += 1
        
        if score > best_score:
            best_score = score
            best_run = {'model': model, 'params': params, 'metrics': metrics, 'psi_details': psi_details, 'lift_trn': lift_trn, 'lift_oot': lift_oot}
            
    # 保存结果
    if best_run is None:
        # 兜底：如果一次都没跑成功（极小概率），取最后一次
        best_run = {'model': model, 'params': params, 'metrics': metrics, 'psi_details': psi_details, 'lift_trn': lift_trn, 'lift_oot': lift_oot}

    final_model = best_run['model']
    joblib.dump(final_model, os.path.join(output_dir, 'risk_model_final.pkl'))
    
    # 保存 CSV 结果
    best_run['psi_details'].to_csv(os.path.join(output_dir, 'score_psi_details.csv'), index=False, encoding='gbk')
    
    lift_merge = pd.merge(best_run['lift_trn'], best_run['lift_oot'], left_index=True, right_index=True, suffixes=('_Trn', '_OOT'))
    lift_merge.to_csv(os.path.join(output_dir, 'lift_10bin.csv'), encoding='gbk')
    
    # 保存日志
    pd.DataFrame(tuner.history).to_json(os.path.join(output_dir, 'tune_history.json'), indent=2)
    pd.DataFrame([{
        '最终参数': str(best_run['params']),
        'Trn_KS': best_run['metrics']['trn_ks'],
        'OOT_KS': best_run['metrics']['oot_ks'],
        'Lift单调': best_run['metrics']['oot_lift_monotonic'],
        'Accept': best_score > 0
    }]).to_csv(os.path.join(output_dir, 'model_tune_log.csv'), index=False, encoding='gbk')

    return final_model, features, pd.DataFrame(tuner.history), best_run['metrics']