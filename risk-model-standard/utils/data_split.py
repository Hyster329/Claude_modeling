import pandas as pd
import numpy as np
import os
import json
import re

# 引入官方SDK
try:
    import anthropic
except ImportError:
    pass # 允许导入失败，下面会有降级处理

def get_split_strategy_from_llm(month_stats_df):
    """
    调用 LLM 分析月度数据分布，决定最佳切分点
    """
    try:
        # --- 配置 API (GLM-4.6 via BigModel) ---
        client = anthropic.Anthropic(
            api_key="172e6b8870994877a8c2ff19c2e2ec32.jnWVhmQltL79smHn",
            base_url="https://open.bigmodel.cn/api/anthropic"
        )
    except:
        print("⚠️ 未检测到 anthropic 库，降级使用默认切分规则。")
        return None

    # 构造数据摘要
    stats_json = month_stats_df.to_json(orient='records', force_ascii=False)
    
    prompt = f"""
    You are a Lead Data Scientist specializing in model validation strategies.
    
    TASK:
    Analyze the provided monthly data distribution to determine the best Time-Based Split strategy for Train/Validation/OOT (Out-of-Time).
    
    DATA (Month, Count, BadRate):
    {stats_json}
    
    OBJECTIVES:
    1. **OOT Set**: Should represent the most recent time period to test future generalization. Ideally 10%-20% of data, but avoid months with extreme anomalies if possible.
    2. **Validation Set**: Should be the period immediately preceding OOT. Ideally 15%-20% of data.
    3. **Train Set**: The remaining historical data.
    4. **Stability**: Ensure each set has sufficient sample size and non-zero bad cases.
    
    OUTPUT:
    Return a pure JSON object with the start months for Validation and OOT.
    Format:
    {{
        "val_start_month": "YYYY-MM",
        "oot_start_month": "YYYY-MM",
        "reason": "Brief explanation of why this split was chosen (e.g., skip last month due to low volume)."
    }}
    """
    
    print("🤖 [Agent] 正在分析数据时间分布，决策最佳切分点...")
    
    try:
        message = client.messages.create(
            model="GLM-4.6",
            max_tokens=1024,
            temperature=0.2,
            messages=[{"role": "user", "content": prompt}]
        )
        text = message.content[0].text
        
        # 提取JSON
        match = re.search(r"\{.*\}", text, re.DOTALL)
        if match:
            strategy = json.loads(match.group(0))
            print(f"   -> LLM 决策: OOT从 {strategy.get('oot_start_month')} 开始, Val从 {strategy.get('val_start_month')} 开始。")
            print(f"   -> 理由: {strategy.get('reason')}")
            return strategy
        else:
            print("⚠️ LLM 返回格式解析失败，使用默认规则。")
            return None
            
    except Exception as e:
        print(f"⚠️ API调用出错: {e}，使用默认规则。")
        return None

def data_split_by_time(df, target_col, month_col, output_dir):
    """
    步骤2：AI 智能数据集切分
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 确保月份列格式统一（字符串）
    df[month_col] = df[month_col].astype(str)
    months = sorted(df[month_col].unique())
    n_months = len(months)
    
    # --- 兜底逻辑：数据太少直接随机分 ---
    if n_months < 3:
        print("⚠️ 数据月份少于3个，无法进行时间切分，执行随机切分。")
        from sklearn.model_selection import train_test_split
        oot = df.sample(frac=0.1, random_state=42)
        remain = df.drop(oot.index)
        trn, val = train_test_split(remain, test_size=0.22, random_state=42)
        
        split_info_list = [
            {'数据集': 'Train', '月份范围': 'All', '样本量': len(trn), 'Y标比率(%)': round(trn[target_col].mean()*100, 2)},
            {'数据集': 'Val', '月份范围': 'All', '样本量': len(val), 'Y标比率(%)': round(val[target_col].mean()*100, 2)},
            {'数据集': 'OOT', '月份范围': 'All', '样本量': len(oot), 'Y标比率(%)': round(oot[target_col].mean()*100, 2)}
        ]
        
    else:
        # --- 正常逻辑：尝试 LLM 决策 ---
        
        # 1. 聚合统计供 LLM 分析
        month_stats = df.groupby(month_col).agg({
            target_col: ['count', 'mean']
        }).reset_index()
        month_stats.columns = ['month', 'count', 'bad_rate']
        month_stats['bad_rate'] = (month_stats['bad_rate'] * 100).round(2)
        
        # 2. 调用 LLM
        strategy = get_split_strategy_from_llm(month_stats)
        
        trn_months, val_months, oot_months = [], [], []
        
        # 3. 应用策略
        if strategy and strategy.get('oot_start_month') in months and strategy.get('val_start_month') in months:
            oot_start = strategy['oot_start_month']
            val_start = strategy['val_start_month']
            
            # 找到对应的索引位置
            try:
                oot_idx = months.index(oot_start)
                val_idx = months.index(val_start)
                
                if val_idx < oot_idx: # 确保顺序正确
                    trn_months = months[:val_idx]
                    val_months = months[val_idx:oot_idx]
                    oot_months = months[oot_idx:]
                else:
                    raise ValueError("Val start must be before OOT start")
            except Exception as e:
                print(f"⚠️ 策略应用失败 ({e})，回退默认规则。")
                strategy = None
        
        # 4. 回退默认规则 (后10% OOT, 再后20% Val)
        if not strategy or not trn_months:
            oot_start_idx = int(n_months * 0.9)
            if oot_start_idx == n_months: oot_start_idx -= 1
            
            remain_months = months[:oot_start_idx]
            val_start_idx = int(len(remain_months) * 0.8)
            
            trn_months = remain_months[:val_start_idx]
            val_months = remain_months[val_start_idx:]
            oot_months = months[oot_start_idx:]
            
            # 极少月份时的保护
            if not val_months and len(trn_months) > 1: val_months = [trn_months.pop()]

        # 5. 物理切分
        trn = df[df[month_col].isin(trn_months)].copy()
        val = df[df[month_col].isin(val_months)].copy()
        oot = df[df[month_col].isin(oot_months)].copy()
        
        # 6. 生成统计
        split_info_list = []
        for name, data, ms in [('Train', trn, trn_months), ('Val', val, val_months), ('OOT', oot, oot_months)]:
            split_info_list.append({
                '数据集': name,
                '月份范围': f"{min(ms)}~{max(ms)}" if ms else "None",
                '样本量': len(data),
                'Y标数量': data[target_col].sum(),
                'Y标比率(%)': round(data[target_col].mean() * 100, 2)
            })

    # 保存文件
    trn.to_csv(os.path.join(output_dir, 'trn_data.csv'), index=False, encoding='gbk')
    val.to_csv(os.path.join(output_dir, 'val_data.csv'), index=False, encoding='gbk')
    oot.to_csv(os.path.join(output_dir, 'oot_data.csv'), index=False, encoding='gbk')
    
    pd.DataFrame(split_info_list).to_csv(os.path.join(output_dir, 'data_split_info.csv'), index=False, encoding='gbk')
    
    return trn, val, oot, pd.DataFrame(split_info_list)