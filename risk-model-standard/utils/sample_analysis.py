import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

plt.rcParams['font.sans-serif'] = ['SimHei']  # 解决中文显示
plt.rcParams['axes.unicode_minus'] = False

def sample_month_analysis(data_path, target_col, month_col, output_dir):
    """
    步骤1：按月份分析样本量级、Y标量级及比率
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. 读取数据
    try:
        if data_path.endswith('.xlsx'):
            df = pd.read_excel(data_path, engine='openpyxl')
        elif data_path.endswith('.csv'):
            try:
                df = pd.read_csv(data_path, encoding='gbk')
            except:
                df = pd.read_csv(data_path, encoding='utf-8')
        elif data_path.endswith('.parquet'):
            df = pd.read_parquet(data_path)
        else:
            raise ValueError("仅支持xlsx/csv/parquet格式！")
    except Exception as e:
        raise Exception(f"数据读取失败：{str(e)}")
    
    # 确保月份列是字符串
    df[month_col] = df[month_col].astype(str)
    
    # 2. 统计
    month_stats = df.groupby(month_col).agg({
        target_col: ['count', 'sum']
    }).reset_index()
    month_stats.columns = [month_col, '样本总量', 'Y标数量']
    month_stats['Y标比率(%)'] = (month_stats['Y标数量'] / month_stats['样本总量'] * 100).round(2)
    
    # 3. 保存
    month_stats.to_csv(os.path.join(output_dir, 'sample_month_analysis.csv'), index=False, encoding='gbk')
    
    # 4. 绘图
    fig, ax1 = plt.subplots(figsize=(12, 6))
    ax1.bar(month_stats[month_col], month_stats['样本总量'], color='lightblue', label='样本总量')
    ax1.set_xlabel('月份', fontsize=12)
    ax1.set_ylabel('样本总量', color='blue', fontsize=12)
    plt.xticks(rotation=45)
    
    ax2 = ax1.twinx()
    ax2.plot(month_stats[month_col], month_stats['Y标比率(%)'], color='red', marker='o', label='Y标比率')
    ax2.set_ylabel('Y标比率(%)', color='red', fontsize=12)
    
    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax2.legend(lines + lines2, labels + labels2, loc='upper left')
    
    plt.title('月度样本总量与Y标比率分布', fontsize=14)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'sample_month_plot.png'), dpi=300)
    plt.close()
    
    return df, month_stats