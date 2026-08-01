name: 风控模型自动化建模
description: AI-Native 风控建模流程。特色：全流程 Agent 化 —— 调用大模型智能决策数据切分、基于业务语义进行特征衍生、以及通过多维度的特征稳定性(PSI)与有效性(IV)推理完成指标筛选，最终构建稳健的金融风控模型。触发关键词：模型、建立、风控建模、机器学习、反欺诈模型、信贷评分卡、特征筛选、模型调优。
allowed-tools: Read, Write, Run, Terminal, ListDir，risk-model-standard
parameters:
  - name: data_path
    type: string
    required: true
    description: 数据路径(支持 csv/xlsx/parquet)
  - name: target_col
    type: string
    required: true
    description: Y标签列名(0/1)
  - name: month_col
    type: string
    required: true
    description: 时间列名(用于时序分析和切分)
  - name: output_dir
    type: string
    default: ./risk_model_output
    description: 输出目录
  - name: model_type
    type: string
    default: xgboost
    description: 模型类型(xgboost/lightgbm/lr)

---
## 执行流程

### 1. 样本分析
运行 `sample_analysis.py`。
- 数据清洗：自动识别非数值类型字段，处理 -999, -999999999, null 等特定异常填充值。
- 输出：月度样本分布、Bad Rate 趋势图及数据质量初步评估报告。

### 2. 数据切分 (AI 决策)
运行 `data_split.py`。
- **机制**：统计月度样本量与 Bad Rate 分布，将统计摘要发送给大模型。
- **决策**：大模型根据样本稳定性、季节性、Bad Rate 波动情况，智能推断最佳的 Train/Val/OOT 时间切分点（拒绝死板的固定比例），确保 OOT 验证的有效性。
- **输出**：Trn/Val/OOT 数据集及切分理由。

### 3. 多阶段特征筛选（核心逻辑）
运行 `feature_filter.py`。
- **常规筛选**：执行 PSI、IV、相关性、缺失率等统计筛选。
- **LLM 业务衍生**：若初筛后有效特征不足 20 个，触发 `feature_gen.py`。
  - **机制**：将特征名列表发给 LLM，LLM 基于金融风控语义（如“余额/额度=利用率”、“金额/次数=客单价”）编写 Pandas 代码。
  - **优势**：生成具有实际业务含义的特征，而非盲目的数学组合。
- **二次筛选**：新衍生的特征同样需通过 PSI/IV 严格校验。

### 4. 模型训练（LLM Agent 调参）
运行 `model_tune.py`。
- **机制**：构建 Agent Loop，不使用 Optuna。每一轮训练后，将实验历史（包含 KS、KS Diff、Lift 单调性、PSI）发给 LLM，让其推理“下一步如何调整参数”。
- **验收标准（严格）**：
  1. **Lift 曲线必须单调** (Hard Constraint)
  2. **Trn/OOT KS ≥ 0.35**
  3. **|Trn KS - OOT KS| ≤ 0.03** (防止过拟合)
  4. **模型分逐月 PSI ≤ 0.12** (稳定性)
- **输出**：最终模型文件、特征重要性、调参日志。

### 5. 报告生成
渲染 Markdown 最终报告，展示核心指标与 AI 决策过程。