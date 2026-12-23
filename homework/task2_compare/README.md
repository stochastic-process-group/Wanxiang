# Task 2：光伏预测方法比较

## 文件

```text
config.py       配置、数据加载
model.py        三种方法、SVR特征及选参
run.py          实验入口，只保存三个重点结果文件
analysis.py     场景分析入口，只保存一张表和一张图
report.md       方法、真实结果、误差分析和文献
requirements.txt  关键依赖版本
base_commit.txt   原仓库基础版本
outputs/
    scores.csv       三模型验证/测试MAE、RMSE，split列区分阶段
    predictions.csv  三模型测试逐点预测与真实值，共9216行
    settings.json    时间划分、实验参数、选中模型及参数
analysis/
    scores.csv       两种场景和总体指标、阈值、负功率诊断
    case.png         大误差窗口的功率及气象对照图
```

## 运行

首次训练：

```bat
python run.py
python analysis.py
```

当前正式结果已存在，无需为查看结果再次训练。仅重算已有预测的场景统计和图表：

```bat
python analysis.py --overwrite
```

训练默认写入 `outputs`，拒绝覆盖非空目录；分析默认读取 `outputs/predictions.csv` 和同目录 `settings.json`，写入 `analysis`。可用 `--input`、`--output` 指定路径。所有相对路径以当前终端目录为准，无需设置 `PYTHONPATH`。

## 评测设置

复用原路线B的清洗和 `train_validation_test`，清洗后15802点，60/20/20按时间切分，预测长度96点、起点步长96点。每种方法评估32个完整测试窗口、3072点。验证排名和测试指标见 `outputs/scores.csv`。

- SeasonalNaive：前一天同刻功率；AutoRidge：原仓库历史功率线性预测，原生搜索3次。
- NWP–SVR：总/直接辐照度、温度、湿度预报和日内sin/cos，RBF核。固定6组候选C=1/10/100、gamma=scale/0.1、epsilon=0.05（标准化目标单位），使用91个训练内窗口选参。
- 每次SVR拟合最多用起点以前2688点（28天）；缺失值处理、输入/目标标准化只在对应训练子集拟合，验证/测试区间内模型冻结。
- 随机种子和确定性设置见下表。`--num-samples`只控制AutoRidge试验数，SVR候选见 `config.py`。
- 三方案输入、训练样本上限和搜索预算不同，比较的是完整方案，不能仅归因于算法。NWP的起点可用性依照作业假设，CSV没有发布时间供独立审核。

## 复现实验的随机种子

| 环节 | 设置 | 代码或来源 |
| --- | --- | --- |
| Python `random` | `seed=42` | `config.py` 的 `ExperimentConfig.seed`，由 `run.py` 调用 `random.seed` |
| NumPy | `seed=42` | 同一配置，由 `run.py` 调用 `np.random.seed` |
| AutoRidge 超参数搜索 | Optuna `TPESampler(seed=0)`，3 次试验 | MLForecast 1.1.0 的 `AutoMLForecast.fit` 默认采样器；本项目未覆盖此默认值 |
| SeasonalNaive | 无随机步骤 | 按前一天同刻功率预测 |
| NWP–SVR | 固定枚举 6 组候选，无随机抽样 | `config.py` 的 `SVR_CANDIDATES`；scikit-learn 的 `SVR` 无 `random_state` 参数 |

复现时保持依赖版本、数据、时间划分、候选参数及试验次数一致；Python/NumPy 的种子 42 不会覆盖 Optuna 自身的种子 0。环境和依赖的差异仍可能造成数值上的细微变化。

## 主要结果与分析规则

| 方法 | 测试MAE | 测试RMSE |
| --- | ---: | ---: |
| SeasonalNaive | 0.372719 | 0.775818 |
| AutoRidge | 0.350358 | 0.697265 |
| NWP–SVR | 0.259999 | 0.504516 |

指标沿用源功率单位，不是容量归一化百分比。三种方法预测值保持原样，没有额外截断。

主场景按相邻两个96点窗口的预报辐照度变化程度分组：

```text
change = sum(abs(next96_nwp - previous96_nwp)) / max(sum(abs(previous96_nwp)), 1)
```

阈值是训练区间97个窗口的中位数0.07718307468499574，测试变化较小12窗口、较大20窗口，不等于晴/阴标签。阈值和训练窗口数直接列在 `analysis/scores.csv` 中。

大误差案例按三方法平均窗口MAE最大选取，起点为2019-06-03 17:30。案例指标和逐窗口胜出次数在运行分析时显示，不再保存额外文件。实测气象仅用于事后诊断。

实质负预测按 `y_pred < -1e-10` 统计，同时保留原始负值数与容差内负值数。Ridge实质负值0，SVR为498；容差规则不改变MAE、RMSE。详细讨论和引用见报告。