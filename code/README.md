# 机器学习课程项目代码包

## 项目任务概述

本项目使用 UCI `Individual household electric power consumption` 数据集，构建家庭日电力消耗多步预测模型。项目包含分钟级到日级预处理、严格时间切分、90 天历史窗口构造、三类模型训练、正式 test 评估与结果汇总。

## 两项任务

- `90 -> 90`：过去 90 天预测未来 90 天。
- `90 -> 365`：过去 90 天预测未来 365 天。

## 三种模型

- `lstm_direct`
- `transformer_direct`
- `decomp_tcn_transformer_direct`

## 数据来源与目录说明

- 原始数据压缩包：`data/raw/individual+household+electric+power+consumption.zip`
- 已处理日级与窗口数据：`data/processed/`
- 模型配置：`configs/`
- 核心代码：`src/`
- 正式结果汇总与图：`results/`

## 目录结构

```text
machine_learning_course_code/
├─ README.md
├─ requirements.txt
├─ environment_info.txt
├─ CODE_PACKAGE_MANIFEST.md
├─ SHA256SUMS.txt
├─ .gitignore
├─ data/
├─ configs/
├─ src/
└─ results/
```

## 环境安装方式

建议使用与正式实验一致的 `tian` conda 环境。最小依赖见 `requirements.txt`。

```bash
conda activate tian
pip install -r requirements.txt
```

正式训练与正式 test 评估只允许单卡：

```bash
export CUDA_VISIBLE_DEVICES=0
```

## 从原始 ZIP 开始的预处理命令

```bash
python src/prepare_daily_data.py
python src/prepare_modeling_data.py
```

## 构建窗口命令

```bash
python src/build_forecast_windows.py
```

## 单模型训练命令

```bash
CUDA_VISIBLE_DEVICES=0 python src/train_lstm.py --config configs/lstm_h90.json --output-dir outputs/run_lstm_h90_seed2026
CUDA_VISIBLE_DEVICES=0 python src/train_transformer.py --config configs/transformer_h90.json --output-dir outputs/run_transformer_h90_seed2026
CUDA_VISIBLE_DEVICES=0 python src/train_proposed.py --config configs/proposed_h90.json --output-dir outputs/run_proposed_h90_seed2026
```

## 五个随机种子的正式实验命令

```bash
CUDA_VISIBLE_DEVICES=0 python src/formal_experiment_launcher.py --phase train-val --confirm-formal-train
```

## test 与汇总命令

```bash
CUDA_VISIBLE_DEVICES=0 python src/formal_test_evaluation.py --confirm-formal-test
python src/summarize_formal_results.py --input-root outputs/formal --output-dir outputs/formal/summary
```

## 正式结果表

| Model | Forecast horizon | Test MSE mean ± sample std | Test MAE mean ± sample std | Parameter count |
| --- | ---: | --- | --- | ---: |
| Decomp-TCN-Transformer | 90 | 167589.48125 ± 27113.487950712693 | 316.5476379394531 ± 23.64163669682803 | 129626 |
| Decomp-TCN-Transformer | 365 | 319440.60625 ± 24638.281358935536 | 448.06201171875 ± 21.543471001014687 | 147501 |
| LSTM | 90 | 158717.14375 ± 5583.755026839543 | 308.8517700195313 ± 5.620674055642226 | 59610 |
| LSTM | 365 | 260401.334375 ± 13539.534672241152 | 402.8127197265625 ± 11.641614821481431 | 77485 |
| Transformer | 90 | 154049.2125 ± 4920.063036514509 | 304.57252807617186 ± 5.245004490811952 | 79514 |
| Transformer | 365 | 230636.1 ± 14850.927228870329 | 371.55518798828126 ± 14.85450327361653 | 97389 |

## 图表位置

- `results/figures/fig1_test_mae_mean_std.png`
- `results/figures/fig2_test_mse_mean_std.png`
- `results/figures/fig3_h90_first_origin_seed2026_prediction.png`
- `results/figures/fig4_h365_first_origin_seed2026_prediction.png`
- `results/figures/fig5_test_mae_per_seed.png`

## 正式结果与复现说明

本代码包中的 `results/` 已包含冻结的正式汇总表与图。默认不要覆盖 `results/`。如果需要重新跑正式实验，请使用新的输出目录，例如 `outputs/formal_rerun/`，避免覆盖当前正式结果。

## 合规说明

- test 不用于调参。
- best checkpoint 仅由 validation masked MAE 选择。
- 正式结果基于 `3 models × 2 horizons × 5 seeds`。
- 汇总指标为 test MSE/MAE 的 `mean ± sample std (ddof=1)`。

## GitHub 链接

GitHub repository: [待填写]
