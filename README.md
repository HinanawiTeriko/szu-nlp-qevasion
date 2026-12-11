# 对话问答回避检测与跨场景迁移

本目录包含深圳大学自然语言处理课程的实验、期末标签层级扩展及汇总结果。实验用 QEvasion 做三分类，用 QNLI 做二分类迁移。两套数据使用同一套文本对接口。MiniLM 使用发布方的 AVX512‑VNNI INT8 ONNX 版本，所有编码和分类均在 CPU 上执行。

## 主要结果

| 评估集 | 模型 | Accuracy | Macro-F1 |
| --- | --- | ---: | ---: |
| QEvasion test | 多数类 | 0.6688 | 0.2672 |
| QEvasion test | TF-IDF＋LR（unigram＋bigram） | 0.5649 | 0.4413 |
| QNLI validation | MiniLM 直接迁移 | 0.5839 | 0.5757 |
| QNLI validation | MiniLM 适配后训练 | 0.7474 | 0.7473 |

完整结果见 `results/run1/metrics.csv`。训练侧清除跨集合的采访来源及逐字相同回答后，QEvasion 使用 2,845 条训练样本和 308 条测试样本。QNLI 使用 104,739 条训练样本和 5,463 条验证样本。

两次本机完整运行分别耗时 554.1 秒和 629.4 秒，峰值常驻内存分别为 3.42 GiB 和 3.46 GiB。两次的 23,392 行预测、指标汇总和三份审计产物逐字节一致，校验记录见 `results/reproducibility.json`。

## 期末扩展

比较同一批 308 条 QEvasion 官方测试样本上的直接三分类、九类最高概率标签的硬映射、九类概率按父类求和。九类分类器继承直接三分类的父类样本权重。九类辅助评估使用至少两位标注员同意的 275 条投票子集。

| 表示 | 直接三分类 Macro-F1 | 硬映射 Macro-F1 | 父类概率汇总 Macro-F1 |
| --- | ---: | ---: | ---: |
| TF‑IDF uni＋bi | 0.4413 | 0.1901 | 0.3967 |
| MiniLM 交互特征 | 0.4250 | 0.2752 | 0.4453 |

MiniLM 概率汇总相对直接三分类的点估计提高 2.02 个百分点。按采访聚类重抽样得到的 95% 描述性区间为 −1.53 至 +6.59 个百分点。各类别指标、转换计数和区间见 `results/hierarchy/metrics.json` 与 `results/hierarchy/analysis.json`。

## 重新运行

需要 Python 3.11、`uv` 和支持 AVX512‑VNNI 的 x86‑64 Linux CPU。第一次安装依赖和下载公开文件需要联网。

```bash
uv venv --python 3.11 .venv
uv pip sync --python .venv/bin/python requirements.txt
.venv/bin/python fetch_inputs.py

PYTHONHASHSEED=42 .venv/bin/python run_experiment.py --output results/new-run-a
PYTHONHASHSEED=42 .venv/bin/python run_experiment.py --output results/new-run-b
.venv/bin/python verify_runs.py results/new-run-a results/new-run-b \
  --output results/new-verification.json

PYTHONHASHSEED=42 .venv/bin/python run_hierarchy.py \
  --baseline results/new-run-a --output results/new-hierarchy
```

每个运行目录必须为新路径。程序从固定版本的原始 Parquet 读入，重新生成数据和向量，不复用其他运行的缓存，避免覆盖已有结果。对比程序检查五个产物的 SHA‑256，并核对除启动时间外的配置。

## 实验设定与产物

- QEvasion 使用带标签的官方 test。训练侧去除与测试集共享规范化采访 URL 的记录，以及剩余的逐字相同回答。三分类模型统一使用清洗后的同一数据划分。
- QNLI 使用官方 validation 评估，训练侧去除规范化问题与评估集交叉的记录。直接迁移将 QEvasion 源模型的 Clear Reply 概率视为包含答案概率，两种其余标签的概率相加。适配使用同一表示重新训练二分类器。
- `inputs/manifest.json` 保存输入版本、下载时间和校验和。各运行目录的 `config.json`、`data_stats.json` 和 `runtime.json` 记录配置、审计统计和运行开销。
- `metrics.csv` 汇总各模型。 `metrics.json` 另含类别级指标和混淆矩阵。 `predictions.csv` 逐样本保存真实标签、预测及各类别概率。各任务无关的概率列留空。
- `errors.csv` 记录报告所用 QEvasion 最佳模型的误判编号。 `analysis.json` 有已识别采访来源和回答长度分组的统计。三个 PNG 是标签、长度和混淆矩阵图。
