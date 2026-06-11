# 电商用户行为高质量数据集建设与画像分析

> 简历向项目：覆盖**数据采集、清洗、标注、质量评估、可视化**全流程，并以聚类/分类验证数据可用性。

## 项目亮点（对齐数据治理实习岗）

- 多源原始数据分层管理（raw → cleaned → features → reports）
- 可审计的清洗规则与清洗日志（`cleaning_log.csv`）
- RFM 综合标注规则（避免单一字段标签泄露）
- 数据质量报告 + 可视化看板
- 下游 K-Means 用户画像与分类验证

## 目录结构

```
代码/
├── prepare_raw.py       # 生成含质量问题的原始多源数据
├── data_pipeline.py     # 数据集建设主流水线
├── main.py              # 建设 + 聚类 + 分类
├── visualize.py         # 质量与建模图表
├── docs/
│   └── data_dictionary.md
└── data/
    ├── seed/            # 种子数据
    ├── raw/             # 原始层
    ├── cleaned/         # 清洗层
    ├── features/        # 特征层
    └── reports/         # 质量报告与图表
```

## 环境安装

```bash
pip install -r requirements.txt
```

## 一键运行

```bash
python main.py
```

首次运行将自动：

1. 备份种子数据并生成 `data/raw/` 三张原始表
2. 执行 `data_pipeline.py` 完成清洗、聚合、标注、质量评估
3. 进行 K-Means 聚类与 5 种分类模型对比
4. 输出图表至 `data/reports/figures/`

## 分步运行（面试可讲清流程）

```bash
# 1. 生成原始多源数据（含缺失/异常/重复）
python prepare_raw.py

# 2. 数据集建设流水线
python data_pipeline.py

# 3. 建模与可视化
python main.py
```

## 主要交付物

| 文件 | 用途 |
|------|------|
| `data/features/user_features.csv` | 最终特征数据集 |
| `data/reports/quality_summary.csv` | 质量验收摘要 |
| `data/reports/cleaning_log.csv` | 清洗操作日志 |
| `data/reports/missing_rate.csv` | 字段缺失率 |
| `data/reports/figures/*.png` | 质量与建模可视化 |

## 简历描述参考

**电商用户行为高质量数据集建设与治理** | Python, Pandas, Excel 报告, 可视化

- 梳理用户/订单/行为多源数据结构，设计用户级特征表 schema 与数据字典
- 制定清洗规则（去重、异常值、缺失填充、城市标准化），输出可审计清洗日志
- 基于 RFM 综合评分完成高价值用户标注，并生成质量评估报告
- 通过 EDA 与可视化看板展示缺失率、标签分布与样本结构
- 使用治理后数据集完成用户分群，验证数据对下游分析的支撑效果
