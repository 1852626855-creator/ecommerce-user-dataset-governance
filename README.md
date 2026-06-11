# 电商用户行为高质量数据集建设与画像分析

面向数据治理场景的用户行为数据集建设项目：覆盖**采集、清洗、标注、质量评估、可视化**全流程，并以聚类/分类验证数据可用性。

## 快速开始

```bash
cd 代码
pip install -r requirements.txt
python main.py
```

## 项目结构

- `代码/data_pipeline.py` — 数据集建设主流水线
- `代码/prepare_raw.py` — 多源原始数据生成
- `代码/main.py` — 建设 + 聚类 + 分类
- `代码/docs/data_dictionary.md` — 数据字典与清洗规则

详细说明见 [代码/README.md](代码/README.md)。
