# 电商用户行为数据集说明（v1.0）

## 1. 建设目标

面向用户画像与高价值用户识别场景，将多源业务数据加工为用户级高质量特征数据集，支撑聚类分群与分类验证。

## 2. 数据分层

| 层级 | 目录 | 说明 |
|------|------|------|
| 原始层 | `data/raw/` | 用户、订单、行为三张原始表 |
| 清洗层 | `data/cleaned/` | 去重、异常处理、缺失填充后的表 |
| 特征层 | `data/features/` | 用户级宽表 `user_features.csv` |
| 报告层 | `data/reports/` | 质量摘要、缺失率、清洗日志、图表 |

## 3. 字段字典

### users（用户基础信息）

| 字段 | 类型 | 说明 |
|------|------|------|
| user_id | int | 用户唯一标识 |
| gender | str | 性别 |
| age | int | 年龄 |
| city | str | 城市（已标准化） |
| days_since_register | int | 注册至今天数 |
| days_since_last_login | int | 最近登录至今天数 |

### orders（订单汇总）

| 字段 | 类型 | 说明 |
|------|------|------|
| total_orders | float | 累计订单数 |
| total_spent | float | 累计消费金额 |
| avg_order_amount | float | 平均客单价 |
| max_order_amount | float | 最大单笔金额 |
| num_categories | float | 购买品类数 |
| last_order_interval | float | 距上次下单天数 |

### behavior（行为汇总）

| 字段 | 类型 | 说明 |
|------|------|------|
| total_actions | int | 总行为次数 |
| view_count | int | 浏览次数 |
| click_count | int | 点击次数 |
| add_to_cart_count | int | 加购次数 |
| active_days | int | 活跃天数 |
| avg_duration | float | 平均停留时长 |

### 标注字段

| 字段 | 说明 |
|------|------|
| rfm_score | R/F/M 综合得分（0~1） |
| is_high_value_user | 高价值用户标签（RFM 综合分 Top 35%） |

## 4. 清洗规则

- `user_id` 重复：保留首条
- `age` 不在 [10, 100]：置空后中位数填充
- `city` 大小写/别名：映射为标准英文名
- `total_spent < 0`：置空后中位数填充
- 行为计数负值：置 0

## 5. 质量验收指标

见 `data/reports/quality_summary.csv`，主要包括：

- 最终样本量
- 高价值用户占比
- 重复用户数
- 整体缺失率

## 6. 版本信息

- 版本：v1.0
- 样本量：约 2000 用户
- 生成方式：`prepare_raw.py` → `data_pipeline.py`
