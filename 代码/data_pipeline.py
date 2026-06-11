"""
电商用户行为高质量数据集建设流水线
流程：采集 → 清洗 → 特征聚合 → 标注 → 质量评估 → 交付
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

# ---------- 路径配置（分层数据目录） ----------
RAW_DIR = Path("data/raw")
CLEANED_DIR = Path("data/cleaned")
FEATURES_DIR = Path("data/features")
REPORTS_DIR = Path("data/reports")

CITY_STANDARD = {
    "beijing": "Beijing",
    "BEIJING": "Beijing",
    "shanghai": "Shanghai",
    "SHANGHAI": "Shanghai",
    "shenzhen": "Shenzhen",
    "guangzhou": "Guangzhou",
    "广州": "Guangzhou",
}

# 聚类用全量行为+消费特征
CLUSTER_FEATURES = [
    "total_orders", "total_spent", "avg_order_amount", "num_categories",
    "view_count", "click_count", "add_to_cart_count", "active_days", "avg_duration",
]

# 分类用行为特征（避免与 RFM 标注标签直接重合）
CLASSIFICATION_FEATURES = [
    "total_orders", "num_categories", "view_count", "click_count",
    "add_to_cart_count", "active_days", "avg_duration", "days_since_register",
]


@dataclass
class CleaningLog:
    step: str
    action: str
    affected_rows: int


@dataclass
class PipelineResult:
    features: pd.DataFrame
    quality_summary: pd.DataFrame
    missing_report: pd.DataFrame
    cleaning_logs: list[CleaningLog] = field(default_factory=list)


def collect_raw_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """采集：读取多源原始 CSV。"""
    users = pd.read_csv(RAW_DIR / "users.csv")
    orders = pd.read_csv(RAW_DIR / "orders.csv")
    behavior = pd.read_csv(RAW_DIR / "behavior.csv")
    print(f">>> 采集完成: users={len(users)}, orders={len(orders)}, behavior={len(behavior)}")
    return users, orders, behavior


def clean_users(df: pd.DataFrame, logs: list[CleaningLog]) -> pd.DataFrame:
    out = df.copy()
    before = len(out)

    out = out.drop_duplicates(subset=["user_id"], keep="first")
    logs.append(CleaningLog("users", "去重 user_id", before - len(out)))

    invalid_age = (out["age"] < 10) | (out["age"] > 100)
    out.loc[invalid_age, "age"] = np.nan
    logs.append(CleaningLog("users", "异常 age 置空", int(invalid_age.sum())))

    out["city"] = out["city"].replace(CITY_STANDARD)
    logs.append(CleaningLog("users", "城市名标准化", int(df["city"].isin(CITY_STANDARD).sum())))

    out["age"] = out["age"].fillna(out["age"].median())
    out["city"] = out["city"].fillna("Unknown")
    logs.append(CleaningLog("users", "缺失 age/city 填充", int(df[["age", "city"]].isna().any(axis=1).sum())))

    return out


def clean_orders(df: pd.DataFrame, logs: list[CleaningLog]) -> pd.DataFrame:
    out = df.copy()
    before = len(out)

    out = out.drop_duplicates(subset=["user_id"], keep="first")
    logs.append(CleaningLog("orders", "去重 user_id", before - len(out)))

    neg_spent = out["total_spent"] < 0
    out.loc[neg_spent, "total_spent"] = np.nan
    logs.append(CleaningLog("orders", "负消费金额置空", int(neg_spent.sum())))

    for col in ["total_orders", "total_spent", "avg_order_amount", "num_categories"]:
        out[col] = out[col].fillna(out[col].median())
    logs.append(CleaningLog("orders", "数值缺失中位数填充", int(df.isna().sum().sum())))

    return out


def clean_behavior(df: pd.DataFrame, logs: list[CleaningLog]) -> pd.DataFrame:
    out = df.copy()
    before = len(out)

    out = out.drop_duplicates(subset=["user_id"], keep="first")
    logs.append(CleaningLog("behavior", "去重 user_id", before - len(out)))

    for col in ["view_count", "click_count", "add_to_cart_count", "active_days"]:
        neg = out[col] < 0
        out.loc[neg, col] = 0
        if neg.any():
            logs.append(CleaningLog("behavior", f"负值 {col} 置 0", int(neg.sum())))

    out["avg_duration"] = out["avg_duration"].fillna(out["avg_duration"].median())
    logs.append(CleaningLog("behavior", "缺失 avg_duration 填充", int(df["avg_duration"].isna().sum())))

    return out


def merge_features(users: pd.DataFrame, orders: pd.DataFrame, behavior: pd.DataFrame) -> pd.DataFrame:
    """特征聚合：多表按 user_id 关联为用户级宽表。"""
    df = users.merge(orders, on="user_id", how="inner")
    df = df.merge(behavior, on="user_id", how="inner")

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        if df[col].isna().any():
            df[col] = df[col].fillna(df[col].median())

    print(f">>> 特征聚合完成: {df.shape}")
    return df


def annotate_high_value_users(df: pd.DataFrame, top_ratio: float = 0.35) -> pd.DataFrame:
    """
    标注：基于 RFM 综合分定义高价值用户（非单一 total_spent 阈值）。
    R: 最近登录越近越好；F: 订单数；M: 消费金额。
    """
    out = df.copy()

    recency = out["days_since_last_login"]
    frequency = out["total_orders"]
    monetary = out["total_spent"]

    r_score = recency.rank(pct=True, ascending=False)
    f_score = frequency.rank(pct=True)
    m_score = monetary.rank(pct=True)

    out["rfm_score"] = 0.35 * r_score + 0.35 * f_score + 0.30 * m_score

    top_n = max(1, int(len(out) * top_ratio))
    cutoff = out["rfm_score"].nlargest(top_n).min()
    out["is_high_value_user"] = (out["rfm_score"] >= cutoff).astype(int)

    print(f">>> RFM 标注完成: 高价值用户 {out['is_high_value_user'].sum()} / {len(out)}")
    return out


def assess_quality(df: pd.DataFrame, raw_counts: dict[str, int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """质量评估：缺失率、样本规模、标签分布、字段统计。"""
    missing = pd.DataFrame({
        "field": df.columns,
        "missing_count": df.isna().sum().values,
        "missing_rate": (df.isna().mean()).values,
    })

    numeric_cols = df.select_dtypes(include=[np.number]).columns
    stats = df[numeric_cols].describe().T.reset_index().rename(columns={"index": "field"})

    summary = pd.DataFrame([
        {"metric": "raw_users_rows", "value": raw_counts["users"]},
        {"metric": "raw_orders_rows", "value": raw_counts["orders"]},
        {"metric": "raw_behavior_rows", "value": raw_counts["behavior"]},
        {"metric": "final_sample_size", "value": len(df)},
        {"metric": "feature_count", "value": len(df.columns)},
        {"metric": "high_value_ratio", "value": df["is_high_value_user"].mean()},
        {"metric": "duplicate_user_id", "value": int(df["user_id"].duplicated().sum())},
        {"metric": "overall_missing_rate", "value": float(df.isna().mean().mean())},
    ])

    return summary, missing, stats


def run_pipeline(save: bool = True) -> PipelineResult:
    """执行完整数据建设流水线。"""
    logs: list[CleaningLog] = []

    users_raw, orders_raw, behavior_raw = collect_raw_data()
    raw_counts = {
        "users": len(users_raw),
        "orders": len(orders_raw),
        "behavior": len(behavior_raw),
    }

    users = clean_users(users_raw, logs)
    orders = clean_orders(orders_raw, logs)
    behavior = clean_behavior(behavior_raw, logs)

    if save:
        CLEANED_DIR.mkdir(parents=True, exist_ok=True)
        users.to_csv(CLEANED_DIR / "users_cleaned.csv", index=False)
        orders.to_csv(CLEANED_DIR / "orders_cleaned.csv", index=False)
        behavior.to_csv(CLEANED_DIR / "behavior_cleaned.csv", index=False)

    features = merge_features(users, orders, behavior)
    features = annotate_high_value_users(features)

    quality_summary, missing_report, field_stats = assess_quality(features, raw_counts)

    if save:
        FEATURES_DIR.mkdir(parents=True, exist_ok=True)
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)

        features.to_csv(FEATURES_DIR / "user_features.csv", index=False)
        quality_summary.to_csv(REPORTS_DIR / "quality_summary.csv", index=False)
        missing_report.to_csv(REPORTS_DIR / "missing_rate.csv", index=False)
        field_stats.to_csv(REPORTS_DIR / "field_statistics.csv", index=False)

        log_df = pd.DataFrame([l.__dict__ for l in logs])
        log_df.to_csv(REPORTS_DIR / "cleaning_log.csv", index=False)

        # 兼容旧路径
        features.to_csv("data/user_features.csv", index=False)

        print(">>> 交付物:")
        print(f"    特征表: {FEATURES_DIR / 'user_features.csv'}")
        print(f"    质量摘要: {REPORTS_DIR / 'quality_summary.csv'}")
        print(f"    清洗日志: {REPORTS_DIR / 'cleaning_log.csv'}")

    return PipelineResult(
        features=features,
        quality_summary=quality_summary,
        missing_report=missing_report,
        cleaning_logs=logs,
    )


if __name__ == "__main__":
    run_pipeline()
