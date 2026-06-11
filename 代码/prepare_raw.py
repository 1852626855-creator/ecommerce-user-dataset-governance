"""
从种子特征表拆分为多源原始数据，并注入典型质量问题（供清洗环节演示）。
运行一次即可生成 data/raw/ 下的三张原始表。
"""

from pathlib import Path

import numpy as np
import pandas as pd

SEED_PATH = Path("data/seed/user_features_seed.csv")
RAW_DIR = Path("data/raw")


def _ensure_seed():
    """将现有特征表备份为种子数据（仅首次）。"""
    seed_dir = SEED_PATH.parent
    seed_dir.mkdir(parents=True, exist_ok=True)
    legacy = Path("data/user_features.csv")
    if not SEED_PATH.exists() and legacy.exists():
        pd.read_csv(legacy).to_csv(SEED_PATH, index=False)
        print(f">>> 已备份种子数据: {SEED_PATH}")
    if not SEED_PATH.exists():
        raise FileNotFoundError("未找到种子数据，请先准备 data/user_features.csv 或 data/seed/user_features_seed.csv")


def _inject_quality_issues(df: pd.DataFrame, table: str) -> pd.DataFrame:
    """向原始表注入缺失、异常、重复、格式不一致等问题（仅操作该表自有字段）。"""
    rng = np.random.default_rng(42)
    dirty = df.copy()
    n = len(dirty)

    missing_rules = {
        "users": [("age", 0.03), ("city", 0.02)],
        "orders": [("total_spent", 0.015)],
        "behavior": [("avg_duration", 0.02)],
    }
    for col, rate in missing_rules.get(table, []):
        if col in dirty.columns:
            idx = rng.choice(n, size=max(1, int(n * rate)), replace=False)
            dirty.loc[dirty.index[idx], col] = np.nan

    if table == "users" and "age" in dirty.columns:
        dirty.loc[rng.choice(n, 5, replace=False), "age"] = rng.integers(150, 200, 5)
        city_map = {"Beijing": "beijing", "Shanghai": "SHANGHAI", "Guangzhou": "广州"}
        for src, dst in city_map.items():
            mask = dirty["city"] == src
            flip = mask & (rng.random(n) < 0.25)
            dirty.loc[flip, "city"] = dst

    if table == "orders" and "total_spent" in dirty.columns:
        dirty.loc[rng.choice(n, 4, replace=False), "total_spent"] = -rng.integers(100, 5000, 4)

    if table == "behavior" and "view_count" in dirty.columns:
        dirty.loc[rng.choice(n, 3, replace=False), "view_count"] = -rng.integers(1, 10, 3)

    dup_rows = dirty.sample(8, random_state=7)
    dirty = pd.concat([dirty, dup_rows], ignore_index=True)
    return dirty


def build_raw_tables():
    _ensure_seed()
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    seed = pd.read_csv(SEED_PATH)

    users = seed[
        ["user_id", "gender", "age", "city",
         "days_since_register", "days_since_last_login"]
    ].copy()

    orders = seed[
        ["user_id", "total_orders", "total_spent", "avg_order_amount",
         "max_order_amount", "num_categories", "last_order_interval"]
    ].copy()

    behavior = seed[
        ["user_id", "total_actions", "view_count", "click_count",
         "add_to_cart_count", "active_days", "avg_duration"]
    ].copy()

    users = _inject_quality_issues(users, "users")
    orders = _inject_quality_issues(orders, "orders")
    behavior = _inject_quality_issues(behavior, "behavior")

    users.to_csv(RAW_DIR / "users.csv", index=False)
    orders.to_csv(RAW_DIR / "orders.csv", index=False)
    behavior.to_csv(RAW_DIR / "behavior.csv", index=False)

    print(f">>> 原始用户表: {RAW_DIR / 'users.csv'} ({len(users)} 行)")
    print(f">>> 原始订单表: {RAW_DIR / 'orders.csv'} ({len(orders)} 行)")
    print(f">>> 原始行为表: {RAW_DIR / 'behavior.csv'} ({len(behavior)} 行)")


if __name__ == "__main__":
    build_raw_tables()
