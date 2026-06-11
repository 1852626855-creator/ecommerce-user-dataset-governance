# =========================
# main.py
# 电商用户行为数据集建设 + 画像分析
# 流程：数据建设流水线 → KMeans 聚类 → 高价值用户分类
# =========================

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_pipeline import (
    CLASSIFICATION_FEATURES,
    CLUSTER_FEATURES,
    FEATURES_DIR,
    run_pipeline,
)

warnings.filterwarnings("ignore", category=FutureWarning, module="sklearn")

try:
    from visualize import visualize_all
except ImportError:
    def visualize_all(show_plots: bool = True):
        print("提示：visualize 模块未找到，跳过可视化")


def ensure_data():
    """若原始分层数据不存在，则自动生成并跑通建设流水线。"""
    raw_ok = (
        Path("data/raw/users.csv").exists()
        and Path("data/raw/orders.csv").exists()
        and Path("data/raw/behavior.csv").exists()
    )
    if not raw_ok:
        from prepare_raw import build_raw_tables
        print(">>> 未检测到原始多源数据，正在生成 raw 层 ...")
        build_raw_tables()

    print(">>> 正在执行高质量数据集建设流水线 ...")
    run_pipeline(save=True)


def load_user_features(path=None):
    path = path or FEATURES_DIR / "user_features.csv"
    print(">>> 正在加载特征数据:", path)
    df = pd.read_csv(path)
    print("数据维度：", df.shape)
    return df


def preprocess(df):
    """标准化聚类特征；分类使用独立特征集（降低标签泄露）。"""
    cluster_features = [c for c in CLUSTER_FEATURES if c in df.columns]
    clf_features = [c for c in CLASSIFICATION_FEATURES if c in df.columns]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df[cluster_features])

    print("聚类特征:", cluster_features)
    print("分类特征:", clf_features)
    print("高价值用户数量:", df["is_high_value_user"].sum())

    return df, cluster_features, clf_features, X_scaled


def _numpy_kmeans(X, k, max_iter=100, random_state=42):
    """sklearn 线程池异常时的 NumPy 备选实现。"""
    rng = np.random.default_rng(random_state)
    centers = X[rng.choice(len(X), k, replace=False)]
    labels = np.zeros(len(X), dtype=int)

    for _ in range(max_iter):
        dists = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = dists.argmin(axis=1)
        new_centers = np.vstack([
            X[labels == i].mean(axis=0) if np.any(labels == i) else centers[i]
            for i in range(k)
        ])
        if np.allclose(new_centers, centers):
            break
        centers = new_centers
    return labels


def run_kmeans(df, cluster_features, X_scaled, k=4, show_elbow=False):
    print("\n================= K-Means 聚类（消费者画像） =================")

    try:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        df["cluster"] = kmeans.fit_predict(X_scaled)
    except (AttributeError, RuntimeError):
        print(">>> sklearn KMeans 不可用，使用 NumPy 备选实现")
        df["cluster"] = _numpy_kmeans(X_scaled, k)

    cluster_profiles = df.groupby("cluster")[cluster_features].mean()

    print("\n每个聚类的平均特征：")
    print(cluster_profiles)
    return df, cluster_profiles


def run_classification(df, clf_features):
    print("\n================= 分类：高价值用户预测 =================")

    X = df[clf_features]
    y = df["is_high_value_user"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled, y, test_size=0.2, random_state=42, stratify=y
    )

    models = {
        "Naive Bayes": GaussianNB(),
        "kNN": KNeighborsClassifier(n_neighbors=7),
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=6),
        "SVM": SVC(random_state=42),
        "Neural Network": MLPClassifier(max_iter=500, random_state=42),
    }

    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        print(f"{name} - Accuracy: {acc:.4f}, F1-score: {f1:.4f}")
        results.append((name, acc, f1))

    return pd.DataFrame(results, columns=["Model", "Accuracy", "F1-score"])


def main():
    ensure_data()
    df = load_user_features()

    df, cluster_features, clf_features, X_scaled = preprocess(df)
    df, cluster_profiles = run_kmeans(df, cluster_features, X_scaled, k=4)
    results_df = run_classification(df, clf_features)

    out_dir = Path("data")
    df.to_csv(out_dir / "user_features_with_cluster_and_label.csv", index=False)
    cluster_profiles.to_csv(out_dir / "cluster_profiles.csv")
    results_df.to_csv(out_dir / "classification_results.csv")

    print("\n>>> 分析结果已保存至 data/")
    visualize_all(show_plots=False)
    print("\n全部流程运行结束！")


if __name__ == "__main__":
    main()
