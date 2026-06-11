"""数据质量与建模结果可视化（保存至 data/reports/figures/）。"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import auc, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_pipeline import CLASSIFICATION_FEATURES, CLUSTER_FEATURES

plt.rcParams["font.sans-serif"] = ["SimHei", "Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FIG_DIR = Path("data/reports/figures")


def _save(name: str):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    path = FIG_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=120, bbox_inches="tight")
    plt.close()
    print(f"    图表已保存: {path}")


def plot_data_quality(features: pd.DataFrame, missing_report: pd.DataFrame):
    """数据治理向：缺失率、标签分布、消费分布。"""
    top_missing = missing_report.nlargest(8, "missing_rate")
    plt.figure(figsize=(8, 4))
    sns.barplot(data=top_missing, x="field", y="missing_rate", color="#4C78A8")
    plt.title("字段缺失率（Top 8）")
    plt.xticks(rotation=30, ha="right")
    _save("missing_rate.png")

    plt.figure(figsize=(5, 4))
    label_counts = features["is_high_value_user"].value_counts().sort_index()
    plt.pie(
        label_counts,
        labels=["普通用户", "高价值用户"],
        autopct="%1.1f%%",
        colors=["#9ECAE1", "#3182BD"],
    )
    plt.title("高价值用户标签分布（RFM 标注）")
    _save("label_distribution.png")

    plt.figure(figsize=(7, 4))
    sns.histplot(features["total_spent"], bins=30, kde=True, color="#E6550D")
    plt.title("消费金额分布")
    plt.xlabel("total_spent")
    _save("spent_distribution.png")

    if "city" in features.columns:
        city_ratio = features["city"].value_counts(normalize=True).head(6)
        if not city_ratio.empty:
            plt.figure(figsize=(7, 4))
            city_ratio.plot(kind="bar", color="#74C476")
            plt.title("样本城市占比（Top 6）")
            plt.ylabel("占比")
            plt.xticks(rotation=20)
            _save("city_distribution.png")


def plot_modeling_results(df: pd.DataFrame, results: pd.DataFrame):
    """建模验证向：PCA 聚类、模型对比、混淆矩阵、ROC。"""
    cluster_feats = [c for c in CLUSTER_FEATURES if c in df.columns]
    clf_feats = [c for c in CLASSIFICATION_FEATURES if c in df.columns]

    X_scaled = StandardScaler().fit_transform(df[cluster_feats])
    X_pca = PCA(n_components=2).fit_transform(X_scaled)

    plt.figure(figsize=(6, 5))
    plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df["cluster"], cmap="viridis", alpha=0.7, s=18)
    plt.title("PCA 聚类散点图")
    plt.xlabel("主成分 1")
    plt.ylabel("主成分 2")
    _save("pca_clusters.png")

    plt.figure(figsize=(7, 4))
    sns.barplot(data=results, x="Model", y="Accuracy", color="#6BAED6")
    plt.title("分类模型 Accuracy 对比")
    plt.xticks(rotation=20)
    _save("model_accuracy.png")

    X = StandardScaler().fit_transform(df[clf_feats])
    y = df["is_high_value_user"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = SVC(probability=True, random_state=42)
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    plt.figure(figsize=(5, 4))
    sns.heatmap(confusion_matrix(y_test, y_pred), annot=True, fmt="d", cmap="Blues")
    plt.title("SVM 混淆矩阵")
    plt.xlabel("预测")
    plt.ylabel("真实")
    _save("svm_confusion_matrix.png")

    y_score = model.predict_proba(X_test)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_score)
    auc_value = auc(fpr, tpr)

    plt.figure(figsize=(5, 4))
    plt.plot(fpr, tpr, label=f"AUC={auc_value:.2f}")
    plt.plot([0, 1], [0, 1], "--", color="gray")
    plt.title("SVM ROC 曲线")
    plt.legend()
    _save("svm_roc.png")


def visualize_all(show_plots: bool = False):
    """统一可视化入口。"""
    print("\n>>> 生成可视化图表 ...")

    features_path = Path("data/features/user_features.csv")
    if not features_path.exists():
        features_path = Path("data/user_features.csv")

    df = pd.read_csv("data/user_features_with_cluster_and_label.csv")
    features = pd.read_csv(features_path)
    missing = pd.read_csv("data/reports/missing_rate.csv")
    results = pd.read_csv("data/classification_results.csv")

    plot_data_quality(features, missing)
    plot_modeling_results(df, results)

    if show_plots:
        import matplotlib.image as mpimg
        for img in sorted(FIG_DIR.glob("*.png")):
            plt.figure()
            plt.imshow(mpimg.imread(img))
            plt.axis("off")
            plt.title(img.name)
            plt.show()

    print(f">>> 全部图表目录: {FIG_DIR}")
