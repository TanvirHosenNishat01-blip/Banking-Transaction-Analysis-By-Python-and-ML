import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
from sklearn.metrics import precision_recall_curve, confusion_matrix
from .analysis import MODELS, PERIODS, METRICS


BG, WHITE, NAVY = "#EDF1EF", "#FFFFFF", "#012800"
GREEN, DARK, MINT = "#0A8935", "#014600", "#E2F7E5"
TEXT, MUTED, BORDER, RED = "#212623", "#535554", "#D2DCD7", "#E21C1C"


def chart_axes():

    fig, ax = plt.subplots(figsize=(8.2, 3.75), dpi=100, facecolor=WHITE, layout="constrained")

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(BORDER)
    ax.spines["bottom"].set_color(BORDER)
    ax.tick_params(axis="both", color=BORDER, labelcolor=MUTED, labelsize=9)
    ax.grid(axis="y", color=BORDER, linewidth=0.7, linestyle=":")
    ax.set_axisbelow(True)
    return fig, ax


def confusion_chart(study, name):
    fig, axes = plt.subplots(1, 2, figsize=(8.2, 3.75), dpi=100, facecolor=WHITE, layout="constrained")
    score, flag = MODELS[name]
    cmap = LinearSegmentedColormap.from_list("bank_green", [MINT, GREEN, NAVY])
    for ax, data, title in zip(axes, (study.test, study.oof), PERIODS):
        cm = confusion_matrix(data["fraud"], data[flag], labels=[1, 0])
        proportions = cm / cm.sum(axis=1, keepdims=True)
        annotations = [[f"{cm[i,j]:,}\n{proportions[i,j]:.1%}" for j in range(2)] for i in range(2)]
        sns.heatmap(proportions, annot=annotations, fmt="", cmap=cmap,
                    vmin=0, vmax=1, cbar=False, square=True, ax=ax,
                    xticklabels=["Flagged", "Normal"], yticklabels=["Fraud", "Normal"],
                    annot_kws={"fontsize": 11})
        ax.set_title(f"{title} | n={len(data):,}", fontsize=10, color=DARK)
        ax.tick_params(axis="y", labelrotation=0)
        ax.set_xlabel("Model prediction")
        ax.set_ylabel("Recorded label")
        for i, text in enumerate(ax.texts):
            text.set_color(WHITE if proportions.flat[i] > .46 else NAVY)
    plt.close(fig)
    return fig


def precision_recall_chart(study, name):
    fig, ax = chart_axes()
    score, flag = MODELS[name]
    for data, result, title, color in zip((study.test, study.oof),
            (study.metrics[name], study.oof_metrics[name]), PERIODS, (GREEN, "#6979A8")):
        precision, recall, thresholds = precision_recall_curve(data["fraud"], data[score])
        ax.step(recall, precision, where="post", color=color, linewidth=1.8, label=f"{title} | AP {result['ap']:.2%}")
        ax.axhline(data.fraud.mean(), color=color, linestyle="--", linewidth=.8, label=f"{title} prevalence")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.04)
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.legend(loc="best", fontsize=8)
    plt.close(fig)
    return fig


def metrics_table(study, name):
    fig, ax = chart_axes()
    ax.set_axis_off()
    regular, pooled = study.metrics[name], study.oof_metrics[name]
    rows = []
    for key, title in zip(("n", "tn", "fp", "fn", "tp") + METRICS,
            ("Transactions", "TN", "FP", "FN", "TP", "Accuracy", "Precision", "Recall", "F1", "AP", "ROC-AUC")):
        if key in METRICS:
            mean, sd = study.fold_summary[name][key]
            rows.append([title, f"{regular[key]:.2%}", f"{pooled[key]:.2%}", f"{mean:.2%} ± {sd*100:.2f} pp"])
        else:
            rows.append([title, f"{regular[key]:,}", f"{pooled[key]:,}", "—"])
    table = ax.table(cellText=rows, colLabels=["Metric", "Holdout", "10-fold OOF", "Fold mean ± SD"],
                     cellLoc="center", colWidths=[.25,.20,.22,.33], bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(BORDER)
        cell.set_facecolor(DARK if row == 0 else (WHITE if row % 2 else MINT))
        cell.get_text().set_color(WHITE if row == 0 else TEXT)
    plt.close(fig)
    return fig


def cluster_map_chart(study, name):
    fig, ax = chart_axes()
    data = study.cluster_map.merge(study.test[['row_id', 'cluster_flag']], on='row_id')
    km = study.info['clusters']
    colors = [GREEN, '#535554', '#0AA43E', '#014600', '#6979A8', '#D29548', '#AA7494', '#74A6A6']
    for group in range(km['k']):
        part = data[data['cluster'] == group]
        ax.scatter(part.pc1, part.pc2, s=18, alpha=.6, color=colors[group % len(colors)], label=f'Cluster {group}')
    alerts = data[data.cluster_flag == 1]
    ax.scatter(alerts.pc1, alerts.pc2, s=45, facecolors='none', edgecolors=RED, linewidths=.8, label='Flagged')
    centers = np.asarray(km['centers'])
    ax.scatter(centers[:, 0], centers[:, 1], color=NAVY, s=85, marker='X', edgecolors=WHITE, linewidth=.8, label='Centroids')
    ax.set_title("Behavioral clusters (PCA projection)", fontsize=10)
    ax.set_xlabel(f"PC 1 ({km['variance'][0]:.1%} of training variance)")
    ax.set_ylabel(f"PC 2 ({km['variance'][1]:.1%})")
    ax.legend(loc="best", frameon=True, facecolor=WHITE, edgecolor=BORDER, fontsize=8)

    plt.close(fig)
    return fig


def activity(study, view):
    fig, ax = chart_axes()
    daily = study.daily
    x = daily["step"]
    if view == "Fraud rate":
        y = daily["fraud"] / daily["transactions"]
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.set_ylabel("Fraud share of transactions")
    else:
        y = daily["transactions"]
        ax.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.set_ylabel("Transactions")
    area = pd.DataFrame({"Activity": y.to_numpy()}, index=x.to_numpy())
    area.plot.area(ax=ax, alpha=1, color=MINT, stacked=False, legend=False, linewidth=0)
    ax.plot(x, y, color=GREEN, linewidth=1.7)
    ax.set_xlabel("Simulation day")
    ax.set_xlim(0, 179)
    ax.set_ylim(bottom=0)
    for day in (107.5, 143.5):
        ax.axvline(day, color=MUTED, linestyle="--", linewidth=.85)
    for day, name in ((54, "TRAIN"), (125, "VALIDATION"), (162, "TEST")):
        ax.text(day, .97, name, transform=ax.get_xaxis_transform(), ha="center", va="top",
                fontsize=7, color=DARK, bbox={"facecolor": WHITE, "edgecolor": "none", "pad": 2})
    plt.close(fig)
    return fig


def cluster_summary(study):
    fig, ax = chart_axes()
    ax.set_axis_off()
    rows = []
    for cluster in range(study.info["clusters"]["k"]):
        data = study.test[study.test["cluster"] == cluster]
        rows.append([cluster, f"{len(data):,}", int(data["fraud"].sum()),
                     f"{data['fraud'].mean():.2%}", f"{data['amount'].mean():.2f}",
                     f"{data['is_new_merchant'].mean():.2%}"])
    table = ax.table(cellText=rows, colLabels=["Cluster", "Transactions", "Frauds", "Fraud rate", "Mean amount", "New merchant"],
                     cellLoc="center", loc="center", colWidths=[.10,.20,.13,.16,.19,.22])
    table.auto_set_font_size(False)
    table.set_fontsize(9)
    table.scale(1, 2)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(BORDER)
        cell.set_facecolor(DARK if row == 0 else (WHITE if row % 2 else MINT))
        cell.get_text().set_color(WHITE if row == 0 else TEXT)
    ax.set_title("Holdout cluster composition", color=DARK, fontsize=12)
    plt.close(fig)
    return fig


def model_chart(study, name, view):
    if view == "Confusion matrix":
        return confusion_chart(study, name)
    if view == "Precision-recall":
        return precision_recall_chart(study, name)
    if view == "Metrics table":
        return metrics_table(study, name)
    if view == "Cluster map" and name == "K-means":
        return cluster_map_chart(study, name)
    if view == "Cluster summary" and name == "K-means":
        return cluster_summary(study)
    raise ValueError(f"Unknown chart: {view}")
