"""Recreate the paper's four result plots from computed predictions."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, precision_recall_curve
from .analysis import Study, MODELS, PERIODS

ROOT = Path(__file__).resolve().parents[1]


def confusion_comparison(study, name):
    score, flag = MODELS[name]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained')
    for ax, data, title in zip(axes, (study.test, study.oof), PERIODS):
        cm = confusion_matrix(data['fraud'], data[flag], labels=[1, 0])
        # Paper displays Normal first; note-based metrics use Fraud first.
        cm = cm[::-1, ::-1]
        ax.imshow(cm, cmap='Blues')
        for i in range(2):
            for j in range(2):
                color = 'white' if cm[i, j] > cm.max() / 2 else '#08306b'
                ax.text(j, i, str(cm[i, j]), ha='center', va='center', color=color)
        ax.set_xticks([0, 1], ['Normal', 'Fraud'])
        ax.set_yticks([0, 1], ['Normal', 'Fraud'])
        ax.set_xlabel('Predicted label')
        ax.set_ylabel('True label')
        ax.set_title(f'{title}\nn={len(data):,}')
    fig.suptitle(f'{name}: confusion matrix comparison')
    return fig


def pr_comparison(study, name):
    score, flag = MODELS[name]
    fig, ax = plt.subplots(figsize=(7, 5), layout='constrained')
    for data, metrics, title in zip((study.test, study.oof),
                                  (study.metrics[name], study.oof_metrics[name]), PERIODS):
        precision, recall, thresholds = precision_recall_curve(data['fraud'], data[score])
        ax.step(recall, precision, where='post', label=f"{title} (AP = {metrics['ap']:.2f})")
    ax.axhline(study.test['fraud'].mean(), color='gray', linestyle='--', label='Holdout prevalence')
    ax.axhline(study.oof['fraud'].mean(), color='black', linestyle=':', label='OOF prevalence')
    ax.set_xlabel('Recall (Positive label: 1)')
    ax.set_ylabel('Precision (Positive label: 1)')
    ax.set_title(f'{name}: precision–recall comparison')
    ax.legend(loc='best')
    return fig


def export_paper_charts(study=None, folder=None):
    if study is None:
        study = Study()
    if folder is None:
        folder = ROOT / 'figures' / 'paper_generated'
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name, prefix in (('KNN', 'knn'), ('K-means', 'kmeans')):
        for suffix, draw in (('confusion_comparison', confusion_comparison),
                             ('pr_comparison', pr_comparison)):
            fig = draw(study, name)
            fig.savefig(folder / f'{prefix}_{suffix}.png', dpi=180, bbox_inches='tight')
            plt.close(fig)


if __name__ == '__main__':
    export_paper_charts()
