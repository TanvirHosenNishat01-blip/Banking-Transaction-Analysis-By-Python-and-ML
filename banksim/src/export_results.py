"""Regenerate all research exports from the saved model predictions."""
from pathlib import Path
import pandas as pd
from .analysis import Study, MODELS, PERIODS, METRICS
from .charts import model_chart

ROOT = Path(__file__).resolve().parents[1]


def export_results(study=None):
    study = Study() if study is None else study
    folder = ROOT / 'figures'
    folder.mkdir(exist_ok=True)
    metrics, folds, summary = [], [], []
    for name in MODELS:
        for period, source in zip(PERIODS, (study.metrics, study.oof_metrics)):
            metrics.append({'model': name, 'period': period, **source[name]})
        for row, config in zip(study.fold_metrics[name], study.info['folds']):
            settings = config['knn' if name == 'KNN' else 'clusters']
            folds.append({'model': name, **row, **{k: config[k] for k in ('fit_start','fit_end','val_start','val_end','test_start','test_end','fit_size','val_size','test_size')}, 'selected_k': settings['k'], 'threshold': .5 if name == 'KNN' else settings['threshold']})
        for key, (mean, sd) in study.fold_summary[name].items():
            summary.append({'model': name, 'metric': key, 'mean': mean, 'sample_sd': sd})
        views = ['Confusion matrix', 'Precision-recall', 'Metrics table']
        if name == 'K-means':
            views += ['Cluster map', 'Cluster summary']
        for view in views:
            model_chart(study, name, view).savefig(folder / f"{name}_{view.replace(' ', '_')}.png", dpi=160, bbox_inches='tight')
    pd.DataFrame(metrics).to_csv(folder / 'metrics.csv', index=False)
    pd.DataFrame(folds).to_csv(folder / 'fold_metrics.csv', index=False)
    pd.DataFrame(summary).to_csv(folder / 'fold_summary.csv', index=False)
    cluster = study.test.groupby('cluster').agg(transactions=('fraud','size'), fraud_cases=('fraud','sum'), mean_amount=('amount','mean'), new_merchant_rate=('is_new_merchant','mean'))
    cluster['fraud_rate'] = cluster.fraud_cases / cluster.transactions
    cluster.to_csv(folder / 'cluster_composition.csv')
    lines = ['# Result and Analysis', '', '## Setup', '', '594,643 transactions; 7,200 fraud labels. Holdout: 50,000 train, 5,000 validation, 10,000 test. Forward validation: 55,000 development rows, 5,483 warm-up, 49,517 OOF (608 frauds).', '', 'Six prior-day features, population SD floored at 1, current amount fallback mean, no same-day history. Train-only scaling; KNN validation F1; K-means validation silhouette (2,000 regular / 1,000 fold diagnostic cap), normalized distances and validation 99th percentile. Seed 42. Preserve pandas sample order; use NumPy default_rng for diagnostic sampling. Eleven consecutive day blocks; first 80% of preceding days (rounded down) for fit, remainder for inner validation. Research row IDs are zero-based original CSV positions.', '', '## Computed metrics', '', '| Metric | KNN holdout | KNN OOF | K-means holdout | K-means OOF |', '|---|---:|---:|---:|---:|']
    for key in ('n','tn','fp','fn','tp',*METRICS):
        vals = [source[name][key] for name in MODELS for source in (study.metrics,study.oof_metrics)]
        lines.append('| '+key.upper()+' | '+' | '.join(f'{v:.2%}' if key in METRICS else f'{v:,}' for v in vals)+' |')
    lines += ['', '## Fold mean ± sample SD', '', '| Metric | KNN | K-means |', '|---|---:|---:|']
    for key in METRICS:
        lines.append('| '+key.upper()+' | '+' | '.join(f'{study.fold_summary[name][key][0]:.2%} ± {study.fold_summary[name][key][1]*100:.2f} pp' for name in MODELS)+' |')
    km = study.info['clusters']
    lines += ['', '## Selected parameters', '', f"KNN k={study.info['knn']['k']}; K-means k={km['k']}; silhouette={max(r['silhouette'] for r in km['candidates']):.4f}; threshold={km['threshold']:.4f}.", '', '## Interpretation', '', 'KNN is a supervised baseline; K-means is an exploratory behavioral anomaly signal with high false-alert burden. Synthetic payment fraud only; no validated hybrid detector or live prediction from editable sample records.', '', 'All exports above are generated from the stored predictions, not hardcoded paper metrics. Run `python -m src.experiment` then `python -m src.export_results` to reproduce.']
    (ROOT/'RESULT_AND_ANALYSIS.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    export_results()
