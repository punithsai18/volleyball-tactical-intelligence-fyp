"""Render saved, source-disjoint evaluation results without retraining."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('results', nargs='?', default='results/scene_graph')
    args = ap.parse_args()
    root = Path(args.results)
    summary = json.loads((root/'summary.json').read_text())
    folds = json.loads((root/'folds.json').read_text())
    names = ['graph', 'hgb', 'majority', 'stratified_random']
    titles = ['Player graph', 'HGB', 'Majority', 'Stratified random']
    fig, axes = plt.subplots(1, 2, figsize=(11,4), constrained_layout=True)
    for ax, key, title in zip(axes, ['accuracy','macro_f1'], ['Accuracy (%)','Macro-F1 (%)']):
        values = [100*summary['metrics'][n][key] for n in names]
        bars = ax.bar(titles, values, color=['#2563eb','#059669','#64748b','#94a3b8'])
        ax.bar_label(bars, fmt='%.1f')
        ax.set_ylim(0,100)
        ax.set_ylabel(title)
        ax.tick_params(axis='x', rotation=15)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle(f'Leave-one-source-out: {summary["n_clips"]} clips, {len(folds)} sources; up to {summary["config"]["epochs"]} epochs/fold')
    fig.savefig(root/'comparison.png', dpi=180)
    plt.close(fig)
    cm = np.array(summary['metrics']['graph']['confusion_matrix'])
    recalls = np.diag(cm) / np.maximum(cm.sum(1),1)
    fig, ax = plt.subplots(figsize=(7,6), constrained_layout=True)
    image = ax.imshow(cm, cmap='Blues')
    short = ['Attack','Defense','Delayed support','Spacing breakdown']
    ax.set_xticks(range(4), short, rotation=20)
    ax.set_yticks(range(4), short)
    ax.set_xlabel('Predicted class')
    ax.set_ylabel('Actual class')
    ax.set_title('Player graph: pooled held-out confusion matrix')
    for i in range(4):
        for j in range(4):
            ax.text(j,i,str(cm[i,j]),ha='center',va='center')
    fig.colorbar(image,ax=ax)
    fig.savefig(root/'confusion_matrix.png',dpi=180)
    lines = [f'INITIAL PLAYER GRAPH EXPERIMENT: {summary["n_clips"]} clips, {len(folds)} source groups',
             f'Maximum epochs: {summary["config"]["epochs"]}; seed: {summary["seed"]}',
             'Outer leave-one-source-out; epochs selected on an inner source split.', '',
             'Method                 Accuracy  Balanced accuracy  Macro-F1  Kappa']
    for n in names:
        m = summary['metrics'][n]
        lines.append(f'{n:23s} {m["accuracy"]:8.3%} {m["balanced_accuracy"]:17.3%} {m["macro_f1"]:9.3%} {m["kappa"]:6.3f}')
    lines += ['', 'Graph recall by class:']
    lines += [f'{label}: {recall:.3%}' for label,recall in zip(summary['classes'], recalls)]
    lines += ['', 'Per-source graph accuracy / HGB accuracy:']
    lines += [f'{f["test_group"]}: {f["metrics"]["graph"]["accuracy"]:.3%} / {f["metrics"]["hgb"]["accuracy"]:.3%} (n={f["n_test"]}, epochs={f["selected_epochs"]})' for f in folds]
    lines += ['', f'Parameters: {summary["parameter_count"]}', f'Hardware: {summary["hardware"]}; device: {summary["device"]}', '', 'Limitations:'] + summary['caveats']
    (root/'results_report.txt').write_text('\n'.join(lines), encoding='utf-8')


if __name__ == '__main__':
    main()
