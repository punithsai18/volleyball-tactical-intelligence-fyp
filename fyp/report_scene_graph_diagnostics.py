"""Summarize completed paired experiments and their learning curves."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score


def verify_metrics(frame, summary, name):
    actual=frame.target.to_numpy()
    predicted=frame[f'{name}_prediction'].to_numpy()
    metrics=summary['metrics'][name]
    assert np.isclose(np.mean(actual==predicted),metrics['accuracy'])
    assert np.isclose(f1_score(actual,predicted,labels=range(4),average='macro',zero_division=0),metrics['macro_f1'])


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--root',default='results/scene_graph_diagnostics')
    args=ap.parse_args()
    root=Path(args.root)
    status=json.loads((root/'experiment_status.json').read_text())
    audit=json.loads((root/'input_audit.json').read_text())
    tiny=json.loads((root/'tiny_overfit.json').read_text())
    original_refit=json.loads((root/'original_final_refit_train.json').read_text())
    integrity=json.loads((root/'csv_integrity.json').read_text())
    original_root=Path('results/scene_graph')
    original=json.loads((original_root/'summary.json').read_text())
    original_predictions=pd.read_csv(original_root/'predictions.csv')
    verify_metrics(original_predictions,original,'graph')
    verify_metrics(original_predictions,original,'hgb')
    hashes=json.loads((original_root/'data_hashes.json').read_text())
    results=[]
    selection_audit=[]
    baseline=original['metrics']['hgb']
    results.append(dict(variant='HGB_132D',train_accuracy=np.nan,accuracy=baseline['accuracy'],
                        macro_f1=baseline['macro_f1'],balanced_accuracy=baseline['balanced_accuracy'],kappa=baseline['kappa']))
    m=original['metrics']['graph']
    results.append(dict(variant='original_graph_10_epochs_width64',train_accuracy=np.nan,
                        accuracy=m['accuracy'],macro_f1=m['macro_f1'],balanced_accuracy=m['balanced_accuracy'],kappa=m['kappa']))
    for name,state in status.items():
        if state['state']!='complete': raise ValueError(f'{name} not complete')
        folder=root/name
        s=json.loads((folder/'summary.json').read_text())
        p=pd.read_csv(folder/'predictions.csv')
        verify_metrics(p,s,'graph')
        assert p.file.tolist()==original_predictions.file.tolist(), 'Mismatched clip list'
        assert p.target.tolist()==original_predictions.target.tolist(), 'Mismatched labels'
        assert p.group.tolist()==original_predictions.group.tolist(), 'Mismatched source groups'
        assert json.loads((folder/'data_hashes.json').read_text())==hashes, 'Changed input CSV bytes'
        assert p.hgb_prediction.tolist()==original_predictions.hgb_prediction.tolist(), 'HGB baseline changed'
        assert s['feature_dim']==132
        m=s['metrics']['graph']
        results.append(dict(variant=name,train_accuracy=s['training_diagnostics']['mean_outer_train_accuracy'],
                            accuracy=m['accuracy'],macro_f1=m['macro_f1'],balanced_accuracy=m['balanced_accuracy'],kappa=m['kappa']))
        fold_data=json.loads((folder/'folds.json').read_text())
        fig,axes=plt.subplots(2,4,figsize=(14,6),sharey=True,constrained_layout=True)
        for number,(ax,fold) in enumerate(zip(axes.flat,fold_data)):
            rows=[json.loads(line) for line in (folder/'logs'/f'fold_{number}_selection.jsonl').read_text().splitlines()]
            selected=next(r for r in rows if r['epoch']==fold['selected_epochs'])
            best_f1=max(rows,key=lambda r:r['validation']['macro_f1'])
            selection_audit.append(dict(variant=name,test_group=fold['test_group'],
                 ce_selected_epoch=fold['selected_epochs'],ce_selected_val_f1=selected['validation']['macro_f1'],
                 best_observed_val_f1_epoch=best_f1['epoch'],best_observed_val_f1=best_f1['validation']['macro_f1']))
            ax.plot([r['epoch'] for r in rows],[r['train']['accuracy'] for r in rows],label='Train')
            ax.plot([r['epoch'] for r in rows],[r['validation']['accuracy'] for r in rows],label='Inner validation')
            ax.axvline(fold['selected_epochs'],color='gray',linestyle=':',label='Selected epoch')
            ax.set_title(f'Test {fold["test_group"]}; validate {fold["validation_group"]}',fontsize=9)
            ax.set_ylim(0,1); ax.set_xlabel('Epoch')
        axes.flat[0].legend(fontsize=7)
        fig.suptitle(f'{name}: training and inner-validation accuracy (outer test scores excluded)')
        fig.savefig(folder/'all_fold_learning_curves.png',dpi=150)
        plt.close(fig)
    table=pd.DataFrame(results)
    pd.DataFrame(selection_audit).to_csv(root/'selection_metric_audit.csv',index=False)
    table.to_csv(root/'comparison.csv',index=False)
    fig,ax=plt.subplots(figsize=(11,5),constrained_layout=True)
    x=np.arange(len(table)); width=.36
    bars=ax.bar(x-width/2,table.accuracy*100,width,label='Held-out accuracy')
    ax.bar_label(bars,fmt='%.1f',fontsize=7)
    bars=ax.bar(x+width/2,table.macro_f1*100,width,label='Held-out macro-F1')
    ax.bar_label(bars,fmt='%.1f',fontsize=7)
    display={'HGB_132D':'HGB\n132D','original_graph_10_epochs_width64':'Original graph\n10-epoch cap',
             'player_only_mean':'Player-only\nmean pooling','player_only_temporal':'Player-only\ntemporal pooling',
             'two_stream_concat':'Two streams\nno exchange','bidirectional':'Bidirectional\nexchange',
             'bidirectional_shuffled':'Bidirectional\nshuffled frames'}
    ax.set_xticks(x,[display.get(name,name) for name in table.variant],fontsize=8)
    ax.set_ylim(0,100); ax.set_ylabel('Percent'); ax.legend()
    ax.set_title('Same 945 clips / eight outer source groups; graph controls use width 32, up to 50 epochs')
    fig.savefig(root/'comparison.png',dpi=180); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(14,8),constrained_layout=True)
    for ax,(name,state) in zip(axes.flat,status.items()):
        rows=[json.loads(line) for line in (root/name/'logs'/'fold_0_selection.jsonl').read_text().splitlines()]
        ax.plot([r['epoch'] for r in rows],[r['train']['log_loss'] for r in rows],label='Train CE')
        ax.plot([r['epoch'] for r in rows],[r['validation']['log_loss'] for r in rows],label='Inner source validation CE')
        ax.set_title(name,fontsize=10); ax.set_xlabel('Epoch'); ax.legend(fontsize=7)
    axes.flat[-1].axis('off')
    fig.suptitle('Learning curves for outer fold 0 (test source (1)); test labels never select epochs')
    fig.savefig(root/'learning_curves.png',dpi=180); plt.close(fig)
    readable=table.copy()
    for column in ('train_accuracy','accuracy','macro_f1','balanced_accuracy'):
        readable[column]=readable[column].map(lambda value:'n/a' if pd.isna(value) else f'{value:.1%}')
    readable['kappa']=readable['kappa'].map(lambda value:f'{value:.3f}')
    lines=['SCENE GRAPH DIAGNOSTICS','',
           'Implementation scope: these results evaluate a lightweight prototype, not the exact PDF reference architecture.',
           'The interaction encoder is an edge MLP plus masked mean pooling; messages are added before GRUs rather than projected/concatenated.',
           'Court landmarks are summarized features, not explicit landmark/zone nodes. The full proposal remains unevaluated.', '',
           'Confirmed implementation/data findings:',
           '- Ball-specific CE and symmetric KL are already reliability-masked per example.',
           '- Input audit: metric distances, court features, velocities and verified identity links are all zero.',
           '- Without a reliable court reference, uniform scaling gives identical graph inputs; absolute spread is unavailable.',
           '- Finite input check passed for every channel in all 945 clips.',
           f'- Mean present players/frame: {audit["mean_players_per_frame"]:.2f}; no-player clips: {audit["clips_without_players"]}.',
           f'- Mixed-label CSVs: {len(integrity["mixed_label_csvs"])}; exact coordinate duplicate groups: {len(integrity["exact_duplicate_coordinate_groups"])} (inspect csv_integrity.json for source IDs).',
           '- All experimental clip lists, targets, source groups and input hashes match the original run.',
           '- HGB predictions are identical to the original 66.2% reference on these 945 clips.',
           f'- Original final checkpoint accuracy on its all-data training set: {original_refit["metrics"]["accuracy"]:.1%}.',
           '  This final refit is not paired with pooled LOVO predictions and cannot measure the fold generalization gap.',
           '', 'Tiny-set training-only diagnostic (32 balanced clips, 300 epochs, no dropout/KL):']
    for name,m in tiny['experiments'].items():
        lines.append(f'- {name}: initial train accuracy {m["initial"]["accuracy"]:.1%}; final {m["final"]["accuracy"]:.1%}.')
    lines += ['This tests memorization, not generalization. Its configuration differs from the original training run.',
              '', 'Paired outer-source evaluation:',readable.to_string(index=False),'',
              'train_accuracy is the mean of overlapping outer-training refits. Other scores pool held-out predictions.',
              'Source key ? is the USA filename group; (plain) is unnumbered videoplayback.',
              'All five new variants have width 32, seed 42, batch size 32, AdamW lr .001, dropout .2, and max 50 epochs.',
              'An inner source chooses the epoch by validation CE, with patience 8; outer test labels do not tune training.',
              'selection_metric_audit.csv compares this choice with the best observed inner-validation macro-F1; it does not retune or replace outer predictions.',
              'The original graph has width 64 and max 10 epochs, so differences from it do not isolate training duration.',
              '', 'Limits / experiments that cannot honestly be completed from these CSVs:',
              '- Per-player identity connections and verified camera-compensated velocities need reliable track metadata.',
              '- Improved court calibration needs source footage and calibration records; no metric coordinates are fabricated.',
              '- Ball availability is a coordinate-presence proxy, not verified detector visibility.',
              '- These variants do not establish annotation reliability or team/venue disjointness.',
              '- The 61.7% historical score uses a different seven-video/1094-clip corpus.',
              '- A fully parameter-matched set encoder, directional/no-KL controls and reannotation remain future work.']
    delta=np.array([r['best_observed_val_f1']-r['ce_selected_val_f1'] for r in selection_audit])
    lines += ['', 'Interpretation and next checks:',
              '- Tiny-set memorization shows that this implementation can learn; it does not validate the original regularized training settings.',
              '- Low training scores and absent verified geometric/motion inputs are consistent with underfitting or information limitations. They do not prove one root cause.',
              '- Missing-ball auxiliary/KL masking is already implemented and tested; class-weighted CE and ball-dropout augmentation are also already present.',
              f'- {int((delta>1e-10).sum())}/{len(delta)} inner selection runs had a higher observed validation macro-F1 at another epoch than the CE-selected epoch.',
              '  This is a validation-criterion diagnostic, not evidence that changing the criterion improves outer-test performance.',
              '- Shuffled and chronological bidirectional results are close in this run; these results do not establish a temporal-order benefit.',
              '- Recover verified per-clip court/track and measured-ball metadata before claiming a calibrated graph evaluation.',
              '- Compare validation macro-F1 epoch selection in a fresh output directory; retain grouped outer tests and avoid tuning on their labels.']
    (root/'diagnostic_report.txt').write_text('\n'.join(lines),encoding='utf-8')
    print(readable.to_string(index=False))


if __name__=='__main__':main()
