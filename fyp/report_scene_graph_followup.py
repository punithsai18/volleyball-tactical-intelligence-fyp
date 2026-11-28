"""Verify matched-input / paired-seed results and prepare a paper supplement."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def verify(frame,model,metrics,reference):
    for column in ('file','group','target'):
        assert frame[column].tolist()==reference[column].tolist(),f'Mismatched {column}'
    pred=frame[model+'_prediction'].to_numpy(); y=frame.target.to_numpy()
    assert np.isclose((pred==y).mean(),metrics['accuracy'])
    assert np.isclose(f1_score(y,pred,labels=range(4),average='macro',zero_division=0),metrics['macro_f1'])


def recall_row(model,seed,metrics):
    cm=np.asarray(metrics['confusion_matrix'])
    recall=np.diag(cm)/np.maximum(cm.sum(1),1)
    return dict(model=model,seed=seed,**{'recall_'+name:float(recall[i]) for i,name in
                enumerate(('attack','defense','delayed_support','spacing_breakdown'))})


def graph_curves(folder,destination,title):
    details=json.loads((folder/'folds.json').read_text())
    fig,axes=plt.subplots(2,4,figsize=(14,6),sharey=True,constrained_layout=True)
    for number,(ax,fold) in enumerate(zip(axes.flat,details)):
        history=[json.loads(line) for line in (folder/'logs'/f'fold_{number}_selection.jsonl').read_text().splitlines()]
        ax.plot([r['epoch'] for r in history],[r['train']['accuracy'] for r in history],label='Train')
        ax.plot([r['epoch'] for r in history],[r['validation']['accuracy'] for r in history],label='Inner validation')
        ax.axvline(fold['selected_epochs'],color='gray',linestyle=':')
        ax.set_title('Test source '+fold['test_group'],fontsize=9)
        ax.set_ylim(0,1); ax.set_xlabel('Epoch')
    axes.flat[0].legend(fontsize=7)
    fig.suptitle(title+'; outer test labels do not select epochs')
    fig.savefig(destination,dpi=150); plt.close(fig)


def main():
    root=Path('results/scene_graph_followup')
    reference=pd.read_csv('results/scene_graph/predictions.csv')
    hashes=json.loads(Path('results/scene_graph/data_hashes.json').read_text())
    matched=json.loads((root/'matched_inputs/summary.json').read_text())
    multi=json.loads((root/'multiseed/summary.json').read_text())
    inventory=json.loads((root/'evidence_inventory.json').read_text())
    assert multi['complete'] and len(multi['records'])==6
    assert len(matched['results'])==12
    assert json.loads((root/'matched_inputs/data_hashes.json').read_text())==hashes
    rows=[]; folds=[]; class_rows=[]
    for result in matched['results']:
        frame=pd.read_csv(root/'matched_inputs'/f'predictions_seed{result["seed"]}.csv')
        verify(frame,result['model'],result['metrics'],reference)
        class_rows.append(recall_row(result['model'],result['seed'],result['metrics']))
        learner,representation=result['model'].split('_',1)
        for fold in json.loads((root/'matched_inputs'/f'folds_seed{result["seed"]}.json').read_text()):
            metrics=fold['metrics'][result['model']]
            folds.append(dict(model=result['model'],seed=result['seed'],source=fold['test_group'],
                validation_group=fold['validation_group'],train_accuracy=fold['representations'][representation][learner+'_train']['accuracy'],
                ball_available_proxy=fold['ball_available_proxy'],
                **{k:metrics[k] for k in ('accuracy','macro_f1','per_class_recall')}))
        rows.append(dict(model=result['model'],seed=result['seed'],**{k:result['metrics'][k] for k in
                         ('accuracy','macro_f1','balanced_accuracy','kappa')}))
    for result in multi['records']:
        folder=Path(result['path'])
        assert json.loads((folder/'data_hashes.json').read_text())==hashes
        frame=pd.read_csv(folder/'predictions.csv')
        verify(frame,'graph',result['metrics'],reference)
        class_rows.append(recall_row('graph_'+result['exchange'],result['seed'],result['metrics']))
        graph_curves(folder,root/'multiseed'/f'curves_{result["exchange"]}_seed{result["seed"]}.png',
                     f'Exchange={result["exchange"]}, seed={result["seed"]}')
        for fold in json.loads((folder/'folds.json').read_text()):
            metrics=fold['metrics']['graph']
            folds.append(dict(model='graph_'+result['exchange'],seed=result['seed'],source=fold['test_group'],
                 validation_group=fold['validation_group'],train_accuracy=fold['outer_train']['accuracy'],
                 ball_available_proxy=fold['ball_available'],
                 **{k:metrics[k] for k in ('accuracy','macro_f1','per_class_recall')}))
        rows.append(dict(model='graph_'+result['exchange'],seed=result['seed'],**{k:result['metrics'][k] for k in
                         ('accuracy','macro_f1','balanced_accuracy','kappa')}))
    table=pd.DataFrame(rows).sort_values(['model','seed'])
    assert set(table.seed)=={7,42,123}
    assert table.groupby('model').size().eq(3).all()
    table.to_csv(root/'results_by_seed.csv',index=False)
    pd.DataFrame(class_rows).to_csv(root/'class_recall_by_seed.csv',index=False)
    fold_table=pd.DataFrame(folds)
    assert fold_table.groupby(['model','seed']).source.nunique().eq(8).all()
    assert fold_table.groupby('source').validation_group.nunique().eq(1).all()
    for index,name in enumerate(('attack','defense','delayed_support','spacing_breakdown')):
        fold_table['recall_'+name]=fold_table.per_class_recall.map(lambda values:values[index])
    fold_table.drop(columns='per_class_recall').to_csv(root/'fold_metrics.csv',index=False)
    grouped=table.groupby('model')[['accuracy','macro_f1','balanced_accuracy']].agg(['mean','std'])
    grouped.to_csv(root/'mean_std.csv')
    order=['hgb_engineered','hgb_graph','mlp_engineered','mlp_graph','graph_none','graph_both']
    fig,ax=plt.subplots(figsize=(11,5),constrained_layout=True)
    x=np.arange(len(order)); width=.36
    for offset,metric,label in [(-width/2,'accuracy','Accuracy'),(width/2,'macro_f1','Macro-F1')]:
        values=[100*grouped.loc[m,(metric,'mean')] for m in order]
        error=[100*grouped.loc[m,(metric,'std')] for m in order]
        bars=ax.bar(x+offset,values,width,yerr=error,capsize=3,label=label)
        ax.bar_label(bars,fmt='%.1f',fontsize=8,padding=3)
    ax.set_xticks(x,['HGB\nengineered','HGB\ngraph inputs','MLP\nengineered','MLP\ngraph inputs','Graph\nno exchange','Graph\nbidirectional'])
    ax.set_ylim(0,100); ax.set_ylabel('Percent'); ax.legend()
    ax.set_title('945 clips / eight groups; mean and sample SD across seeds 7, 42, 123')
    fig.savefig(root/'matched_input_comparison.png',dpi=180); plt.close(fig)
    paired=table[table.model.str.startswith('graph_')].pivot(index='seed',columns='model',values='macro_f1')
    paired['both_minus_none']=paired.graph_both-paired.graph_none
    paired.to_csv(root/'paired_exchange_macro_f1.csv')
    delta_mean=paired.both_minus_none.mean()
    delta_sd=paired.both_minus_none.std()
    positive=int((paired.both_minus_none>0).sum())
    names={'hgb_graph':'HGB: graph-available tensors','hgb_engineered':'HGB: engineered 132D',
           'mlp_graph':'MLP: graph-available tensors','mlp_engineered':'MLP: engineered 132D',
           'graph_none':'Graph: no exchange','graph_both':'Graph: bidirectional exchange'}
    tex_names={'hgb_graph':'HGB, graph inputs','hgb_engineered':'HGB, 132D',
               'mlp_graph':'MLP, graph inputs','mlp_engineered':'MLP, 132D',
               'graph_none':'Prototype, none','graph_both':'Prototype, exchange'}
    lines=['FOLLOW-UP: INFORMATION-MATCHED BASELINES AND PAIRED RANDOM SEEDS','',
           '945 clips; eight filename-derived outer source groups; seeds 7, 42, 123.',
           'All result CSV metrics, clip lists, labels, groups and source hashes verified.',
           'Mean +/- sample standard deviation below describes THREE RANDOM SEEDS, not a confidence interval or independent-video uncertainty.',
           '', 'Model                                  Accuracy               Macro-F1']
    tex_rows=[]
    for model in names:
        a=grouped.loc[model,('accuracy','mean')]; a_sd=grouped.loc[model,('accuracy','std')]
        f=grouped.loc[model,('macro_f1','mean')]; f_sd=grouped.loc[model,('macro_f1','std')]
        lines.append(f'{names[model]:38s} {a:6.1%} +/- {a_sd:5.1%}      {f:6.1%} +/- {f_sd:5.1%}')
        tex_rows.append(f'{tex_names[model]} & ${100*a:.1f} \\pm {100*a_sd:.1f}$ & ${100*f:.1f} \\pm {100*f_sd:.1f}$ \\\\')
    lines+=['', 'Controlled settings:',
        f'- Both HGB representations: identical fixed settings {matched["hgb_settings"]}; no tuning on outer test labels.',
        '- These small-tree HGB controls differ from the original 66.2% / 49.4% reference; compare the paired HGB controls to assess representation.',
        '- Both MLP representations: one 16-unit hidden layer, dropout .2, AdamW lr .001, weight decay .0001, weighted CE, batch 32, max 50 epochs, patience 8 on inner-source validation CE.',
        '- Graph exchange comparison: width 32, identical two-stream architecture and optimization, same max 50 epochs and inner-source splits; only exchange setting and random seed vary.',
        '- Seed 42 graph results reuse the already verified diagnostic run; seeds 7 and 123 are newly trained.',
        '- Every inner scaler and constant-column filter is fitted on its training groups; outer refits fit fresh preprocessing on the outer-training groups.',
        '', 'Input information and representation:',
        '- Implementation scope: lightweight prototype, not the exact PDF reference. HOI is an edge MLP plus masked mean pooling; lagged messages are added rather than projected/concatenated; court landmarks are summarized instead of explicit landmark/zone nodes.',
        '- Paired-seed controls hold THIS prototype fixed; they do not measure the full proposed reference architecture.',
        f'- Graph-available flat input dimension: {matched["input_dim"]}. All node/edge features and masks are retained after deterministic node sorting; frame order is retained.',
        '- No raw positions, inferred identities, gap filling or additional kinematics are supplied to the graph-available controls.',
        '- Canonicalization is permutation-invariant for this identity-link-absent corpus. It rejects verified identity links rather than silently dropping their semantics.',
        '- HGB132D derives features from the same raw CSVs using recover_identity, interpolation, length/speed ratios, and temporal z-score statistics. These motion estimates are heuristic, not verified identities or calibrated measurements.',
        '- MLP input sizes and parameter counts differ by representation. Architectures are not parameter-matched; these experiments do not identify a unique causal explanation for performance.',
        '- The matched-input learners demonstrate that the current graph tensors contain predictive information; absence of verified metadata does not make those tensors uninformative.',
        '', 'Paired macro-F1 differences (bidirectional minus no exchange):',paired.to_string(),
        f'Mean paired difference: {100*delta_mean:+.1f} percentage points; sample SD {100*delta_sd:.1f}; positive in {positive}/{len(paired)} seeds.',
        'These repeats measure seed variability on the same groups, not independence across new matches or evidence of temporal/causal reasoning.',
        '', 'Available evidence for metadata restoration:',
        f'- {inventory["annotations_aligned"]}/945 clip filenames and target labels align with fyp/labels.csv; evidence_manifest.csv records source times.',
        f'- Source files found at expected locations: {inventory["source_videos_found_in_expected_locations"]}.',
        '- Extraction provenance explicitly records court_coords=linear, not verified per-clip homography.',
        f'- Static court labels exist for {inventory["static_court_candidates"]} clip source names, but do not verify each clip camera registration.',
        f'- The single-source 15-minute render cache temporally covers {inventory["partial_render_cache_candidates"]} candidate clips. Coverage is not verification of tracking, calibration or exact detection parity.',
        '- Cached box IDs are display slots, not independently verified player identities. The ball prediction flag is available only for this partial source.',
        '- The requested reliable-metadata versus masked-metadata graph experiment remains unperformed; no metadata values were invented.',
        '', 'Research interpretation:',
        '- The historical 61.7% result uses 1094 clips and seven sources; the 66.2% reference uses this separate 945-clip/eight-source benchmark.',
        '- Initial graph controls did not outperform the engineered HGB reference. The seed-42 order shuffle gave nearly identical macro-F1 (31.2% versus 31.5%).',
        '- These results do not establish successful temporal or causal reasoning, or show that graphs are inherently unsuitable for volleyball.',
        '- The benchmark has few source groups, unverified team/venue independence and unaudited human label reliability. Repeated seeds do not address those limitations.']
    (root/'followup_report.txt').write_text('\n'.join(lines),encoding='utf-8')
    tex=r'''% Include-ready discussion supplement; does not replace the historical manuscript.
% Integration also requires updating abstract/figure status from "untested"
% to "legacy-input prototype evaluated; calibrated proposal still untested".
\section{Additional source-disjoint graph evaluation}
The evaluated implementation is a lightweight prototype, not a verbatim
implementation of the proposed reference. The interaction stream uses an edge
MLP and masked mean pooling, lagged messages are added before the GRUs rather
than separately projected and concatenated, and court landmarks are summarized
as player features instead of explicit landmark/zone nodes. These results
therefore apply to this prototype and do not evaluate the complete proposal.

The following experiments use a separate corpus of 945 labeled clips from eight
source groups. They are not a re-evaluation of the historical 1,094-clip,
seven-video result. On the 945-clip corpus the engineered-feature HGB reference
achieved 66.2\% accuracy and 49.4\% macro-F1. Initial graph experiments did not
outperform this reference. At seed 42, bidirectional exchange achieved 37.7\%
accuracy and 31.5\% macro-F1; shuffling frame order yielded 38.4\% and 31.2\%,
respectively. These results do not establish a benefit from temporal order.

The graph implementation functions and can memorize a small training subset,
but the stored inputs lack verified per-clip calibration and temporal identity
information. Its metric, velocity, court-reference and verified identity-link
channels were masked. By comparison, the 132-dimensional engineered descriptor
uses heuristic identity recovery, interpolation and kinematic summaries. These
derived quantities should not be described as verified measurements.

To investigate representation and architecture effects, HGB and a small MLP
were trained on both engineered descriptors and canonicalized graph-available
tensors. Graph-available controls retain node and edge features, observation
masks and frame order without adding raw-coordinate or inferred-motion cues.
No-exchange and bidirectional graphs were also compared at fixed hidden width,
optimization settings and grouped splits across seeds 7, 42 and 123. Epochs
were selected only within the outer training groups.

\begin{center}
\small
\begin{tabular}{lrr}
Model & Accuracy (\%) & Macro-F1 (\%) \\
\hline
'''+ '\n'.join(tex_rows)+r'''
\end{tabular}
\end{center}
Values are means and sample standard deviations across three random seeds,
not confidence intervals. The paired HGB controls use identical small-tree
settings on both representations and differ from the original HGB reference.
The MLP architectures are not parameter-matched across input dimensions.
The matched-input controls show that the current graph tensors retain
predictive information. Missing verified metadata is an evidence limitation;
it does not by itself establish why the neural graph underperforms another
learner on the same available information.

'''+f'Across seeds, the paired macro-F1 difference (exchange minus no exchange) averaged {100*delta_mean:+.1f} percentage points (sample SD {100*delta_sd:.1f}); it was positive in {positive} of {len(paired)} seeds. '+r'''
These repeats do not establish an ordering benefit; the frame-shuffle control
was evaluated at seed 42 only.

Static court labels and a partial single-source render cache are available,
but they do not verify calibration or identity continuity for all eight
sources. A controlled reliable-metadata versus missing-metadata graph
comparison therefore remains pending. These findings do not show that graph
representations or bidirectional exchange are inherently unsuitable for
volleyball; they limit the claims supported by this implementation and corpus.
Successful temporal or causal reasoning is not claimed. Stronger conclusions
require verified geometric and tracking evidence, reliable annotation, and
evaluation across more independent matches and venues.
'''
    Path('app/graph_evaluation_discussion.tex').write_text(tex,encoding='utf-8')
    print('\n'.join(lines[:15]))


if __name__=='__main__':main()
