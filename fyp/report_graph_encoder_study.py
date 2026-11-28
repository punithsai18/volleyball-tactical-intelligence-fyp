"""Recompute encoder-pilot results and create reviewable diagnostics/figures."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from train_scene_graph import score
from graph_encoder_study import ChannelNormalizer,EncoderStudy
from run_graph_encoder_study import OUT as STUDY,CONFIGS,load_data
from infer_graph_encoder_study import load_encoder

OUT=STUDY.parent


def geometry_control():
    """The global branch can bypass relational learning; control for its input."""
    cache,g=load_data(); y=np.array(cache['labels']); groups=np.array(cache['groups'])
    p=np.zeros((len(y),4)); folds=[]
    for group in sorted(set(groups)):
        train=np.flatnonzero(groups!=group); test=np.flatnonzero(groups==group)
        geo=ChannelNormalizer().fit(g,train).transform(g)['geometry']
        x=torch.cat([geo.mean(1),geo.std(1,unbiased=False)],-1).numpy()
        with threadpool_limits(limits=1):
            model=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,max_bins=32,random_state=42).fit(x[train],y[train])
            p[np.ix_(test,model.classes_)]=model.predict_proba(x[test])
        folds.append(dict(test_group=group,metrics=score(y[test],p[test])))
    table=pd.DataFrame(dict(file=cache['files'],group=groups,target=y))
    for c in range(4): table[f'p{c}']=p[:,c]
    table.to_csv(OUT/'geometry_only_hgb_predictions.csv',index=False)
    (OUT/'geometry_only_hgb.json').write_text(json.dumps(dict(metrics=score(y,p),folds=folds),indent=2))
    return score(y,p)


def main():
    torch.set_num_threads(1)
    cache=torch.load('results/scene_graph_diagnostics/input_cache.pt',weights_only=True)
    (OUT/'data_hashes.json').write_text(json.dumps(cache['hashes'],indent=2))
    y=np.array(cache['labels']); rows=[]; foldrows=[]
    for name in CONFIGS:
        folder=STUDY/name
        if not (folder/'summary.json').exists(): raise RuntimeError('Incomplete experiment: '+name)
        summary=json.loads((folder/'summary.json').read_text()); table=pd.read_csv(folder/'predictions.csv',keep_default_na=False)
        assert table.file.tolist()==cache['files'] and table.target.tolist()==cache['labels'] and table.group.tolist()==cache['groups']
        for model,reported in summary['metrics'].items():
            p=table[[f'{model}_p{c}' for c in range(4)]].to_numpy()
            measured=score(y,p)
            for key in ('accuracy','macro_f1','log_loss'):
                if not np.isclose(measured[key],reported[key]): raise ValueError('Prediction/metric disagreement')
            rows.append(dict(variant=name,model=model,accuracy=measured['accuracy'],macro_f1=measured['macro_f1'],
                             parameters=summary['parameters'] if model in ('graph','mlp') else None))
        folds=json.loads((folder/'folds.json').read_text())
        fig,axes=plt.subplots(2,4,figsize=(15,7)); cms,caxes=plt.subplots(2,4,figsize=(14,7))
        for n,(fold,ax,cax) in enumerate(zip(folds,axes.flat,caxes.flat)):
            group=fold['test_group']; subset=table[table.group==group]
            model='mlp' if name.startswith('mlp') else 'graph'
            pred=subset[model+'_prediction'].to_numpy(int); truth=subset.target.to_numpy(int)
            counts=np.bincount(pred,minlength=4)
            cm=np.zeros((4,4),int); np.add.at(cm,(truth,pred),1)
            foldrow=dict(variant=name,group=group,selected_epochs=fold['selected_epochs'],
                train_accuracy=fold['outer_train']['accuracy'],validation_macro_f1=fold['selected_validation']['macro_f1'],
                accuracy=fold['metrics'][model]['accuracy'],macro_f1=fold['metrics'][model]['macro_f1'],
                predicted_counts=json.dumps(counts.tolist()),predicted_classes=int((counts>0).sum()),
                dominant_prediction_share=float(counts.max()/len(pred)))
            foldrow.update({f'predicted_frequency_{c}':float(counts[c]/len(pred)) for c in range(4)})
            foldrow.update({f'true_frequency_{c}':float((truth==c).mean()) for c in range(4)})
            foldrow.update({f'recall_{c}':fold['metrics'][model]['per_class_recall'][c] for c in range(4)})
            foldrows.append(foldrow)
            history=[json.loads(line) for line in (folder/'logs'/f'fold_{n}_selection.jsonl').read_text().splitlines()]
            ax.plot([h['epoch'] for h in history],[h['train']['accuracy'] for h in history],label='Train accuracy')
            ax.plot([h['epoch'] for h in history],[h['validation']['macro_f1'] for h in history],label='Inner val macro-F1')
            ax.axvline(fold['selected_epochs'],color='gray',linestyle=':'); ax.set_ylim(0,1); ax.set_title(group)
            cax.imshow(cm,cmap='Blues'); cax.set_title(group+' '+str(counts.tolist()))
            cax.set_xlabel('Predicted'); cax.set_ylabel('True')
            for a in range(4):
                for b in range(4): cax.text(b,a,str(cm[a,b]),ha='center',va='center')
        axes.flat[0].legend(fontsize=7); fig.suptitle(name+' — selection curves'); fig.tight_layout()
        fig.savefig(OUT/(name+'_learning_curves.png'),dpi=130); plt.close(fig)
        cms.suptitle(name+' — class order CA/CD/DS/SB'); cms.tight_layout()
        cms.savefig(OUT/(name+'_confusions.png'),dpi=130); plt.close(cms)
    geometry=geometry_control()
    rows.append(dict(variant='geometry_only',model='hgb',accuracy=geometry['accuracy'],macro_f1=geometry['macro_f1']))
    # Optional pooling selection uses inner validation log-loss only, never
    # outer scores. All three candidates share the same inner source split.
    candidates=['mean_geometry','attention_geometry','meanmax_geometry']
    selected_probs=np.zeros((len(y),4)); selections=[]
    for n,group in enumerate(sorted(set(cache['groups']))):
        losses={name:json.loads((STUDY/name/'folds.json').read_text())[n]['selected_validation']['log_loss'] for name in candidates}
        chosen=min(candidates,key=lambda name:(losses[name],name))
        table=pd.read_csv(STUDY/chosen/'predictions.csv',keep_default_na=False)
        idx=np.flatnonzero(np.array(cache['groups'])==group)
        selected_probs[idx]=table.iloc[idx][[f'graph_p{c}' for c in range(4)]].to_numpy()
        selections.append(dict(test_group=group,chosen=chosen,inner_validation_log_losses=losses))
    nested=score(y,selected_probs)
    rows.append(dict(variant='inner_selected_pooling',model='graph',accuracy=nested['accuracy'],macro_f1=nested['macro_f1']))
    (OUT/'inner_pooling_selection.json').write_text(json.dumps(dict(metrics=nested,folds=selections),indent=2))
    metrics=pd.DataFrame(rows); metrics.to_csv(OUT/'encoder_metrics.csv',index=False)
    pd.DataFrame(foldrows).to_csv(OUT/'encoder_fold_metrics.csv',index=False)
    direct=metrics[(metrics.model.isin(['graph','mlp'])) | (metrics.variant=='geometry_only')]
    fig,ax=plt.subplots(figsize=(11,5)); x=np.arange(len(direct))
    ax.bar(x-.18,direct.accuracy*100,.36,label='Accuracy'); ax.bar(x+.18,direct.macro_f1*100,.36,label='Macro-F1')
    ax.set_xticks(x,direct.variant,rotation=25,ha='right'); ax.set_ylabel('%'); ax.set_ylim(0,100); ax.legend()
    ax.set_title('Encoder pilot: 945 clips, eight filename-derived source folds, seed 42')
    fig.tight_layout(); fig.savefig(OUT/'encoder_comparison.png',dpi=160); plt.close(fig)
    sensitivity=pd.read_csv(OUT/'sensitivity.csv'); old=pd.read_csv(OUT/'fold_class_concentration.csv')
    lines=['ENCODER STUDY — exploratory seed-42 pilot',
        '945 clips; eight filename-derived source groups. Venue/team independence is not verified.',
        '', 'Measured held-out predictions (accuracy / macro-F1):']
    for row in rows: lines.append('%s / %s: %.1f%% / %.1f%%'%(row['variant'],row['model'],100*row['accuracy'],100*row['macro_f1']))
    lines+=['','REPRESENTATION TRACE',
        'One real clip, legacy final all-data checkpoint; this is a diagnostic, never a held-out representation probe.',
        'A single-frame, single-slot shift of 25% horizontal source extent produced these relative L2 changes:']
    for _,row in sensitivity[sensitivity.perturbation=='single_slot_x_shift_0.25_extent'].iterrows():
        lines.append('%s: %.4f%%'%(row.stage,100*row.relative_l2))
    lines+=['Sensitivity attenuates downstream for this perturbation. This alone does not identify a bug or useful-information loss.',
        'Common translation/scale are invariant by construction. Slot permutation is invariant within numerical tolerance.',
        'Frame reversal changes a prediction, but this is not evidence of a held-out temporal-order benefit.',
        'A synthetic counterexample test confirms that direction-only uncalibrated inputs can be identical for two collinear formations with different spacing ratios. The new geometry distinguishes them. This is a representational limitation, not an observed labelled-data error or an explanation of the HGB/graph gap by itself.',
        '', 'LEGACY FOLD AUDIT',
        '%d / %d folds predict at most two classes; %d / %d have a dominant predicted-class share >=80%%.'%
        ((old.predicted_classes<=2).sum(),len(old),(old.dominant_prediction_share>=.8).sum(),len(old)),
        'Threshold is descriptive, not a confirmed collapse diagnosis. True class distributions are recorded alongside predictions.',
        '%d / %d legacy folds select at most three epochs; epoch selection uses inner log-loss, not macro-F1.'%
        ((old.selected_epochs<=3).sum(),len(old)),
        'Legacy folds selecting <=3 epochs average %.1f%% held-out macro-F1 and %.1f%% dominant prediction share; others average %.1f%% and %.1f%%. This association is confounded by source and seed, not a causal selection-criterion result.'%
        (100*old.loc[old.selected_epochs<=3,'heldout_macro_f1'].mean(),100*old.loc[old.selected_epochs<=3,'dominant_prediction_share'].mean(),
         100*old.loc[old.selected_epochs>3,'heldout_macro_f1'].mean(),100*old.loc[old.selected_epochs>3,'dominant_prediction_share'].mean()),
        'fold_details.json contains every confusion matrix; fold_class_concentration.csv contains train accuracy, inner validation F1 and class frequencies.',
        'At legacy seed42, source (plain) accuracy is 10.0% for both graph configurations (one predicted class), versus 65.4% for matched graph-input HGB (all four classes predicted). This does not identify a unique cause.',
        '', 'CONTROLS AND LIMITATIONS',
        'All graph pilot variants: W32, seed42, B32, max50 epochs, train-only inner log-loss selection/patience8, dropout0.2, AdamW lr0.001/wd0.0001, class-weighted loss, same grouped splits.',
        'Ball dropout fixed to ZERO in all pilot variants to avoid dropping PB evidence while retaining it in geometry summaries. Legacy experiments used 0.15.',
        'Shared masked channel normalization is fitted on inner training groups during selection, then refitted on outer training groups.',
        'MLPs use the same transformed channels, training-only constant-column filtering, hidden16, no extra per-index scaler; parameter counts differ from graphs.',
        'MLPs optimize main weighted cross-entropy only. Graphs retain weighted main/auxiliary cross-entropies and reliability-masked KL; this is not an identical-loss or parameter-matched MLP/graph comparison.',
        'Geometry-enabled MLP retains all 29x12 standardized geometry channels; the graph global branch compresses them to 24 mean/std features. Geometry-only HGB uses the same 24-feature summary as that branch.',
        'Geometry: pair-separation/spread ratios and relative ball position using a clip median maximum player separation. This is heuristic normalization, not verified camera/court registration.',
        'Clip-derived scale cannot recover absolute cross-clip spacing relative to a fixed court. Camera changes may still affect these ratios.',
        'No inferred velocities, interpolated detections or physical identities added. Missing values remain masked.',
        'Ball availability remains a finite-coordinate proxy; CSVs do not supply independently verified detector confidence or measured-versus-predicted provenance.',
        'Every pooling variant has identical allocated parameters/initialization. Attention query is inactive for mean/meanmax; active parameter counts therefore differ.',
        'Common projected pool and global branch are present in every pilot graph, so the pilot mean is not the old mean architecture.',
        'Geometry-disabled branch receives zero input. Global geometry can bypass the graph; gains must not be credited automatically to relational learning.',
        'HGB probes are trained and evaluated with outer-training-only graph encoders; the all-data checkpoint is never used for cross-validation probes.',
        'Probe HGB settings fixed: max_iter100, max_leaf_nodes15, max_bins32. Probe differences can reflect classifier/optimization as well as compression.',
        'Spatial probes flatten per-frame relation/interaction pools before stream GRUs; fused probes include the optional global geometry branch. They are not information-identical when geometry is enabled.',
        'Single seed, exploratory pooling comparisons. Do not choose a pooling variant on these outer results then describe its test score as unbiased model selection.',
        'inner_selected_pooling selects among the three geometry-enabled pools independently per fold using inner validation log-loss only; candidate scores and choices are saved.',
        'Exchange is fixed OFF: no more-complex exchange module was added; no new cross-stream benefit claim.',
        'Full manuscript architecture remains distinct from both evaluated prototypes. Reliable calibration/identity experiment is still pending.']
    base=metrics[metrics.variant=='mean_no_geometry'].set_index('model')
    with_geo=metrics[(metrics.variant=='mean_geometry')&(metrics.model=='graph')].iloc[0]
    lines+=['','INTERPRETATION OF THE COMPLETED PILOT',
        'Mean-pooling geometry addition changes accuracy by %+.1f and macro-F1 by %+.1f percentage points, with all other pilot graph settings fixed.'%
        (100*(with_geo.accuracy-base.loc['graph','accuracy']),100*(with_geo.macro_f1-base.loc['graph','macro_f1'])),
        'For mean without geometry, spatial-pool HGB exceeds the graph head by %.1f accuracy and %.1f macro-F1 points.'%
        (100*(base.loc['spatial_hgb_probe','accuracy']-base.loc['graph','accuracy']),
         100*(base.loc['spatial_hgb_probe','macro_f1']-base.loc['graph','macro_f1'])),
        'Spatial-pool HGB exceeds final-embedding HGB by %.1f accuracy and %.1f macro-F1 points.'%
        (100*(base.loc['spatial_hgb_probe','accuracy']-base.loc['fused_hgb_probe','accuracy']),
         100*(base.loc['spatial_hgb_probe','macro_f1']-base.loc['fused_hgb_probe','macro_f1'])),
        'The learned spatial pools retain useful signal. Later temporal/fusion encoding and the classifier/selection procedure warrant targeted investigation.',
        'This does not isolate a unique faulty layer: HGB capacity, feature dimensions, objectives and optimization also differ. It does not establish temporal-order benefit.',
        'An untrained-encoder probe control is not included; probe results alone do not show that supervised encoder training is necessary for the useful featurization.',
        'Legacy-vs-pilot improvements cannot be assigned to normalization alone: common projected pooling, global-branch parameterization and ball augmentation also changed.',
        'Repeat robust encoder selection and exchange controls across seeds before making a performance-contribution claim. No automatic deployment winner is selected from outer scores.']
    if (OUT/'new_encoder_sensitivity.csv').exists():
        new=pd.read_csv(OUT/'new_encoder_sensitivity.csv')
        lines+=['','NEW ENCODER HELD-OUT CLIP TRACE',
                'Both fold0 mean encoders traced one source-(1) clip excluded from their training files.',
                'A single observed slot in one frame was shifted by 25% of source horizontal extent; no synthetic class label is asserted.']
        for _,row in new[new.stage=='final_embedding'].iterrows():
            lines.append('%s final embedding relative L2: %.3f%%'%(row.variant,100*row.relative_l2))
        lines+=['Different trained encoders can have different sensitivity. This single trace does not establish a general accuracy gain.']
    (OUT/'encoder_report.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    tex=['% Include-ready supplementary pilot; does not modify the original PDF.',
         '\\subsection{Encoder diagnostics and exploratory pooling study}',
         'The eight groups are filename-derived source groups; venue and team independence have not been independently audited.',
         'A real-clip perturbation trace and per-fold confusion matrices were inspected. A single-frame slot displacement changed the legacy embedding, with sensitivity attenuating downstream; this does not establish a causal explanation for the accuracy gap.',
         'A separate seed-42 encoder pilot compared projected mean, attention and mean-plus-max pooling with train-fitted channel normalization and optional uncalibrated geometry ratios. No verified motion or identity features were introduced. Exchange was disabled throughout.',
         '\\begin{center}\\small\\begin{tabular}{lrr}',
         'Variant & Accuracy (\\%) & Macro-F1 (\\%) \\\\', '\\hline']
    for _,row in direct.iterrows(): tex.append('%s & %.1f & %.1f \\\\'%(row.variant.replace('_',' '),row.accuracy*100,row.macro_f1*100))
    tex+=['\\end{tabular}\\end{center}',
          'For the no-geometry mean encoder, HGB on pre-stream-GRU spatial pools reached %.1f\\%% accuracy and %.1f\\%% macro-F1; HGB on the final embedding reached %.1f\\%% and %.1f\\%%. The graph head reached %.1f\\%% and %.1f\\%%. These probes used outer-training-only encoders. They show that useful signal remains in the spatial pools, while differences in representation dimension, learner capacity, objectives and optimization prevent attributing the gap to one module.'%
          (100*base.loc['spatial_hgb_probe','accuracy'],100*base.loc['spatial_hgb_probe','macro_f1'],
           100*base.loc['fused_hgb_probe','accuracy'],100*base.loc['fused_hgb_probe','macro_f1'],
           100*base.loc['graph','accuracy'],100*base.loc['graph','macro_f1']),
          'These are single-seed exploratory results, not uncertainty estimates or a consistent communication benefit. Global geometry can bypass relational encoding. Fold-specific representation probes use encoders fitted only on outer training groups. The pilot introduces a common projected pooling layer and disables ball dropout in all variants, and should therefore be distinguished from the legacy prototype and the full proposed architecture.']
    Path('app/graph_encoder_study_discussion.tex').write_text('\n'.join(tex)+'\n')
    # Independently reload every held-out encoder and reproduce its predictions.
    _,raw_graph=load_data(); checks=[]
    expected_stats={group:ChannelNormalizer().fit(raw_graph,np.flatnonzero(np.array(cache['groups'])!=group)).stats
                    for group in sorted(set(cache['groups']))}
    for name in CONFIGS:
        if name.startswith('mlp'): continue
        folder=STUDY/name
        table=pd.read_csv(folder/'predictions.csv',keep_default_na=False)
        for n,group in enumerate(sorted(set(cache['groups']))):
            _,_,checkpoint=load_encoder(folder/f'fold_{n}.pt')
            expected={file for file,g in zip(cache['files'],cache['groups']) if g!=group}
            if set(checkpoint['train_files'])!=expected or checkpoint['test_group']!=group:
                raise ValueError('Encoder train/test provenance mismatch')
            normalizer=ChannelNormalizer(); normalizer.stats=checkpoint['normalization']
            for key,(mean,std) in expected_stats[group].items():
                torch.testing.assert_close(normalizer.stats[key][0],mean,atol=0,rtol=0)
                torch.testing.assert_close(normalizer.stats[key][1],std,atol=0,rtol=0)
            model=EncoderStudy(**checkpoint['config']); model.load_state_dict(checkpoint['state_dict']); model.eval()
            idx=np.flatnonzero(np.array(cache['groups'])==group)
            transformed=normalizer.transform({k:v[idx] for k,v in raw_graph.items()})
            with torch.no_grad(): predicted=model(transformed)[0].softmax(-1).numpy()
            saved=table.iloc[idx][[f'graph_p{c}' for c in range(4)]].to_numpy()
            np.testing.assert_allclose(predicted,saved,atol=2e-6,rtol=1e-5)
            checks.append(dict(variant=name,group=group,train_files=len(expected),test_files=len(idx),
                               normalization_matches_outer_train=True,max_probability_error=float(np.max(np.abs(predicted-saved)))))
    import hashlib
    import sklearn
    manifest=dict(checkpoint_checks=checks,torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,
                  artifacts={str(path.relative_to(OUT)):hashlib.sha256(path.read_bytes()).hexdigest()
                             for path in STUDY.rglob('*') if path.is_file() and path.suffix in ('.json','.csv','.pt','.jsonl')})
    (OUT/'verification.json').write_text(json.dumps(manifest,indent=2))
    print('\n'.join(lines[:len(rows)+5]))


if __name__=='__main__': main()
