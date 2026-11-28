"""Real-clip representation trace and descriptive audit of all existing folds.

The final all-data checkpoint is used for sensitivity diagnostics only, never
for a held-out embedding probe. Slots are not verified physical identities.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from features import raw_frame_to_arrays
from scene_graph import graph_inputs, load_graph_checkpoint

OUT=Path('results/scene_graph_encoder')


def trace(model, graph):
    stages={}
    handles=[]
    def hook(name):
        def capture(module, args, output):
            value=output[0] if isinstance(output,tuple) else output
            stages[name]=value.detach().cpu().numpy()
        return capture
    for name,module in [('node_projection',model.nodes),('edge_layer_1',model.layers[0]),
                        ('edge_layer_2',model.layers[1]),('edge_messages_1',model.layers[0].message),
                        ('edge_messages_2',model.layers[1].message),('node_reset_gru',model.temporal_node),
                        ('interaction_messages',model.interaction),('relation_temporal',model.rtime),
                        ('interaction_temporal',model.itime)]:
        handles.append(module.register_forward_hook(hook(name)))
    def before(name):
        def capture(module,args): stages[name]=args[0].detach().cpu().numpy()
        return capture
    for name,module in [('relation_pool_after_exchange',model.rtime),
                        ('interaction_pool_after_exchange',model.itime),('final_embedding',model.head)]:
        handles.append(module.register_forward_pre_hook(before(name)))
    try:
        with torch.no_grad():
            logits=model({k:v.unsqueeze(0) for k,v in graph.items()})[0]
        stages['probabilities']=logits.softmax(-1).numpy()
        stages['logits']=logits.numpy()
    finally:
        for h in handles: h.remove()
    return stages


def representation():
    torch.set_num_threads(1)
    cache=torch.load('results/scene_graph_diagnostics/input_cache.pt',weights_only=True)
    file=cache['files'][0]
    frame=pd.read_csv(Path('training_csv_v4')/file)
    cols=['ball_x','ball_y']+[f'p{i}_{a}' for i in range(1,7) for a in ('x','y')]
    raw=frame[cols].to_numpy(float)
    raw=raw[np.round(np.linspace(0,len(raw)-1,29)).astype(int)]
    players,ball=raw_frame_to_arrays(raw)
    base=graph_inputs(players,ball)
    for key in base:
        if not torch.equal(base[key],cache['g'][key][0]): raise ValueError('Raw/cache disagreement')
    model,classes=load_graph_checkpoint('results/scene_graph_diagnostics/bidirectional/player_graph.pt')
    baseline=trace(model,base)
    arrays={'raw':raw,**{'input_'+k:v.numpy() for k,v in base.items()},**baseline}
    np.savez_compressed(OUT/'real_clip_trace.npz',**arrays)
    pd.DataFrame(raw,columns=cols).to_csv(OUT/'real_clip_raw.csv',index=False)
    variants={}
    valid=np.isfinite(players).all(-1)
    t,slot=np.argwhere(valid)[len(np.argwhere(valid))//2]
    # Relative perturbation in original coordinate units, never claimed metres.
    extent=np.nanmax(players.reshape(-1,2),axis=0)-np.nanmin(players.reshape(-1,2),axis=0)
    for fraction in (.05,.25):
        p=players.copy(); p[t,slot,0]+=max(extent[0],1.)*fraction
        variants[f'single_slot_x_shift_{fraction:g}_extent']=graph_inputs(p,ball)
    variants['uniform_scale_2']=graph_inputs(players*2,ball*2)
    variants['common_translation']=graph_inputs(players+np.array([100.,50.]),ball+np.array([100.,50.]))
    variants['reverse_frames']={k:v.flip(0) for k,v in base.items()}
    variants['drop_ball']=graph_inputs(players,np.full_like(ball,np.nan))
    variants['permute_slots']=graph_inputs(players[:,::-1].copy(),ball)
    rows=[]
    for name,g in variants.items():
        stages=trace(model,g)
        for stage in ('edge_layer_2','relation_pool_after_exchange','interaction_pool_after_exchange',
                      'relation_temporal','final_embedding','probabilities'):
            a=baseline[stage]; b=stages[stage]
            # Slot permutation is aligned for node-stage comparison only.
            if name=='permute_slots' and stage=='edge_layer_2': b=b[:,:,::-1]
            rows.append(dict(perturbation=name,stage=stage,
                relative_l2=float(np.linalg.norm(b-a)/max(np.linalg.norm(a),1e-8)),
                max_absolute=float(np.max(np.abs(b-a)))))
    pd.DataFrame(rows).to_csv(OUT/'sensitivity.csv',index=False)
    (OUT/'trace_metadata.json').write_text(json.dumps(dict(file=file,classes=classes,
        target=int(cache['labels'][0]),probabilities=baseline['probabilities'][0].tolist(),
        shapes={k:list(v.shape) for k,v in arrays.items()},
        perturbed_frame=int(t),perturbed_slot=int(slot),source_extent=extent.tolist(),
        caveats=['All-data checkpoint: sensitivity diagnostic only, no held-out accuracy.',
                 'Slots are not verified player identities; units are not verified metres.',
                 'Sensitivity alone does not establish task-relevant information retention.']),indent=2))
    fig,axes=plt.subplots(2,3,figsize=(14,7))
    for ax,(name,data) in zip(axes.flat,[('Raw positions',np.nan_to_num(raw)),
        ('Node inputs',base['nodes'].numpy().reshape(29,-1)),
        ('Edge attention output',baseline['edge_layer_2'][0].reshape(29,-1)),
        ('Relation pooled sequence',baseline['relation_pool_after_exchange'][0]),
        ('Temporal relation states',baseline['relation_temporal'][0]),
        ('Final fused embedding',baseline['final_embedding'])]):
        ax.imshow(data,aspect='auto',interpolation='nearest'); ax.set_title(name); ax.set_ylabel('Frame / sample')
    fig.suptitle(file+' — all-data checkpoint diagnostic'); fig.tight_layout()
    fig.savefig(OUT/'real_clip_trace.png',dpi=150); plt.close(fig)
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,t in zip(axes,[0,14,28]):
        p=players[t]; ok=np.isfinite(p).all(-1)
        for i in np.flatnonzero(ok):
            for j in np.flatnonzero(ok):
                if i<j: ax.plot(p[[i,j],0],p[[i,j],1],color='gray',alpha=.25,lw=.8)
            ax.scatter(*p[i],color='royalblue'); ax.annotate('S'+str(i+1),p[i],xytext=(4,4),textcoords='offset points')
            if np.isfinite(ball[t]).all(): ax.plot([p[i,0],ball[t,0]],[p[i,1],ball[t,1]],color='orange',alpha=.5)
        if np.isfinite(ball[t]).all(): ax.scatter(*ball[t],c='orange',marker='*',s=120,label='Observed ball coordinate')
        ax.set_title('Sampled frame '+str(t)); ax.set_xlabel('Source x'); ax.set_ylabel('Source y'); ax.set_aspect('equal',adjustable='datalim')
    fig.suptitle('Real CSV coordinate schematics — uncalibrated units; S = slot, not verified identity')
    fig.tight_layout(); fig.savefig(OUT/'real_clip_graph_frames.png',dpi=160); plt.close(fig)


def fold_audit():
    records=json.loads(Path('results/scene_graph_followup/multiseed/summary.json').read_text())['records']
    rows=[]; details=[]
    for record in records:
        folder=Path(record['path']); table=pd.read_csv(folder/'predictions.csv',keep_default_na=False)
        folds=json.loads((folder/'folds.json').read_text())
        fig,axes=plt.subplots(2,4,figsize=(14,7))
        curve,ca=plt.subplots(2,4,figsize=(15,7))
        for n,(fold,ax,cax) in enumerate(zip(folds,axes.flat,ca.flat)):
            held=table[table.group==fold['test_group']]
            truth=held.target.to_numpy(int); pred=held.graph_prediction.to_numpy(int)
            counts=np.bincount(pred,minlength=4); actual=np.bincount(truth,minlength=4)
            cm=np.zeros((4,4),int); np.add.at(cm,(truth,pred),1)
            freq=counts/len(pred)
            row=dict(seed=record['seed'],exchange=record['exchange'],group=fold['test_group'],n=len(pred),
                selected_epochs=fold['selected_epochs'],train_accuracy=fold['outer_train']['accuracy'],
                inner_validation_macro_f1=fold['selected_validation']['macro_f1'],
                heldout_accuracy=fold['metrics']['graph']['accuracy'],heldout_macro_f1=fold['metrics']['graph']['macro_f1'],
                predicted_classes=int((counts>0).sum()),dominant_prediction_share=float(freq.max()),
                true_majority_share=float(actual.max()/len(pred)),
                prediction_entropy=float(-(freq[freq>0]*np.log(freq[freq>0])).sum()/np.log(4)),
                concentrated_80pct=bool(freq.max()>=.8))
            row.update({f'predicted_count_{i}':int(counts[i]) for i in range(4)})
            row.update({f'true_count_{i}':int(actual[i]) for i in range(4)})
            row.update({f'predicted_frequency_{i}':float(freq[i]) for i in range(4)})
            row.update({f'true_frequency_{i}':float(actual[i]/len(pred)) for i in range(4)})
            rows.append(row); details.append(dict(**row,confusion_matrix=cm.tolist()))
            ax.imshow(cm,cmap='Blues'); ax.set_title(f"{fold['test_group']}: predicted {counts.tolist()}")
            ax.set_xlabel('Predicted'); ax.set_ylabel('True')
            for i in range(4):
                for j in range(4): ax.text(j,i,str(cm[i,j]),ha='center',va='center',color='black')
            history=[json.loads(line) for line in (folder/'logs'/f'fold_{n}_selection.jsonl').read_text().splitlines()]
            cax.plot([h['epoch'] for h in history],[h['train']['accuracy'] for h in history],label='Train accuracy')
            cax.plot([h['epoch'] for h in history],[h['validation']['macro_f1'] for h in history],label='Inner val macro-F1')
            cax.axvline(fold['selected_epochs'],color='grey',linestyle=':'); cax.set_ylim(0,1); cax.set_title(fold['test_group'])
        title=f"{record['exchange']}, seed {record['seed']}"
        fig.suptitle(title+' — rows true, columns predicted; classes CA/CD/DS/SB'); fig.tight_layout()
        fig.savefig(OUT/f"confusions_{record['exchange']}_{record['seed']}.png",dpi=130); plt.close(fig)
        ca.flat[0].legend(fontsize=7); curve.suptitle(title+' — inner selection curves (vertical: selected epoch)')
        curve.tight_layout(); curve.savefig(OUT/f"curves_{record['exchange']}_{record['seed']}.png",dpi=130); plt.close(curve)
    pd.DataFrame(rows).to_csv(OUT/'fold_class_concentration.csv',index=False)
    (OUT/'fold_details.json').write_text(json.dumps(details,indent=2))


if __name__=='__main__':
    OUT.mkdir(parents=True,exist_ok=True)
    representation(); fold_audit()
    print('Representation and 48-fold audit saved to',OUT)
