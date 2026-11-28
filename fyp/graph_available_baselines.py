"""HGB and small MLP using the complete canonicalized graph-available tensors.

No raw coordinates, reconstructed IDs, interpolation or engineered velocities
are added. Node order is canonicalized per frame; temporal identity links must
be absent, as in the current legacy cache. Temporal frame order is preserved.
"""
import argparse
import json
from pathlib import Path
import time
import atexit
from filelock import FileLock

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from train_scene_graph import score

KEYS=('nodes','pp','pb','court','valid','ball_gate','links')


def canonical_graph_vector(graph):
    if set(graph)!=set(KEYS):
        raise ValueError('Unknown graph inputs; do not silently discard information')
    g={k:np.asarray(v) for k,v in graph.items()}
    if np.any(g['links']):
        raise ValueError('Canonical flat control currently supports absent identity links only')
    rows=[]
    for t in range(len(g['nodes'])):
        node=g['nodes'][t]
        order=np.lexsort(tuple([node[:,i] for i in reversed(range(node.shape[1]))]+
                               [~g['valid'][t].astype(bool)]))
        fields=[node[order],g['pp'][t][order][:,order],g['pb'][t][order],g['court'][t][order],
                g['valid'][t][order],np.atleast_1d(g['ball_gate'][t]),g['links'][t][order]]
        rows.append(np.concatenate([v.ravel() for v in fields]))
    result=np.concatenate(rows).astype(np.float32)
    if not np.isfinite(result).all(): raise ValueError('Nonfinite canonical graph inputs')
    return result


def prepare(x, train):
    # Only remove columns constant in THIS training fold. No labels are used.
    selected=np.ptp(x[train],axis=0)>1e-8
    scaler=StandardScaler().fit(x[train][:,selected])
    return selected,scaler


def predict_mlp(model,x):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model(part).softmax(-1).numpy() for part in x.split(128)])


def fit_mlp(x,y,train,val,epochs,seed,log_path):
    torch.manual_seed(seed)
    selected,scaler=prepare(x,train)
    scaled=torch.tensor(scaler.transform(x[:,selected]),dtype=torch.float32)
    target=torch.tensor(y)
    model=nn.Sequential(nn.Linear(int(selected.sum()),16),nn.ReLU(),nn.Dropout(.2),nn.Linear(16,4))
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    counts=np.bincount(y[train],minlength=4)
    weights=torch.tensor(len(train)/(4*np.maximum(counts,1)),dtype=torch.float32)
    best=float('inf'); state=None; chosen=epochs; stale=0
    log_path.parent.mkdir(parents=True,exist_ok=True)
    for epoch in range(epochs):
        model.train()
        order=torch.tensor(train)[torch.randperm(len(train))]
        for idx in order.split(32):
            optimizer.zero_grad()
            loss=nn.functional.cross_entropy(model(scaled[idx]),target[idx],weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),5)
            optimizer.step()
        row=dict(epoch=epoch+1,train=score(y[train],predict_mlp(model,scaled[train])))
        if val is not None:
            row['validation']=score(y[val],predict_mlp(model,scaled[val]))
            value=row['validation']['log_loss']
            if value<best:
                best=value; stale=0; chosen=epoch+1
                state={k:v.detach().clone() for k,v in model.state_dict().items()}
            else: stale+=1
        with log_path.open('w' if epoch==0 else 'a',encoding='utf-8') as fh:
            fh.write(json.dumps(row)+'\n')
        if val is not None and stale>=8: break
    if state is not None: model.load_state_dict(state)
    return predict_mlp(model,scaled),chosen,int(selected.sum()),sum(p.numel() for p in model.parameters())


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--cache',default='results/scene_graph_diagnostics/input_cache.pt')
    ap.add_argument('--out-dir',default='results/scene_graph_followup/matched_inputs')
    ap.add_argument('--seeds',nargs='+',type=int,default=[7,42,123])
    ap.add_argument('--epochs',type=int,default=50)
    args=ap.parse_args()
    torch.set_num_threads(1)
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    lock=FileLock(str(out/'experiment.lock')); lock.acquire(); atexit.register(lock.release)
    data=torch.load(args.cache,map_location='cpu',weights_only=True)
    reference=json.loads(Path('results/scene_graph/data_hashes.json').read_text())
    if data['hashes']!=reference: raise ValueError('Input cache differs from original benchmark')
    g={k:v.numpy() for k,v in data['g'].items()}
    x=np.stack([canonical_graph_vector({k:v[i] for k,v in g.items()}) for i in range(len(data['labels']))])
    y=np.array(data['labels']); groups=np.array(data['groups']); unique=sorted(set(groups))
    np.save(out/'canonical_graph_inputs.npy',x)
    feature_sets={'graph':x,'engineered':np.asarray(data['features'],dtype=np.float32)}
    hgb_settings=dict(max_iter=100,max_leaf_nodes=15,max_bins=32)
    rows=[]; start=time.perf_counter()
    for seed in args.seeds:
        probabilities={f'{name}_{representation}':np.zeros((len(y),4))
                       for representation in feature_sets for name in ('hgb','mlp')}
        folds=[]
        for number,source in enumerate(unique):
            remaining=[v for v in unique if v!=source]
            val_source=remaining[number%len(remaining)]
            inner=np.flatnonzero((groups!=source)&(groups!=val_source))
            val=np.flatnonzero(groups==val_source)
            outer=np.flatnonzero(groups!=source); test=np.flatnonzero(groups==source)
            details={}
            for representation,inputs in feature_sets.items():
                print(f'seed {seed} source {source}: fitting {representation} controls',flush=True)
                with threadpool_limits(limits=1):
                    selected=np.ptp(inputs[outer],axis=0)>1e-8
                    hgb=HistGradientBoostingClassifier(random_state=seed,**hgb_settings).fit(inputs[outer][:,selected],y[outer])
                    probabilities[f'hgb_{representation}'][np.ix_(test,hgb.classes_)]=hgb.predict_proba(inputs[test][:,selected])
                    hgb_train=score(y[outer],hgb.predict_proba(inputs[outer][:,selected]))
                _,chosen,_,_=fit_mlp(inputs,y,inner,val,args.epochs,seed,out/'logs'/f'{representation}_seed{seed}_fold{number}_selection.jsonl')
                mlp,_,n_features,n_parameters=fit_mlp(inputs,y,outer,None,chosen,seed,out/'logs'/f'{representation}_seed{seed}_fold{number}_refit.jsonl')
                probabilities[f'mlp_{representation}'][test]=mlp[test]
                details[representation]=dict(selected_epochs=chosen,retained_features=n_features,
                        mlp_parameters=n_parameters,hgb_train=hgb_train,mlp_train=score(y[outer],mlp[outer]))
            folds.append(dict(test_group=source,validation_group=val_source,representations=details,
                              ball_available_proxy=float(data['g']['ball_gate'][test].mean()),
                              metrics={k:score(y[test],p[test]) for k,p in probabilities.items()}))
            print(f'seed {seed} source {source}: '+str({k:round(v['accuracy'],3) for k,v in folds[-1]['metrics'].items()}),flush=True)
            (out/f'folds_seed{seed}.json').write_text(json.dumps(folds,indent=2))
        frame=pd.DataFrame(dict(file=data['files'],group=groups,target=y))
        for name,p in probabilities.items():
            frame[name+'_prediction']=p.argmax(1)
            for c in range(4): frame[f'{name}_p{c}']=p[:,c]
            rows.append(dict(model=name,seed=seed,metrics=score(y,p)))
        frame.to_csv(out/f'predictions_seed{seed}.csv',index=False)
        (out/'summary.json').write_text(json.dumps(dict(n_clips=len(y),groups=unique,input_dim=x.shape[1],
             seeds=args.seeds,results=rows,config=vars(args),hgb_settings=hgb_settings,seconds=time.perf_counter()-start,
             input_contract='Complete graph-available tensors, canonicalized node order; frame order retained; no added raw-coordinate or inferred-motion features',
             caveats=['Architectures are not parameter-matched.','Constant-column filtering and MLP scaling are fit only on each training fold.',
                      'Paired HGB controls use identical small-tree settings on both representations; these differ from the original HGB reference.']),indent=2))
    (out/'data_hashes.json').write_text(json.dumps(reference,indent=2))


if __name__=='__main__':main()
