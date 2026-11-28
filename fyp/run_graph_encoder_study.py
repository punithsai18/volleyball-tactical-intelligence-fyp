"""Eight filename-source-fold, seed-42 encoder pilot with nested normalization.

Each graph run saves outer-train-only checkpoints for leakage-free HGB probes.
The pilot changes pooling, shared channel normalization and optional geometry;
it does not establish a robust exchange or temporal-reasoning contribution.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from filelock import FileLock
import train_scene_graph as training
from features import raw_frame_to_arrays
from graph_encoder_study import EncoderStudy,ChannelNormalizer,geometry_features,GEOMETRY_NAMES
from graph_available_baselines import canonical_graph_vector

OUT=Path('results/scene_graph_encoder/study')
CONFIGS={'mean_no_geometry':('mean',False),'mean_geometry':('mean',True),
         'attention_geometry':('attention',True),'meanmax_geometry':('meanmax',True),
         'mlp_no_geometry':('mlp',False),'mlp_geometry':('mlp',True)}


def load_data():
    cache=torch.load('results/scene_graph_diagnostics/input_cache.pt',weights_only=True)
    geometry=[]
    cols=['ball_x','ball_y']+[f'p{i}_{a}' for i in range(1,7) for a in ('x','y')]
    for file in cache['files']:
        path=Path('training_csv_v4')/file
        if hashlib.sha256(path.read_bytes()).hexdigest()!=cache['hashes'][file]:
            raise ValueError('Source changed: '+file)
        raw=pd.read_csv(path)[cols].to_numpy(float)
        raw=raw[np.round(np.linspace(0,len(raw)-1,29)).astype(int)]
        geometry.append(geometry_features(*raw_frame_to_arrays(raw)))
    g=cache['g']; g['geometry']=torch.stack(geometry)
    return cache,g


def predict_features(model,g,idx):
    model.eval(); result=[[],[]]
    with torch.no_grad():
        for part in torch.tensor(idx).split(64):
            _,_,fused,spatial=model.encode({k:v[part] for k,v in g.items()})
            result[0].append(spatial.numpy()); result[1].append(fused.numpy())
    return [np.concatenate(values) for values in result]


def mlp_fit(g,y,train,val,epochs,geometry,log):
    """Same channel-standardized graph fields; no per-index rescaling."""
    torch.manual_seed(42)
    core={k:v.numpy() for k,v in g.items() if k!='geometry'}
    x=np.stack([canonical_graph_vector({k:v[i] for k,v in core.items()}) for i in range(len(y))])
    if geometry: x=np.concatenate([x,g['geometry'].flatten(1).numpy()],1)
    selected=np.ptp(x[train],axis=0)>1e-8
    x=torch.tensor(x[:,selected]); target=torch.tensor(y)
    model=nn.Sequential(nn.Linear(x.shape[1],16),nn.ReLU(),nn.Dropout(.2),nn.Linear(16,4))
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    weights=torch.tensor(len(train)/(4*np.maximum(np.bincount(y[train],minlength=4),1)),dtype=torch.float32)
    def predict(idx):
        model.eval()
        with torch.no_grad(): return np.concatenate([model(x[part]).softmax(-1).numpy() for part in torch.tensor(idx).split(64)])
    best=float('inf'); chosen=epochs; stale=0; state=None; history=[]
    for epoch in range(epochs):
        model.train()
        for idx in torch.tensor(train)[torch.randperm(len(train))].split(32):
            opt.zero_grad(); loss=nn.functional.cross_entropy(model(x[idx]),target[idx],weight=weights)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(),5); opt.step()
        row=dict(epoch=epoch+1,train=training.score(y[train],predict(train)))
        if val is not None:
            row['validation']=training.score(y[val],predict(val)); value=row['validation']['log_loss']
            if value<best:
                best=value; chosen=epoch+1; stale=0; state={k:v.detach().clone() for k,v in model.state_dict().items()}
            else: stale+=1
        history.append(row)
        if val is not None and stale>=8: break
    log.write_text(''.join(json.dumps(row)+'\n' for row in history))
    if state is not None: model.load_state_dict(state)
    return predict(np.arange(len(y))),chosen,sum(p.numel() for p in model.parameters())


def run(name,epochs):
    torch.set_num_threads(1)
    folder=OUT/name; folder.mkdir(parents=True,exist_ok=True); (folder/'logs').mkdir(exist_ok=True)
    with FileLock(str(folder/'experiment.lock')):
        cache,g=load_data(); y=np.array(cache['labels']); groups=np.array(cache['groups']); unique=sorted(set(groups))
        pooling,geometry=CONFIGS[name]
        digest=hashlib.sha256(b''.join(Path(p).read_bytes() for p in [__file__,Path(__file__).with_name('graph_encoder_study.py'),
            Path(__file__).with_name('scene_graph.py'),Path(__file__).with_name('train_scene_graph.py')])+
            json.dumps(cache['hashes'],sort_keys=True).encode()).hexdigest()
        config=dict(name=name,epochs=epochs,seed=42,width=32,batch_size=32,pooling=pooling,geometry=geometry,
                    exchange='none',ball_dropout=0.,normalization='train-only masked shared channels',selection='inner log_loss patience8')
        if (folder/'summary.json').exists():
            prior=json.loads((folder/'summary.json').read_text())
            if prior['config']==config and prior['implementation_sha256']==digest:
                print('Reusing '+name,flush=True); return
        probabilities={key:np.zeros((len(y),4)) for key in (['graph','spatial_hgb_probe','fused_hgb_probe'] if pooling!='mlp' else ['mlp'])}
        folds=[]; parameters=None
        training.PlayerGraph=EncoderStudy
        for number,test_group in enumerate(unique):
            start=time.perf_counter()
            remaining=[v for v in unique if v!=test_group]; val_group=remaining[number%len(remaining)]
            tr=np.flatnonzero((groups!=test_group)&(groups!=val_group)); va=np.flatnonzero(groups==val_group)
            outer=np.flatnonzero(groups!=test_group); test=np.flatnonzero(groups==test_group)
            inner_normalizer=ChannelNormalizer().fit(g,tr); inner=inner_normalizer.transform(g)
            normalizer=ChannelNormalizer().fit(g,outer); transformed=normalizer.transform(g)
            if pooling=='mlp':
                selected_p,chosen,parameters=mlp_fit(inner,y,tr,va,epochs,geometry,folder/'logs'/f'fold_{number}_selection.jsonl')
                allp,_,parameters=mlp_fit(transformed,y,outer,None,chosen,geometry,folder/'logs'/f'fold_{number}_refit.jsonl')
                probabilities['mlp'][test]=allp[test]
            else:
                cfg=dict(width=32,pooling=pooling,geometry=geometry,dropout=.2)
                traincfg=dict(ball_dropout=0.,kl_weight=.1)
                target=torch.tensor(y)
                selected,chosen=training.fit(inner,target,torch.tensor(tr),torch.tensor(va),epochs,42,'none','cpu',32,cfg,traincfg,
                                            folder/'logs'/f'fold_{number}_selection.jsonl')
                selected_p=training.predict(selected,inner,torch.arange(len(y)))
                model,_=training.fit(transformed,target,torch.tensor(outer),None,chosen,42,'none','cpu',32,cfg,traincfg,
                                     folder/'logs'/f'fold_{number}_refit.jsonl')
                parameters=sum(p.numel() for p in model.parameters())
                allp=training.predict(model,transformed,torch.arange(len(y)))
                probabilities['graph'][test]=allp[test]
                spatial,fused=predict_features(model,transformed,np.arange(len(y)))
                for key,features in [('spatial_hgb_probe',spatial),('fused_hgb_probe',fused)]:
                    with threadpool_limits(limits=1):
                        probe=HistGradientBoostingClassifier(max_iter=100,max_leaf_nodes=15,max_bins=32,random_state=42).fit(features[outer],y[outer])
                        probabilities[key][np.ix_(test,probe.classes_)]=probe.predict_proba(features[test])
                torch.save(dict(version='encoder_study_v1',config=cfg,state_dict=model.state_dict(),
                                normalization=normalizer.stats,train_files=[cache['files'][i] for i in outer],
                                test_group=test_group,classes=training.CLASS_NAMES),folder/f'fold_{number}.pt')
            row=dict(test_group=test_group,validation_group=val_group,selected_epochs=chosen,
                     selected_train=training.score(y[tr],selected_p[tr]),
                     selected_validation=training.score(y[va],selected_p[va]),outer_train=training.score(y[outer],allp[outer]),
                     metrics={key:training.score(y[test],p[test]) for key,p in probabilities.items()},
                     seconds=time.perf_counter()-start)
            folds.append(row)
            (folder/'folds.json').write_text(json.dumps(folds,indent=2))
            print(f'{name} {test_group}: epochs={chosen} accuracy={row["metrics"][next(iter(probabilities))]["accuracy"]:.3f}, {row["seconds"]:.1f}s',flush=True)
        table=pd.DataFrame(dict(file=cache['files'],group=groups,target=y))
        for key,p in probabilities.items():
            table[key+'_prediction']=p.argmax(1)
            for c in range(4): table[f'{key}_p{c}']=p[:,c]
        table.to_csv(folder/'predictions.csv',index=False)
        summary=dict(config=config,implementation_sha256=digest,n_clips=len(y),groups=unique,parameters=parameters,
                     metrics={key:training.score(y,p) for key,p in probabilities.items()},
                     geometry_names=GEOMETRY_NAMES,caveats=['Single-seed exploratory pilot; no exchange contribution evaluated.',
                         'Eight filename-derived source groups; venue/team independence unaudited.',
                         'Mean, attention and meanmax allocate identical modules; query unused outside attention.',
                         'No-geometry global branch receives zeros; it has the same allocated parameter count.',
                         'Geometry branch can bypass the graph; any gain is not proof of graph relational learning.',
                         'Probes use outer-train-only encoders; no final all-data checkpoint leakage.'])
        (folder/'summary.json').write_text(json.dumps(summary,indent=2))


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--variant',choices=CONFIGS); ap.add_argument('--epochs',type=int,default=50)
    ap.add_argument('--workers',type=int,default=4); args=ap.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    if args.variant: run(args.variant,args.epochs); return
    def launch(name):
        with (OUT/(name+'.log')).open('w',encoding='utf-8') as log:
            result=subprocess.run([sys.executable,'-X','utf8',__file__,'--variant',name,'--epochs',str(args.epochs)],stdout=log,stderr=subprocess.STDOUT)
        if result.returncode: raise RuntimeError('Failed '+name+'; inspect log')
        print('Completed '+name,flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for future in as_completed([pool.submit(launch,name) for name in CONFIGS]): future.result()


if __name__=='__main__': main()
