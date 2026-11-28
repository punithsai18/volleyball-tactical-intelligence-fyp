"""Input audit and balanced tiny-set memorization check; no test-video tuning."""
import argparse
import json
import hashlib
from collections import defaultdict
from pathlib import Path
import numpy as np
import torch
import pandas as pd
from scene_graph import graph_inputs, PlayerGraph, load_graph_checkpoint
from train_scene_graph import fit,predict,score,CLASS_NAMES


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--cache',default='results/scene_graph_diagnostics/input_cache.pt')
    ap.add_argument('--out-dir',default='results/scene_graph_diagnostics')
    ap.add_argument('--epochs',type=int,default=300)
    ap.add_argument('--csv-dir',default='training_csv_v4')
    args=ap.parse_args()
    torch.set_num_threads(1)
    out=Path(args.out_dir)
    out.mkdir(parents=True,exist_ok=True)
    data=torch.load(args.cache,map_location='cpu',weights_only=True)
    g=data['g']; labels=np.array(data['labels']); groups=np.array(data['groups'])
    audit=dict(n=len(labels),feature_dim=np.asarray(data['features']).shape[1],
               metric_distance_nonzero=int(g['pp'][...,2:4].count_nonzero()),
               velocity_nonzero=int(g['nodes'][...,2:4].count_nonzero()),
               verified_identity_links=int(g['links'].count_nonzero()),
               court_feature_nonzero=int(g['court'].count_nonzero()),
               nonfinite_values={k:int((~torch.isfinite(v)).sum()) for k,v in g.items()})
    counts=g['valid'].sum(-1)
    audit.update(mean_players_per_frame=float(counts.mean()),clips_without_players=int((counts.sum(-1)==0).sum()),
                 clips_mean_fewer_than_three_players=int((counts.mean(-1)<3).sum()))
    signatures=defaultdict(list)
    for i in range(len(labels)):
        digest=hashlib.sha256(b''.join(g[k][i].numpy().tobytes() for k in sorted(g))).hexdigest()
        signatures[digest].append(i)
    audit['graph_input_label_conflicts']=[[data['files'][i] for i in indices] for indices in signatures.values()
                                         if len(set(labels[indices]))>1]
    audit['per_source']=[dict(source=s,n=int((groups==s).sum()),
           class_counts=np.bincount(labels[groups==s],minlength=4).tolist(),
           ball_available=float(g['ball_gate'][groups==s].mean())) for s in sorted(set(groups))]
    rng=np.random.default_rng(42)
    players=rng.uniform(10,500,(29,6,2)); ball=rng.uniform(10,500,(29,2))
    a,b=graph_inputs(players,ball),graph_inputs(players*2,ball*2)
    audit['uniform_scale_without_reference_identical']=all(torch.allclose(a[k],b[k]) for k in a)
    (out/'input_audit.json').write_text(json.dumps(audit,indent=2))
    coordinate_groups=defaultdict(list)
    mixed=[]
    raw_cols=['ball_x','ball_y']+[f'p{i}_{a}' for i in range(1,7) for a in ('x','y')]
    for name in data['files']:
        frame=pd.read_csv(Path(args.csv_dir)/name)
        if frame.target_label.nunique()!=1:
            mixed.append(name)
        digest=hashlib.sha256(frame[raw_cols].to_numpy(dtype='float64').tobytes()).hexdigest()
        coordinate_groups[digest].append(name)
    (out/'csv_integrity.json').write_text(json.dumps(dict(mixed_label_csvs=mixed,
           exact_duplicate_coordinate_groups=[v for v in coordinate_groups.values() if len(v)>1]),indent=2))
    checkpoint=Path('results/scene_graph/player_graph.pt')
    if checkpoint.exists():
        original,_=load_graph_checkpoint(checkpoint)
        metrics=score(labels,predict(original,g,torch.arange(len(labels))))
        (out/'original_final_refit_train.json').write_text(json.dumps(dict(
            kind='In-sample accuracy of the original final all-data refit; not fold-matched to pooled LOVO',metrics=metrics),indent=2))
    idx=np.concatenate([rng.choice(np.flatnonzero(labels==c),8,replace=False) for c in range(4)])
    tiny={k:v[idx] for k,v in g.items()}; y=torch.tensor(labels[idx]); indices=torch.arange(len(idx))
    experiments={}
    for mode in ['relation_only','two_stream']:
        config=dict(width=32,mode=mode,dropout=0.,temporal='gru')
        torch.manual_seed(42)
        before=PlayerGraph(exchange='both',**config).eval()
        initial=score(y.numpy(),predict(before,tiny,indices))
        model,_=fit(tiny,y,indices,None,args.epochs,42,'both','cpu',32,config,
                    dict(lr=.003,weight_decay=0.,ball_dropout=0.,kl_weight=0.),out/f'tiny_{mode}.jsonl')
        final=score(y.numpy(),predict(model,tiny,indices))
        experiments[mode]=dict(initial=initial,final=final,memorized=final['accuracy']>=.95)
        print(f'{mode}: {initial["accuracy"]:.3f} -> {final["accuracy"]:.3f}',flush=True)
    result=dict(kind='TRAINING-SET memorization diagnostic; not held-out performance',n=32,epochs=args.epochs,
                files=[data['files'][i] for i in idx],config=dict(width=32,lr=.003,dropout=0.,ball_dropout=0.,kl_weight=0.,seed=42),
                experiments=experiments)
    (out/'tiny_overfit.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2))


if __name__=='__main__':main()
