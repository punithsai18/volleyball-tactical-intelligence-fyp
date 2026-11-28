"""Trace the two mean-pooling pilot encoders on one genuinely held-out clip.

Sensitivity diagnostic only. A synthetic displacement has no verified class
label; its magnitude does not measure useful task information by itself.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from features import raw_frame_to_arrays
from scene_graph import graph_inputs
from graph_encoder_study import geometry_features
from infer_graph_encoder_study import load_encoder


def trace(model,normalizer,p,b):
    g=graph_inputs(p,b); g['geometry']=geometry_features(p,b)
    g=normalizer.transform({k:v.unsqueeze(0) for k,v in g.items()})
    stages={}; handles=[]
    def after(name):
        def capture(module,args,output):
            stages[name]=(output[0] if isinstance(output,tuple) else output).detach().numpy()
        return capture
    def before(name):
        def capture(module,args): stages[name]=args[0].detach().numpy()
        return capture
    modules=[('node_projection',model.nodes),('edge_nodes_1',model.layers[0]),('edge_nodes_2',model.layers[1]),
        ('relation_pool',model.rpool),('interaction_pool',model.ipool),('relation_gru',model.rtime),
        ('interaction_gru',model.itime),('global_geometry',model.geometry_encoder)]
    for name,module in modules: handles.append(module.register_forward_hook(after(name)))
    for name,module in [('edge_messages_1',model.layers[0].score),('edge_messages_2',model.layers[1].score),
                        ('final_embedding',model.head)]:
        handles.append(module.register_forward_pre_hook(before(name)))
    try:
        with torch.no_grad(): stages['probabilities']=model(g)[0].softmax(-1).numpy()
    finally:
        for h in handles: h.remove()
    return stages,g


def main():
    torch.set_num_threads(1); out=Path('results/scene_graph_encoder'); rows=[]; metadata=[]
    cache=torch.load('results/scene_graph_diagnostics/input_cache.pt',weights_only=True)
    index=next(i for i,group in enumerate(cache['groups']) if group=='(1)'); file=cache['files'][index]
    cols=['ball_x','ball_y']+[f'p{i}_{a}' for i in range(1,7) for a in ('x','y')]
    raw=pd.read_csv(Path('training_csv_v4')/file)[cols].to_numpy(float)
    raw=raw[np.round(np.linspace(0,len(raw)-1,29)).astype(int)]; p,b=raw_frame_to_arrays(raw)
    t,slot=np.argwhere(np.isfinite(p).all(-1))[len(np.argwhere(np.isfinite(p).all(-1)))//2]
    changed=p.copy(); shift=.25*max(float(np.nanmax(p[...,0])-np.nanmin(p[...,0])),1.)
    changed[t,slot,0]+=shift
    for name in ('mean_no_geometry','mean_geometry'):
        model,normalizer,checkpoint=load_encoder(out/'study'/name/'fold_0.pt')
        if file in checkpoint['train_files'] or checkpoint['test_group']!='(1)': raise ValueError('Trace clip is not held out')
        stages,g=trace(model,normalizer,p,b); moved,_=trace(model,normalizer,changed,b)
        np.savez_compressed(out/(name+'_heldout_trace.npz'),raw=raw,**stages,**{'normalized_'+k:v.numpy() for k,v in g.items()})
        for key,value in stages.items():
            rows.append(dict(variant=name,stage=key,relative_l2=float(np.linalg.norm(moved[key]-value)/max(np.linalg.norm(value),1e-8)),
                             max_absolute=float(np.max(np.abs(moved[key]-value)))))
        metadata.append(dict(variant=name,file=file,test_group=checkpoint['test_group'],
                             frame=int(t),slot=int(slot),source_unit_shift=shift,probabilities=stages['probabilities'][0].tolist(),
                             note='Single held-out clip trace; no verified label for synthetic displacement.'))
    pd.DataFrame(rows).to_csv(out/'new_encoder_sensitivity.csv',index=False)
    (out/'new_encoder_trace_metadata.json').write_text(json.dumps(metadata,indent=2))
    print('Saved two held-out real-clip traces and sensitivity diagnostics')


if __name__=='__main__': main()
