"""Explicit inference for fold-specific encoder-pilot checkpoints."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from scene_graph import graph_inputs
from features import raw_frame_to_arrays
from graph_encoder_study import EncoderStudy,ChannelNormalizer,geometry_features


def load_encoder(path):
    # Pilot writers stored the filename-derived group as np.str_. Permit only
    # the NumPy scalar/dtype constructors needed by that known metadata field;
    # retain weights_only rather than enabling unrestricted pickle execution.
    with torch.serialization.safe_globals([np._core.multiarray.scalar,np.dtype,np.dtypes.StrDType]):
        checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    checkpoint['test_group']=str(checkpoint['test_group'])
    if checkpoint['version']!='encoder_study_v1': raise ValueError('Wrong encoder checkpoint version')
    model=EncoderStudy(**checkpoint['config']); model.load_state_dict(checkpoint['state_dict']); model.eval()
    normalizer=ChannelNormalizer(); normalizer.stats=checkpoint['normalization']
    return model,normalizer,checkpoint


def infer_positions(model,normalizer,players,ball):
    g=graph_inputs(players,ball); g['geometry']=geometry_features(players,ball)
    g=normalizer.transform({k:v.unsqueeze(0) for k,v in g.items()})
    with torch.no_grad(): return model(g)[0].softmax(-1)[0].numpy()


if __name__=='__main__':
    ap=argparse.ArgumentParser(__doc__); ap.add_argument('checkpoint'); ap.add_argument('csv'); args=ap.parse_args()
    torch.set_num_threads(1); model,normalizer,checkpoint=load_encoder(args.checkpoint)
    df=pd.read_csv(args.csv)
    cols=['ball_x','ball_y']+[f'p{i}_{a}' for i in range(1,7) for a in ('x','y')]
    raw=df[cols].to_numpy(float)
    if not len(raw): raise ValueError('Empty track CSV')
    raw=raw[np.round(np.linspace(0,len(raw)-1,29)).astype(int)]
    probabilities=infer_positions(model,normalizer,*raw_frame_to_arrays(raw))
    classes=checkpoint['classes']
    print(json.dumps(dict(label=classes[int(probabilities.argmax())],probabilities=dict(zip(classes,map(float,probabilities))),
        model_version=checkpoint['version'],heldout_source=checkpoint['test_group'],
        note='Fold-specific exploratory model; probabilities are not calibrated confidence.'),indent=2))
