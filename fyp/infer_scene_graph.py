"""Predict a raw-track CSV using the graph checkpoint."""
import argparse
import json
import numpy as np
import pandas as pd
import torch
from features import raw_frame_to_arrays
from scene_graph import graph_inputs, load_graph_checkpoint


def main():
    torch.set_num_threads(1)
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('checkpoint')
    ap.add_argument('csv')
    args = ap.parse_args()
    model, classes = load_graph_checkpoint(args.checkpoint)
    df = pd.read_csv(args.csv)
    cols = ['ball_x', 'ball_y'] + [f'p{i}_{a}' for i in range(1,7) for a in ('x','y')]
    raw = df[cols].to_numpy(float)
    if not len(raw):
        raise ValueError('Empty track CSV')
    raw = raw[np.round(np.linspace(0,len(raw)-1,29)).astype(int)]
    p,b = raw_frame_to_arrays(raw)
    graph = {k:v.unsqueeze(0) for k,v in graph_inputs(p,b).items()}
    with torch.no_grad():
        probabilities = model(graph)[0].softmax(-1)[0].tolist()
    print(json.dumps(dict(label=classes[int(np.argmax(probabilities))],
                          probabilities=dict(zip(classes,probabilities))), indent=2))


if __name__ == '__main__':
    main()
