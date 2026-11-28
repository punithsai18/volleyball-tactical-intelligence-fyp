"""Source-disjoint graph evaluation and deployment checkpoint.

python fyp/train_scene_graph.py training_csv_v4 --epochs 50
Raw track CSV input is intentional: 18-D pooled descriptors cannot recover edges.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import platform
import time
import atexit
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import sklearn
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, cohen_kappa_score, confusion_matrix, log_loss
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits
from filelock import FileLock
from features import raw_frame_to_arrays
from ml_classifier import CLASS_NAMES, video_key, extract
from scene_graph import PlayerGraph, graph_inputs, graph_loss, GRAPH_VERSION


def canonical_config(config):
    config=dict(config)
    for name in ('csv_dir','out_dir','cache','baseline_reference'):
        if config.get(name) is not None:
            config[name]=Path(config[name]).resolve().as_posix()
    return config


def score(y, p):
    p = np.asarray(p, dtype=np.float64)
    p = p / p.sum(1, keepdims=True)
    pred = p.argmax(1)
    cm = confusion_matrix(y, pred, labels=range(4))
    return dict(accuracy=accuracy_score(y, pred), balanced_accuracy=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, labels=range(4), average='macro', zero_division=0),
                kappa=cohen_kappa_score(y, pred), confusion_matrix=cm.tolist(),
                per_class_recall=(np.diag(cm) / np.maximum(cm.sum(1),1)).tolist(),
                log_loss=log_loss(y, p, labels=range(4)), brier=float(np.mean(np.sum((p-np.eye(4)[y])**2, 1))))


def fit(g, y, train, val, epochs, seed, exchange, device, batch_size=16,
        model_config=None, train_config=None, log_path=None):
    torch.manual_seed(seed)
    model_config = model_config or {}
    train_config = train_config or {}
    model = PlayerGraph(exchange=exchange, **model_config).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=train_config.get('lr',.001),
                                 weight_decay=train_config.get('weight_decay',.0001))
    counts = torch.bincount(y[train], minlength=4).float()
    weights = len(train) / (4 * counts.clamp_min(1))
    best, best_state, best_epoch, stale = float('inf'), None, 1, 0
    history = []
    for epoch in range(epochs):
        start = time.perf_counter()
        model.train()
        order = train[torch.randperm(len(train), device=device)]
        objective_sum = 0.
        for idx in order.split(batch_size):
            batch = {k:v[idx] for k,v in g.items()}
            # Training-only whole-ball dropout, preserving the evidence gate.
            if torch.rand(()) < train_config.get('ball_dropout', .15):
                batch['pb'] = torch.zeros_like(batch['pb'])
                batch['ball_gate'] = torch.zeros_like(batch['ball_gate'])
            optimizer.zero_grad()
            outputs = model(batch)
            loss = (torch.nn.functional.cross_entropy(outputs[0], y[idx], weight=weights)
                    if model.mode == 'relation_only' else
                    graph_loss(outputs, y[idx], batch['ball_gate'], weights,
                               kl_weight=train_config.get('kl_weight', .1)))
            loss.backward()
            nnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 5)
            if not torch.isfinite(nnorm):
                raise RuntimeError('Nonfinite gradient')
            optimizer.step()
            objective_sum += loss.item() * len(idx)
        row = dict(epoch=epoch+1, training_objective=objective_sum/len(train))
        if log_path is not None or val is not None:
            train_p = predict(model, g, train)
            row['train'] = score(y[train].cpu().numpy(), train_p)
        if val is not None:
            val_p = predict(model,g,val)
            row['validation'] = score(y[val].cpu().numpy(),val_p)
            value = (-row['validation']['macro_f1'] if train_config.get('selection_metric')=='macro_f1'
                     else row['validation']['log_loss'])
            if value < best:
                best, best_epoch, stale = value, epoch + 1, 0
                best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                stale += 1
        row['seconds'] = time.perf_counter()-start
        history.append(row)
        if log_path is not None:
            Path(log_path).parent.mkdir(parents=True,exist_ok=True)
            with open(log_path,'w' if epoch == 0 else 'a',encoding='utf-8') as fh:
                fh.write(json.dumps(row)+'\n')
        if (epoch + 1) % 10 == 0:
            details = f' train_acc={row["train"]["accuracy"]:.3f}' if 'train' in row else ''
            if val is not None:
                details += f' val_acc={row["validation"]["accuracy"]:.3f} val_f1={row["validation"]["macro_f1"]:.3f}'
            print(f'  epoch {epoch+1}/{epochs} ({"selection" if val is not None else "refit"}){details}', flush=True)
        if val is not None and stale >= train_config.get('patience', 8):
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.training_history = history
    if val is None:
        best_epoch = len(history)
    return model, best_epoch


def predict(model, g, indices):
    model.eval()
    with torch.no_grad():
        return np.concatenate([model({k:v[idx] for k,v in g.items()})[0].softmax(-1).cpu().numpy()
                               for idx in indices.split(64)])


def main():
    ap = argparse.ArgumentParser(__doc__)
    ap.add_argument('csv_dir')
    ap.add_argument('--out-dir', default='results/scene_graph')
    ap.add_argument('--epochs', type=int, default=50)
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--exchange', choices=['both','none','ir','ri'], default='both')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--batch-size', type=int, default=16)
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--mode', choices=['two_stream','relation_only'], default='two_stream')
    ap.add_argument('--temporal', choices=['gru','mean'], default='gru')
    ap.add_argument('--dropout', type=float, default=.2)
    ap.add_argument('--kl-weight', type=float, default=.1)
    ap.add_argument('--shuffle-time', action='store_true')
    ap.add_argument('--cache', help='Reuse graph/features only when source SHA-256 manifest matches')
    ap.add_argument('--prepare-only',action='store_true',help='Build input cache without training')
    ap.add_argument('--baseline-reference',help='Reuse HGB probabilities after verifying exact clips, labels, groups and SHA-256 hashes')
    ap.add_argument('--selection-metric',choices=['log_loss','macro_f1'],default='log_loss')
    args = ap.parse_args()
    if min(args.epochs, args.threads, args.batch_size) < 1:
        ap.error('epochs, threads and batch-size must be positive')
    torch.set_num_threads(args.threads)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    # Concurrent requests for the same experiment serialize, then reuse only
    # complete results with identical settings, implementation and CSV bytes.
    run_lock = FileLock(str(out/'experiment.lock'))
    run_lock.acquire()
    atexit.register(run_lock.release)
    graphs, labels, groups, files, features, hashes = [], [], [], [], [], {}
    paths = sorted(Path(args.csv_dir).glob('*.csv'))
    if not paths:
        raise ValueError('No training CSVs found')
    manifest = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    implementation_hash=hashlib.sha256(b''.join(Path(p).read_bytes() for p in
        [__file__,Path(__file__).with_name('scene_graph.py'),Path(__file__).with_name('features.py'),
         Path(__file__).with_name('ml_classifier.py'),Path(__file__).with_name('train_utils.py')])+
         (str(torch.__version__)+np.__version__+sklearn.__version__).encode()).hexdigest()
    required=['summary.json','predictions.csv','folds.json','data_hashes.json','player_graph.pt']
    if not args.prepare_only and all((out/name).exists() for name in required):
        previous=json.loads((out/'summary.json').read_text())
        artifacts=previous.get('artifact_sha256',{})
        if (canonical_config(previous.get('config',{}))==canonical_config(vars(args)) and previous.get('implementation_sha256')==implementation_hash
                and json.loads((out/'data_hashes.json').read_text())==manifest
                and artifacts and all(hashlib.sha256((out/name).read_bytes()).hexdigest()==digest for name,digest in artifacts.items())):
            print(f'Reusing complete identical experiment: {out}',flush=True)
            return
    cache_path = Path(args.cache) if args.cache else None
    cached = None
    if cache_path is not None and cache_path.exists():
        candidate = torch.load(cache_path, map_location='cpu', weights_only=True)
        if candidate.get('hashes') == manifest and candidate.get('version') == GRAPH_VERSION:
            cached = candidate
    raw_cols = ['ball_x','ball_y'] + [f'p{i}_{axis}' for i in range(1,7) for axis in ('x','y')]
    for path in ([] if cached is not None else paths):
        frame = pd.read_csv(path)
        label = str(frame.target_label.iloc[0]).strip()
        if label not in CLASS_NAMES or len(frame) < 2:
            raise ValueError(f'Invalid labeled clip: {path}')
        raw = frame[raw_cols].to_numpy(float)
        raw = raw[np.round(np.linspace(0, len(raw)-1, 29)).astype(int)]
        players, ball = raw_frame_to_arrays(raw)
        graphs.append(graph_inputs(players, ball))
        labels.append(CLASS_NAMES.index(label))
        groups.append(video_key(path.name))
        files.append(path.name)
        features.append(extract(raw, 'invariant'))
        hashes[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    if cached is None:
        g = {k:torch.stack([v[k] for v in graphs]) for k in graphs[0]}
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True,exist_ok=True)
            torch.save(dict(g=g,labels=labels,groups=groups,files=files,features=np.array(features).tolist(),
                            hashes=hashes,version=GRAPH_VERSION),cache_path)
    else:
        g,labels,groups,files,features,hashes = [cached[k] for k in ('g','labels','groups','files','features','hashes')]
    g = {k:v.to(device) for k,v in g.items()}
    y = torch.tensor(labels, device=device)
    groups, labels, features = np.array(groups), np.array(labels), np.array(features)
    if args.shuffle_time:
        rng = np.random.default_rng(args.seed)
        for i in range(len(y)):
            permutation = torch.tensor(rng.permutation(29),device=device)
            for k in g:
                g[k][i] = g[k][i,permutation].clone()
        # Shuffled adjacency cannot inherit verified real-time identity links.
        g['links'].zero_()
        g['nodes'][...,2:4].zero_()
    model_config = dict(width=args.width,mode=args.mode,temporal=args.temporal,dropout=args.dropout)
    train_config = dict(kl_weight=args.kl_weight,selection_metric=args.selection_metric)
    unique = sorted(set(groups))
    if len(unique) < 3:
        raise ValueError('At least three source groups required')
    print(f'{len(y)} clips, {len(unique)} groups; device={device}', flush=True)
    if args.prepare_only:
        if cache_path is None:
            ap.error('--prepare-only requires --cache')
        return
    predictions = {k:np.zeros((len(y),4)) for k in ['graph','hgb','majority','stratified_random']}
    reference_probs = None
    if args.baseline_reference:
        reference_dir=Path(args.baseline_reference)
        if json.loads((reference_dir/'summary.json').read_text())['seed']!=args.seed:
            raise ValueError('HGB reference seed does not match')
        if json.loads((reference_dir/'data_hashes.json').read_text())!=hashes:
            raise ValueError('HGB reference data hashes do not match')
        reference=pd.read_csv(reference_dir/'predictions.csv')
        if reference.file.tolist()!=files or reference.target.tolist()!=labels.tolist() or reference.group.tolist()!=groups.tolist():
            raise ValueError('HGB reference clip/label/group alignment does not match')
        reference_probs=reference[[f'hgb_p{i}' for i in range(4)]].to_numpy()
    folds, selected = [], []
    start = time.time()
    for number, test_group in enumerate(unique):
        remaining = [v for v in unique if v != test_group]
        val_group = remaining[number % len(remaining)]
        train = torch.tensor(np.flatnonzero((groups != test_group) & (groups != val_group)), device=device)
        val = torch.tensor(np.flatnonzero(groups == val_group), device=device)
        outer = torch.tensor(np.flatnonzero(groups != test_group), device=device)
        test = torch.tensor(np.flatnonzero(groups == test_group), device=device)
        selection_model, best_epoch = fit(g,y,train,val,args.epochs,args.seed,args.exchange,device,args.batch_size,
                               model_config,train_config,out/'logs'/f'fold_{number}_selection.jsonl')
        selected.append(best_epoch)
        model, _ = fit(g,y,outer,None,best_epoch,args.seed,args.exchange,device,args.batch_size,
                       model_config,train_config,out/'logs'/f'fold_{number}_refit.jsonl')
        ti, tr = test.cpu().numpy(), outer.cpu().numpy()
        predictions['graph'][ti] = predict(model, g, test)
        if reference_probs is not None:
            predictions['hgb'][ti]=reference_probs[ti]
        else:
            with threadpool_limits(limits=1):
                baseline = HistGradientBoostingClassifier(random_state=args.seed).fit(features[tr], labels[tr])
                predictions['hgb'][np.ix_(ti, baseline.classes_)] = baseline.predict_proba(features[ti])
        prior = np.bincount(labels[tr], minlength=4) / len(tr)
        predictions['majority'][ti, prior.argmax()] = 1
        rng = np.random.default_rng(args.seed + number)
        predictions['stratified_random'][ti] = np.eye(4)[rng.choice(4, len(ti), p=prior)]
        row = dict(test_group=test_group, validation_group=val_group, selected_epochs=best_epoch,
                   selected_train=score(y[train].cpu().numpy(),predict(selection_model,g,train)),
                   selected_validation=score(y[val].cpu().numpy(),predict(selection_model,g,val)),
                   outer_train=score(y[outer].cpu().numpy(),predict(model,g,outer)),
                   n_test=len(ti), class_counts=np.bincount(labels[ti], minlength=4).tolist(),
                   ball_available=float(g['ball_gate'][test].mean().cpu()),
                   metrics={k:score(labels[ti], p[ti]) for k,p in predictions.items()})
        folds.append(row)
        print(f'{test_group}: epochs={best_epoch}, graph={row["metrics"]["graph"]["accuracy"]:.3f}, HGB={row["metrics"]["hgb"]["accuracy"]:.3f}', flush=True)
        (out/'folds.json').write_text(json.dumps(folds, indent=2))
    epochs = int(np.median(selected))
    final, _ = fit(g,y,torch.arange(len(y),device=device),None,epochs,args.seed,args.exchange,device,args.batch_size,
                   model_config,train_config,out/'logs'/'final_refit.jsonl')
    checkpoint = dict(state_dict=final.cpu().state_dict(), graph_version=GRAPH_VERSION, classes=CLASS_NAMES,
                      width=args.width, lag=2, exchange=args.exchange, epochs=epochs,
                      mode=args.mode,temporal=args.temporal,dropout=args.dropout,
                      input_contract='raw positions; uncalibrated legacy availability proxies; no verified temporal links')
    torch.save(checkpoint, out/'player_graph.pt')
    table = pd.DataFrame(dict(file=files, group=groups, target=labels))
    for name, p in predictions.items():
        table[name+'_prediction'] = p.argmax(1)
        for c in range(4):
            table[f'{name}_p{c}'] = p[:,c]
    table.to_csv(out/'predictions.csv', index=False)
    summary = dict(classes=CLASS_NAMES, n_clips=len(y), groups=unique, seed=args.seed,
                   implementation_sha256=implementation_hash,
                   artifact_sha256={name:hashlib.sha256((out/name).read_bytes()).hexdigest() for name in
                                    ('predictions.csv','folds.json','player_graph.pt')},
                   feature_dim=int(features.shape[1]),
                   class_counts={n:int((labels==i).sum()) for i,n in enumerate(CLASS_NAMES)},
                   training_diagnostics=dict(mean_outer_train_accuracy=float(np.mean([f['outer_train']['accuracy'] for f in folds])),
                       mean_selected_validation_accuracy=float(np.mean([f['selected_validation']['accuracy'] for f in folds])),
                       selected_epochs=selected),
                   metrics={k:score(labels,p) for k,p in predictions.items()},
                   parameter_count=sum(p.numel() for p in final.parameters()), seconds=time.time()-start,
                   device=str(device), hardware=platform.processor(), torch=torch.__version__,
                   caveats=['Ball availability is not verified detector visibility.',
                            'No reliable calibration: metric and court edges are masked.',
                            'No verified track IDs: temporal identity links and velocities are masked.',
                            'This corpus may differ from the PDF seven-source corpus.',
                            'Ablations, annotation audit, team/venue disjointness and confidence intervals remain pending.'],
                   config=vars(args))
    (out/'summary.json').write_text(json.dumps(summary, indent=2))
    (out/'data_hashes.json').write_text(json.dumps(hashes, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
