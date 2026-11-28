"""Paired no-exchange/bidirectional controls at fixed settings and three seeds."""
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
import json
from pathlib import Path
import subprocess
import sys
import torch


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--out-dir',default='results/scene_graph_followup/multiseed')
    ap.add_argument('--seeds',nargs='+',type=int,default=[7,42,123])
    ap.add_argument('--workers',type=int,default=4)
    args=ap.parse_args()
    out=Path(args.out_dir); out.mkdir(parents=True,exist_ok=True)
    cache=Path('results/scene_graph_diagnostics/input_cache.pt')
    hashes=torch.load(cache,map_location='cpu',weights_only=True)['hashes']
    records=[]; jobs=[]
    def collect(seed,exchange,folder):
        summary=json.loads((folder/'summary.json').read_text())
        config=summary['config']
        expected=dict(seed=seed,exchange=exchange,width=32,epochs=50,batch_size=32,
                      mode='two_stream',temporal='gru',dropout=.2,kl_weight=.1)
        if any(config[k]!=v for k,v in expected.items()): raise ValueError('Mismatched reference settings')
        if json.loads((folder/'data_hashes.json').read_text())!=hashes: raise ValueError('Mismatched clips')
        return dict(seed=seed,exchange=exchange,path=str(folder),metrics=summary['metrics']['graph'],
                    diagnostics=summary['training_diagnostics'],config=config)
    for seed in args.seeds:
        for exchange in ('none','both'):
            if seed==42:
                name='two_stream_concat' if exchange=='none' else 'bidirectional'
                records.append(collect(seed,exchange,Path('results/scene_graph_diagnostics')/name))
            else: jobs.append((seed,exchange))
    def run(seed,exchange):
        folder=out/f'{exchange}_seed{seed}'
        cmd=[sys.executable,'-X','utf8','fyp/train_scene_graph.py','training_csv_v4',
             '--cache',str(cache),'--out-dir',str(folder),'--width','32','--epochs','50',
             '--threads','1','--batch-size','32','--seed',str(seed),'--exchange',exchange]
        with (out/f'{exchange}_seed{seed}.log').open('w',encoding='utf-8') as fh:
            result=subprocess.run(cmd,stdout=fh,stderr=subprocess.STDOUT)
        if result.returncode: raise RuntimeError(f'Failed {seed}/{exchange}; inspect log')
        return collect(seed,exchange,folder)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures=[pool.submit(run,*job) for job in jobs]
        for future in as_completed(futures):
            record=future.result(); records.append(record)
            print(f'{record["seed"]}/{record["exchange"]}: accuracy={record["metrics"]["accuracy"]:.3f}, F1={record["metrics"]["macro_f1"]:.3f}',flush=True)
            (out/'summary.json').write_text(json.dumps(dict(records=records,seeds=args.seeds,complete=len(records)==2*len(args.seeds)),indent=2))


if __name__=='__main__':main()
