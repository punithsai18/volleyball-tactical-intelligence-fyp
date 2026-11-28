"""Run fixed, paired source-disjoint graph controls; preserve original results."""
import argparse
import json
import subprocess
import sys
from pathlib import Path


VARIANTS={
    'player_only_mean':['--mode','relation_only','--temporal','mean','--exchange','none'],
    'player_only_temporal':['--mode','relation_only','--exchange','none'],
    'two_stream_concat':['--exchange','none'],
    'bidirectional':['--exchange','both'],
    'bidirectional_shuffled':['--exchange','both','--shuffle-time'],
}


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--csv-dir',default='training_csv_v4')
    ap.add_argument('--out-dir',default='results/scene_graph_diagnostics')
    ap.add_argument('--epochs',type=int,default=50)
    ap.add_argument('--variants',nargs='+',choices=list(VARIANTS),default=list(VARIANTS))
    args=ap.parse_args()
    root=Path(args.out_dir)
    root.mkdir(parents=True,exist_ok=True)
    status={}
    for name in args.variants:
        output=root/name
        cmd=[sys.executable,'-X','utf8','fyp/train_scene_graph.py',args.csv_dir,
             '--cache',str(root/'input_cache.pt'),'--out-dir',str(output),
             '--width','32','--epochs',str(args.epochs),'--threads','1','--batch-size','32',
             '--baseline-reference','results/scene_graph',*VARIANTS[name]]
        status[name]={'state':'running','command':cmd}
        (root/'experiment_status.json').write_text(json.dumps(status,indent=2))
        print(f'START {name}',flush=True)
        with open(root/f'{name}.log','w',encoding='utf-8') as fh:
            result=subprocess.run(cmd,stdout=fh,stderr=subprocess.STDOUT)
        if result.returncode:
            status[name]['state']='failed'
            (root/'experiment_status.json').write_text(json.dumps(status,indent=2))
            raise RuntimeError(f'{name} failed: see {root/name}.log')
        summary=json.loads((output/'summary.json').read_text())
        status[name].update(state='complete',metrics=summary['metrics']['graph'],
                            diagnostics=summary['training_diagnostics'])
        (root/'experiment_status.json').write_text(json.dumps(status,indent=2))
        print(f'DONE {name}: accuracy={summary["metrics"]["graph"]["accuracy"]:.3f} macro_f1={summary["metrics"]["graph"]["macro_f1"]:.3f}',flush=True)
    print('All requested variants complete',flush=True)


if __name__=='__main__':main()
