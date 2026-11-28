"""Export available render-cache slices for later verification, not training.

Frame ranges follow the annotation/extraction timing convention. They remain
alignment candidates until compared against the actual source/clip footage.
Display slots and estimated court quadrilaterals are not certified identities
or calibrated positions. No velocity/confidence measurements are synthesized.
"""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd


def main():
    root=Path('results/scene_graph_followup')
    manifest=pd.read_csv(root/'evidence_manifest.csv')
    candidates=manifest[manifest.partial_render_cache_candidate.notna()]
    out=root/'evidence_candidates'; out.mkdir(parents=True,exist_ok=True)
    records=[]; loaded={}
    for _,row in candidates.iterrows():
        source=str(row.partial_render_cache_candidate)
        if source not in loaded:
            archive=np.load(source,allow_pickle=False)
            loaded[source]=({k:archive[k] for k in archive.files},hashlib.sha256(Path(source).read_bytes()).hexdigest())
        data,digest=loaded[source]
        fps=float(data['fps'][0])
        # Render dumps number the decoded first source frame as frame 1.
        first=int(np.ceil(row.start_seconds*fps))+1
        end=int(np.ceil(row.end_seconds*fps))+1
        slices={k:data[k][(data[k][:,0]>=first)&(data[k][:,0]<end)] for k in ('box','ball','court')}
        path=out/(Path(row.file).stem+'.npz')
        np.savez_compressed(path,**slices,fps=data['fps'],frame_wh=data['frame_wh'],
                            requested_frame_range=np.array([first,end]),
                            alignment_verified=np.array(False),metric_registration_verified=np.array(False),
                            physical_identity_verified=np.array(False))
        records.append(dict(file=row.file,path=str(path),source_cache=source,source_cache_sha256=digest,
                            requested_frame_start=first,requested_frame_end_exclusive=end,
                            rows={k:len(v) for k,v in slices.items()},verified=False))
    summary=dict(n_candidates=len(records),records=records,
        notes=['These are source-cache slices, not a re-extracted or verified training dataset.',
               'Video/clip alignment, court registration and physical identity continuity still need verification.',
               'Ball column 4 is the renderer predicted flag; person column 6 is a display slot.',
               'No missing confidence, velocity, metric coordinate or identity values have been invented.'])
    (out/'index.json').write_text(json.dumps(summary,indent=2))
    print(f'Exported {len(records)} unverified evidence candidates to {out}')


if __name__=='__main__':main()
