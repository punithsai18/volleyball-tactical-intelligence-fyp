"""Trace legacy clips to annotations and inventory evidence without inventing it."""
import json
from pathlib import Path
import re
import numpy as np
import pandas as pd
from extract_clips import _normalize_tactic,_parse_time_to_seconds


def main():
    root=Path('results/scene_graph_followup'); root.mkdir(parents=True,exist_ok=True)
    annotation=pd.read_csv('fyp/labels.csv')
    provenance=json.loads(Path('training_csv_v4/extraction_provenance.json').read_text())
    cache=Path('DEMOO/render_work/vp1_15min_tracks.npz')
    tracks=np.load(cache,allow_pickle=False)
    fps=float(tracks['fps'][0]); first=int(tracks['court'][:,0].min()); last=int(tracks['court'][:,0].max())
    rows=[]
    for clip in sorted(Path('training_csv_v4').glob('*.csv')):
        index=int(re.search(r'_clip_(\d+)\.csv$',clip.name).group(1))-1
        ann=annotation.iloc[index]
        source=clip.name.split('__',1)[1].rsplit('_clip_',1)[0]+'.mp4'
        expected=str(ann.video_file).strip()
        target=str(pd.read_csv(clip,usecols=['target_label']).target_label.iloc[0])
        label=_normalize_tactic(str(ann.tactic_class)).replace('_',' ')
        aligned=(source==Path(expected).name and label==target)
        start=_parse_time_to_seconds(str(ann.anchor_time))-(.5 if label=='Coordinated Defense' else 0.)
        start=max(0.,start)
        court=Path('BASEFRAMES/corner_court_detection/labels')/(Path(source).stem+'.json')
        candidate=(aligned and source=='videoplayback (1).mp4' and start*fps>=first and (start+1)*fps<=last)
        found=[str(p) for p in [Path('fyp/Datasets')/source,Path('fyp')/source,Path(source)] if p.exists()]
        rows.append(dict(file=clip.name,target=target,annotation_row=index+1,annotation_alignment=aligned,
             source_video=source,start_seconds=start,end_seconds=start+1,source_video_path=found[0] if found else None,
             static_court_candidate=str(court) if court.exists() else None,
             partial_render_cache_candidate=str(cache) if candidate else None,
             verified_metric_coordinates=False,verified_identity_links=False,measured_ball_confidence=None))
    frame=pd.DataFrame(rows); frame.to_csv(root/'evidence_manifest.csv',index=False)
    inventory=dict(n_clips=len(frame),annotations_aligned=int(frame.annotation_alignment.sum()),
         source_videos_found_in_expected_locations=int(frame.source_video_path.notna().sum()),
         static_court_candidates=int(frame.static_court_candidate.notna().sum()),
         partial_render_cache_candidates=int(frame.partial_render_cache_candidate.notna().sum()),
         extraction_provenance=provenance,render_cache=dict(path=str(cache),fps=fps,first_frame=first,last_frame=last,
                fields={k:list(tracks[k].shape) for k in tracks.files},
                ball_last_column='draw_ball_predicted boolean, per pipeline.py render dump',
                box_last_column='display slot, not independently verified physical identity'),
         limits=['Static image court labels do not establish registration for every clip.',
                 'Partial render caches require alignment/quality validation before reuse; they do not cover eight sources.',
                 'False verified_* flags mean verification is unavailable, not that the physical observation is necessarily wrong.',
                 'No missing measurements or confidence values have been synthesized.'])
    (root/'evidence_inventory.json').write_text(json.dumps(inventory,indent=2))
    print(json.dumps(inventory,indent=2))


if __name__=='__main__':main()
