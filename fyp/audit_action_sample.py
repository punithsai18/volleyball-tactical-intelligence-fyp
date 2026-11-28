"""Join official sample images to tracking metadata without inventing action labels."""
import collections,json,shutil,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
SPLITS={'train':{1,3,6,7,10,13,15,16,18,22,23,31,32,36,38,39,40,41,42,48,50,52,53,54},
        'val':{0,2,8,12,17,19,24,26,27,28,30,33,46,49,51},
        'test':{4,5,9,11,14,20,21,25,29,34,35,37,43,44,45,47}}

def main():
    data=ROOT/'datasets/player_actions/public_reference'
    rows=[];clips=set();classes=collections.Counter();splits=collections.Counter()
    with zipfile.ZipFile(data/'videos_sample.zip') as images,zipfile.ZipFile(data/'volleyball_tracking_annotation.zip') as tracks:
        available={n for n in images.namelist() if n.endswith('.jpg') and len(n.split('/'))==4}
        for folder in sorted({str(Path(n).parent).replace('\\','/') for n in available}):
            _,source,anchor=folder.split('/')
            name=next(n for n in tracks.namelist() if n.endswith('/'+source+'/'+anchor+'/'+anchor+'.txt'))
            split=next(k for k,v in SPLITS.items() if int(source) in v)
            clips.add((source,anchor));splits[split]+=1
            for line in tracks.read(name).decode().splitlines():
                parts=line.split()
                if len(parts)!=10:raise ValueError('Unexpected tracking annotation format')
                tid,x1,y1,x2,y2,frame,lost,grouping,generated,label=parts
                image=folder+'/'+frame+'.jpg'
                if image not in available or int(lost):continue
                row=dict(image_archive='videos_sample.zip',image_member=image,source_group=source,clip_anchor=anchor,
                    player_id=tid,frame=int(frame),bbox=list(map(int,(x1,y1,x2,y2))),split=split,
                    source_action=label,box_interpolated=bool(int(generated)),label_scope='original_keyframe_action',
                    dense_action_boundaries_verified=False)
                rows.append(row);classes[label]+=1
    (data/'sample_frame_manifest.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf-8')
    report=dict(sample_clips=len(clips),source_groups=sorted({s for s,a in clips}),clips_by_official_split=dict(splits),
        player_frame_rows=len(rows),player_frame_class_counts=dict(classes),new_weights_trained=False,
        ready_for_heldout_training=False,reason='Sample contains only official training sources; validation/test images and some action classes are missing.',
        action_boundary_note='Trajectory rows repeat original action labels. This is not verification of dense action boundaries or event counts.',
        full_download_status='Official Google Drive returned a quota-exceeded HTML page; old SFU host failed DNS resolution.',
        c_drive_free_gib=round(shutil.disk_usage('C:/').free/2**30,1))
    target=ROOT/'results/player_detection_fix/action_sample_manifest_audit.json';target.write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()
