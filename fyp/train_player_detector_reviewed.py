"""Train a candidate only from reviewed, source-disjoint detector annotations.

Tactical coordinate CSVs are not player bounding-box supervision. This entry
point refuses missing data, unchecked labels, split leakage and class-map drift.
It never replaces deployed weights automatically.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import uuid
import yaml

ROOT=Path(__file__).resolve().parents[1]


def audit(data):
    errors=[];summary={'dataset':str(data),'errors':errors,'status':'blocked'}
    if not data.is_file():errors.append('Detector data.yaml and labeled images are missing. Coordinate CSVs cannot train the player detector.');return summary
    config=yaml.safe_load(data.read_text(encoding='utf-8'))
    if config.get('annotation_policy')!='all_active_players_both_teams':
        errors.append('annotation_policy must confirm all active players on BOTH teams are labeled; opponents are not negative examples')
    base=Path(config.get('path',data.parent));base=base if base.is_absolute() else data.parent/base;base=base.resolve()
    manifest=base/'source_groups.csv'
    if not manifest.is_file():errors.append('Missing source_groups.csv: image,source_group,split,reviewed,hard_negative');return summary
    with manifest.open(encoding='utf-8-sig') as handle:rows=list(csv.DictReader(handle))
    index={row['image'].replace('\\','/'):row for row in rows}
    groups={};hashes={};counts={};negatives={};instances={};names=config.get('names',{})
    if isinstance(names,list):names=dict(enumerate(names))
    summary['names']=names
    if not any(str(name).lower() in ('person','player','players') for name in names.values()):errors.append('No person/player training class defined')
    for split in ('train','val','test'):
        directory=base/str(config.get(split,''))
        images=sorted(p for p in directory.rglob('*') if p.suffix.lower() in ('.jpg','.jpeg','.png','.bmp')) if config.get(split) and directory.is_dir() else []
        counts[split]=len(images);negatives[split]=0;instances[split]={int(k):0 for k in names}
        if not images:errors.append('No images in '+split);continue
        for image in images:
            relative=image.resolve().relative_to(base).as_posix();row=index.get(relative)
            if row is None or row.get('reviewed','').lower()!='true':errors.append('Image annotations not reviewed: '+relative);continue
            group=row.get('source_group','').strip()
            if not group or row.get('split')!=split:errors.append('Invalid source-group metadata: '+relative)
            if group in groups and groups[group]!=split:errors.append('Source video leaks across splits: '+group)
            groups[group]=split
            digest=hashlib.sha256(image.read_bytes()).hexdigest()
            if digest in hashes and hashes[digest]!=split:errors.append('Duplicate image bytes across splits: '+relative)
            hashes[digest]=split
            negatives[split]+=row.get('hard_negative','').lower()=='true'
            parts=list(image.parts)
            if 'images' not in parts:errors.append('Images must have a corresponding labels directory: '+relative);continue
            parts[len(parts)-1-parts[::-1].index('images')]='labels';label=Path(*parts).with_suffix('.txt')
            if not label.is_file():errors.append('Missing label file: '+relative);continue
            for line in label.read_text().splitlines():
                if not line.strip():continue
                try:
                    values=list(map(float,line.split()));category=int(values[0]);coordinates=values[1:]
                    assert values[0]==category and category in {int(k) for k in names}
                    assert len(coordinates)==4 or len(coordinates)>=6 and len(coordinates)%2==0
                    assert all(0<=number<=1 for number in coordinates)
                    if len(coordinates)==4:assert coordinates[2]>0 and coordinates[3]>0
                    instances[split][category]+=1
                except (ValueError,AssertionError):errors.append('Invalid detection annotation: '+str(label))
    if not negatives.get('train') or not negatives.get('test'):errors.append('Reviewed referee/bench hard-negative scenes are required in train and held-out test; opposing players remain positive labels')
    for split,classes in instances.items():
        if any(count==0 for count in classes.values()):errors.append('Every trained class must have reviewed examples in '+split)
    summary.update(images=counts,source_groups=groups,hard_negative_images=negatives,class_instances=instances,status='ready' if not errors else 'blocked')
    return summary


def main():
    parser=argparse.ArgumentParser(__doc__)
    parser.add_argument('--data',type=Path,default=ROOT/'volleyball-detection.yolov11/data.yaml')
    parser.add_argument('--weights',type=Path,default=ROOT/'fyp/volleyball_best.pt')
    parser.add_argument('--epochs',type=int,default=100);parser.add_argument('--device',default='cpu');parser.add_argument('--batch',type=int,default=2)
    parser.add_argument('--check-only',action='store_true');args=parser.parse_args()
    if args.epochs<1 or args.batch<1:parser.error('epochs and batch must be positive')
    out=ROOT/'results/player_detection_fix';out.mkdir(parents=True,exist_ok=True)
    report=audit(args.data);(out/'training_readiness.json').write_text(json.dumps(report,indent=2))
    if report['status']!='ready':print('\n'.join(report['errors']));return 2
    if args.check_only:print(json.dumps(report,indent=2));return 0
    if not args.weights.is_file():raise FileNotFoundError('Local pretrained detector checkpoint required; no automatic download')
    from ultralytics import YOLO
    baseline=YOLO(str(args.weights));normal=lambda value:str(value).lower().replace('person','player')
    trained={int(k):normal(v) for k,v in baseline.names.items()};expected={int(k):normal(v) for k,v in report['names'].items()}
    if trained!=expected:raise ValueError('Class-map mismatch between checkpoint and annotations; explicitly adapt the checkpoint first')
    baseline_test=baseline.val(data=str(args.data.resolve()),split='test',imgsz=1024,device=args.device)
    name='reviewed_candidate_'+uuid.uuid4().hex[:8]
    result=baseline.train(data=str(args.data.resolve()),epochs=args.epochs,patience=20,imgsz=1024,batch=args.batch,
        workers=0,device=args.device,optimizer='AdamW',lr0=.0002,freeze=10,seed=42,cos_lr=True,
        mosaic=.25,close_mosaic=10,degrees=3,translate=.05,scale=.2,fliplr=.5,flipud=0,
        project=str(ROOT/'results/player_detector_training'),name=name)
    candidate=Path(result.save_dir)/'weights/best.pt'
    test=YOLO(str(candidate)).val(data=str(args.data.resolve()),split='test',imgsz=1024,device=args.device)
    (out/'candidate_training.json').write_text(json.dumps(dict(candidate=str(candidate),baseline_heldout_metrics=baseline_test.results_dict,heldout_metrics=test.results_dict,
        deployed=False,reason='Candidate requires source-held-out and tracking review; deployed weights were preserved'),indent=2))
    print('Candidate trained and tested; no automatic deployment:',candidate);return 0


if __name__=='__main__':raise SystemExit(main())
