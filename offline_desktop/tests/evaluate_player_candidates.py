"""Qualitative existing-detector comparison; not a new held-out benchmark."""
from pathlib import Path
import sys,json
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from offline_desktop.runtime import NetworkGuard,asset
from offline_desktop.selection import person_class_id


def main():
    guard=NetworkGuard().install()
    import cv2
    import numpy as np
    from ultralytics import YOLO
    out=ROOT/'results/player_detection_fix';out.mkdir(parents=True,exist_ok=True)
    records=[];tiles=[]
    for source in ['1_source.jpg','3_source.jpg']:
        frame=cv2.imread(str(out/source))
        for name,path in [('stock_pose',asset('players')),('volleyball_specific',asset('ball'))]:
            model=YOLO(str(path));class_id=person_class_id(model.names)
            result=model.predict(frame,classes=[class_id],imgsz=1024,conf=.35,iou=.5,device='cpu',verbose=False)[0]
            boxes=[dict(bbox=list(map(float,b)),confidence=float(c)) for b,c in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy())]
            image=frame.copy()
            for i,row in enumerate(boxes):
                x1,y1,x2,y2=map(int,row['bbox']);cv2.rectangle(image,(x1,y1),(x2,y2),(0,210,255),2);cv2.putText(image,str(i),(x1,max(y1,20)),0,.6,(0,0,0),2)
            cv2.putText(image,name+' / all person candidates (NOT a team)',(10,25),0,.7,(255,255,255),2)
            cv2.imwrite(str(out/(source.replace('.jpg','')+'_'+name+'.jpg')),image)
            tiles.append(cv2.resize(image,(640,360)))
            records.append(dict(source=source,model=name,class_names=model.names,person_class_id=class_id,boxes=boxes))
            del model
    cv2.imwrite(str(out/'detector_comparison.jpg'),np.vstack([np.hstack(tiles[:2]),np.hstack(tiles[2:])]))
    (out/'detector_candidates.json').write_text(json.dumps(records,indent=2))
    assert not guard.attempts
    print([(r['source'],r['model'],len(r['boxes'])) for r in records])


if __name__=='__main__':main()
