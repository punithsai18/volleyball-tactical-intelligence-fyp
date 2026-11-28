"""Inventory actual source footage and detector assets without training labels."""
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
import cv2
import numpy as np
import json

out=ROOT/'results/player_detection_fix';out.mkdir(parents=True,exist_ok=True)
sources=['429f47cb55701719a88cc026c1f8b008.mp4','app/static/raw_match_sample.mp4','app/static/courtix_demo.mp4','app/static/volleyball_poland_brazil.jpg']
tiles=[];records=[]
for i,source in enumerate(sources):
    cap=cv2.VideoCapture(str(ROOT/source));ok,frame=cap.read();fps=cap.get(cv2.CAP_PROP_FPS);total=cap.get(cv2.CAP_PROP_FRAME_COUNT);cap.release()
    if not ok:continue
    cv2.imwrite(str(out/(str(i)+'_source.jpg')),frame)
    tile=cv2.resize(frame,(640,360));cv2.putText(tile,source[:55],(10,25),0,.6,(255,255,255),2);tiles.append(tile)
    records.append(dict(path=source,fps=fps,frames=total))
cv2.imwrite(str(out/'sources.jpg'),np.vstack(tiles))
(out/'source_inventory.json').write_text(json.dumps(records,indent=2))
print(json.dumps(records,indent=2))
