"""Second visually reviewed still: near-side yellow team includes blue libero."""
from pathlib import Path
import json
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[2];out=ROOT/'results/player_detection_fix'
records=json.loads((out/'detector_candidates.json').read_text())
source=next(row for row in records if row['source']=='3_source.jpg' and row['model']=='stock_pose')
frame=cv2.imread(str(out/'3_source.jpg'));h,w=frame.shape[:2]
old=[row for row in source['boxes'] if row['bbox'][3]/h>=.55][:6]
# Reviewed from the actual still; not YOLO training or validation ground truth.
reviewed=[source['boxes'][index] for index in (0,1,2,3,4,6)]
tiles=[]
for title,rows,color in [('BEFORE: lower-screen top-confidence rule',old,(0,190,255)),
                         ('AFTER: reviewed yellow teammates plus blue libero',reviewed,(70,220,80))]:
    image=frame.copy()
    for row in rows:
        a,b,c,d=map(int,row['bbox']);cv2.rectangle(image,(a,b),(c,d),color,3)
    cv2.putText(image,title,(15,25),0,.65,(255,255,255),2);tiles.append(cv2.resize(image,(960,540)))
cv2.imwrite(str(out/'yellow_team_before_after.jpg'),np.vstack(tiles))
(out/'visual_review_scope.json').write_text(json.dumps(dict(scope='Two visually reviewed example frames, not a source-disjoint accuracy benchmark',
    red_team_example=dict(before_wrong_team_or_official=3,after_reviewed_teammates=6),
    yellow_team_example=dict(before_opposing_player=1,after_reviewed_teammates=6,libero_included=True),
    new_weights_trained=False),indent=2))
