from pathlib import Path
import json,zipfile,cv2,numpy as np,joblib
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
p=Path('datasets/player_actions/public_reference')
rows=[json.loads(s) for s in (p/'sample_frame_manifest.jsonl').read_text().splitlines()]
X=[];y=[];groups=[]
with zipfile.ZipFile(p/'videos_sample.zip') as archive:
 for r in rows:
  if r['frame']!=int(r['clip_anchor']):continue
  frame=cv2.imdecode(np.frombuffer(archive.read(r['image_member']),np.uint8),0)
  a,b,c,d=r['bbox']; crop=frame[max(0,b):d,max(0,a):c]
  if not crop.size:continue
  crop=cv2.resize(crop,(32,64))
  X.append(np.stack(np.gradient(cv2.resize(crop,(8,16)).astype(float))).ravel())
  y.append({'setting':'set','blocking':'block','spiking':'spike','digging':'dig'}.get(r['source_action'],'other'));groups.append(r['source_group'])
X=np.array(X);y=np.array(y);groups=np.array(groups);pred=y.copy()
def model():return make_pipeline(StandardScaler(),LogisticRegression(class_weight='balanced',max_iter=1000,random_state=42))
for g in np.unique(groups):
 mask=groups==g
 pred[mask]=model().fit(X[~mask],y[~mask]).predict(X[mask])
out=Path('results/player_detection_fix')
joblib.dump(model().fit(X,y),out/'sample_action_baseline.joblib')
report=classification_report(y,pred,output_dict=True,zero_division=0)
(out/'sample_action_scores.json').write_text(json.dumps(report,indent=2))
print(len(y),report['accuracy'],report['macro avg']['f1-score'])

