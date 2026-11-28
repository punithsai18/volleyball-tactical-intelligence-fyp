"""Fit a player box-motion classifier using official source video splits."""
import json
import zipfile
from collections import defaultdict
from pathlib import Path
import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import classification_report
from audit_action_sample import SPLITS

ROOT = Path(__file__).resolve().parents[1]
LABEL = dict(setting="set", digging="dig", spiking="spike", blocking="block")

import sys
sys.path.insert(0,str(ROOT))
from offline_desktop.track_motion import features

def main():
    samples, labels, splits = [], [], []
    archive_path = ROOT / 'datasets/player_actions/public_reference/volleyball_tracking_annotation.zip'
    with zipfile.ZipFile(archive_path) as archive:
        for name in archive.namelist():
            path = Path(name)
            if path.suffix != '.txt' or not path.stem.isdigit():
                continue
            source = int(path.parts[-3])
            split = next(k for k, ids in SPLITS.items() if source in ids)
            tracks = defaultdict(dict)
            for line in archive.read(name).decode().splitlines():
                fields = line.split()
                if len(fields) != 10 or fields[6] != '0':
                    continue
                tracks[fields[0]][int(fields[5])] = (list(map(float, fields[1:5])), fields[9])
            anchor = int(path.stem)
            for rows in tracks.values():
                window = [rows.get(i) for i in range(anchor-8, anchor+8)]
                if any(row is None for row in window):
                    continue
                samples.append(features([row[0] for row in window]))
                labels.append(LABEL.get(rows[anchor][1], 'other'))
                splits.append(split)
    x, y, split = map(np.asarray, (samples, labels, splits))
    best_score = -1
    from sklearn.metrics import f1_score
    for weight in (None, 'balanced'):
        model = ExtraTreesClassifier(n_estimators=90, min_samples_leaf=3, class_weight=weight, n_jobs=2, random_state=42)
        model.fit(x[split=='train'], y[split=='train'])
        score = f1_score(y[split=='val'], model.predict(x[split=='val']), average='macro')
        if score > best_score:
            best, best_score = model, score
    scores = classification_report(y[split=='test'], best.predict(x[split=='test']), output_dict=True, zero_division=0)
    out = ROOT/'results/player_detection_fix'
    joblib.dump(best, out/'track_action_classifier.joblib', compress=3)
    report = dict(examples={k:int(sum(split==k)) for k in SPLITS}, validation_macro_f1=best_score, test=scores)
    (out/'track_action_scores.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report))
if __name__=='__main__':
    main()

