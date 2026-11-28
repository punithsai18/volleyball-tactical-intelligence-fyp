"""Real first-frame roster regression; no generated detector-training labels."""
import os,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/player_detection_fix';OUT.mkdir(parents=True,exist_ok=True)
os.environ['QT_QPA_PLATFORM']='offscreen';os.environ['VOLLEYTACTIX_DATA_DIR']=str(OUT/'qa_user_data')
from offline_desktop.runtime import NetworkGuard,configure_paths


def main():
    guard=NetworkGuard().install();configure_paths()
    import cv2
    import numpy as np
    from PySide6.QtWidgets import QApplication
    from offline_desktop.engine import preview,analyze
    from offline_desktop.selection import iou
    from offline_desktop.gui import Window
    from offline_desktop.reports import write_pdf
    fixture=json.loads((ROOT/'offline_desktop/tests/fixtures/sample_match_roster.json').read_text())
    video=ROOT/fixture['source'];court=fixture['court_polygon'];roster=fixture['team_selections']
    frame,people=preview(video,(0,0,1,1),court_polygon=court,show_off_court=True)
    for box in roster:assert max(iou(box,p['bbox']) for p in people)>.7
    before=frame.copy();after=frame.copy()
    old=sorted([p for p in people if p['bbox'][3]/frame.shape[0]>=.55],key=lambda p:p['confidence'],reverse=True)[:6]
    for p in old:
        a,b,c,d=map(int,p['bbox']);cv2.rectangle(before,(a,b),(c,d),(0,190,255),3)
    for box in roster:
        a,b,c,d=map(int,box);cv2.rectangle(after,(a,b),(c,d),(80,220,80),3)
    cv2.putText(before,'BEFORE: top-confidence people in lower screen',(15,30),0,.8,(255,255,255),2)
    cv2.putText(after,'AFTER: six reviewed teammates; officials/opponents excluded',(15,30),0,.75,(255,255,255),2)
    cv2.imwrite(str(OUT/'before_after.jpg'),np.vstack([cv2.resize(before,(960,540)),cv2.resize(after,(960,540))]))
    record=analyze(video,fixture['selection'],(0,0,1,1),fixture['jersey'],'Reviewed red/white team',
        progress=lambda n,s:print(n,s,flush=True),court_polygon=court,team_selections=roster)
    assert record['processed_frames']==31 and len(record['approved_track_ids'])==6
    assert record['tracking_pipeline_version']==2
    assert {int(p['track_id']) for p in record['player_analysis']['players']}<=set(record['approved_track_ids'])
    app=QApplication([]);write_pdf(record,OUT/'corrected_player_report.pdf')
    window=Window();window.record=record;window.render_record();window.show();app.processEvents();window.grab().save(str(OUT/'corrected_native_app.png'));window.close();app.processEvents()
    (OUT/'reviewed_tracking_result.json').write_text(json.dumps(record,indent=2))
    assert not guard.attempts
    print('Reviewed roster tracking passed:',record['approved_track_ids'],record['selected_player']['counts'],flush=True)


if __name__=='__main__':main()
