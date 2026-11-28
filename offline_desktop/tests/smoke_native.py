"""Real-video native engine smoke test with Python networking disabled."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
from pathlib import Path
import json
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/offline_desktop';OUT.mkdir(parents=True,exist_ok=True)
os.environ['VOLLEYTACTIX_DATA_DIR']=str(OUT/'smoke_user_data')
from offline_desktop.runtime import NetworkGuard,configure_paths


def main():
    guard=NetworkGuard().install();configure_paths()
    from PySide6.QtWidgets import QApplication
    from offline_desktop.engine import preview,analyze
    from offline_desktop.gui import Window
    from offline_desktop.reports import write_pdf,write_csv,render_html
    from offline_desktop.storage import Database
    app=QApplication([])
    video=ROOT/'app/static/raw_match_sample.mp4';roi=(0,.55,1,1)
    fixture=json.loads((ROOT/'offline_desktop/tests/fixtures/sample_match_roster.json').read_text())
    frame,people=preview(video,roi,court_polygon=fixture['court_polygon'],show_off_court=True)
    assert people,'No initial player candidates'
    record=analyze(video,fixture['selection'],roi,fixture['jersey'],'Reviewed team',progress=lambda n,s:print(n,s,flush=True),
                   court_polygon=fixture['court_polygon'],team_selections=fixture['team_selections'])
    assert record['processed_frames']==31
    assert record['model_used']=='HistGradientBoosting'
    assert all(value is None for value in record['individual_actions']['counts'].values())
    assert record['narrative']['method']=='deterministic template'
    db=Database();record=db.save(record)
    write_pdf(record,OUT/'native_player_report.pdf');write_csv(record,OUT/'native_player_report.csv')
    (OUT/'native_player_report.html').write_text(render_html(record),encoding='utf-8')
    window=Window();window.record=record;window.render_record();window.show();app.processEvents()
    window.grab().save(str(OUT/'native_desktop.png'));window.close();app.processEvents()
    assert not guard.attempts,guard.attempts
    (OUT/'native_smoke.json').write_text(json.dumps(dict(processed_frames=31,network_attempts=guard.attempts,
        preview_candidates=len(people),selected_track=record['selected_player']['track_id'],
        episode_counts=record['selected_player']['counts'],individual_actions=record['individual_actions'],
        narrative_method=record['narrative']['method'],inference_errors=record['inference_errors']),indent=2))
    print('Native offline video analysis, SQLite and PDF smoke test passed',flush=True)


if __name__=='__main__':main()
