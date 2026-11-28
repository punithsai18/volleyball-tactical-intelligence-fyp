"""Native UI regression: reviewed court/roster and no stale playback boxes."""
import os,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/player_detection_fix';os.environ['QT_QPA_PLATFORM']='offscreen';os.environ['VOLLEYTACTIX_DATA_DIR']=str(OUT/'ui_qa_data')
from offline_desktop.runtime import NetworkGuard,configure_paths


def main():
    guard=NetworkGuard().install();configure_paths()
    from PySide6.QtWidgets import QApplication
    from PySide6.QtCore import Qt,QPoint
    from PySide6.QtTest import QTest
    from offline_desktop.gui import Window
    from offline_desktop.engine import preview
    from offline_desktop.selection import iou
    fixture=json.loads((ROOT/'offline_desktop/tests/fixtures/sample_match_roster.json').read_text())
    app=QApplication([]);window=Window();window.show();app.processEvents()
    window.video=str(ROOT/fixture['source']);window.open_video(window.video)
    pending=[]
    original_start=window.start_task
    window.start_task=lambda fn,done:pending.append((fn,done))
    window.find_players()
    assert window.canvas.calibrating and window.detect_after_court
    rect=window.canvas.image_rect()
    # A common click order crosses the diagonal; the UI must reorder it.
    for x,y in [fixture['court_polygon'][i] for i in (0,2,1,3)]:
        QTest.mouseClick(window.canvas,Qt.MouseButton.LeftButton,pos=QPoint(int(rect.x()+x*rect.width()),int(rect.y()+y*rect.height())))
    assert len(window.canvas.court_points)==4
    app.processEvents()
    assert len(pending)==1,'Finishing court setup must automatically start detection'
    assert not window.detect_after_court
    window.start_task=original_start
    window.show_outside.setChecked(True)
    frame,people=preview(window.video,(0,0,1,1),court_polygon=window.canvas.court_points,show_off_court=True)
    window.preview_ready((frame,people))
    chosen=[max(range(len(people)),key=lambda i:iou(box,people[i]['bbox'])) for box in fixture['team_selections']]
    for index in chosen:window.roster.item(index).setCheckState(Qt.CheckState.Checked)
    target=max(range(len(people)),key=lambda i:iou(fixture['selection'],people[i]['bbox']))
    window.roster.setCurrentRow(target);window.jersey.setText('22');window.verified.setChecked(True)
    assert window.run.isEnabled() and len(window.canvas.approved)==6
    for index in chosen:
        if index!=target:window.roster.item(index).setCheckState(Qt.CheckState.Unchecked)
    window.verified.setChecked(True)
    assert window.run.isEnabled() and len(window.canvas.approved)==1,'One selected player must enable tracking'
    for index in chosen:window.roster.item(index).setCheckState(Qt.CheckState.Checked)
    window.verified.setChecked(True)
    app.processEvents();window.grab().save(str(OUT/'reviewed_roster_ui.png'))
    window.next_frame();assert not window.canvas.overlay_active,'First-frame boxes must not follow moving frames'
    window.capture.set(1,0);window.next_frame();assert window.canvas.overlay_active
    extra=next(i for i in range(len(people)) if i not in chosen);window.roster.item(extra).setCheckState(Qt.CheckState.Checked)
    window.verified.setChecked(True);assert not window.run.isEnabled(),'More than six teammates must block analysis'
    window.close();app.processEvents();assert not guard.attempts
    (OUT/'ui_checks.json').write_text(json.dumps(dict(court_calibration=True,guided_detection_after_four_corners=True,reviewed_team_size=6,
        selected_jersey='22',stale_preview_boxes_disabled=True,oversized_roster_blocked=True,network_attempts=guard.attempts),indent=2))
    print('Court/roster/native playback UI regression passed')


if __name__=='__main__':main()
