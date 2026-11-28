"""Real-video check: one reviewed player tracks without invented team counts."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from offline_desktop.runtime import NetworkGuard,configure_paths

def main():
    guard=NetworkGuard().install();configure_paths()
    from offline_desktop.engine import analyze
    fixture=json.loads((ROOT/'offline_desktop/tests/fixtures/sample_match_roster.json').read_text())
    record=analyze(ROOT/fixture['source'],fixture['selection'],(0,0,1,1),fixture['jersey'],'Reviewed player',
        max_seconds=.2,court_polygon=fixture['court_polygon'],team_selections=[fixture['selection']])
    assert record['processed_frames']>0 and len(record['approved_track_ids'])==1
    assert record['analysis_scope']=='player_tracking_only'
    assert record['selected_player']['observed_seconds']>0
    assert all(value is None for value in record['selected_player']['counts'].values())
    assert record['inference_errors']==0 and not guard.attempts
    (ROOT/'results/player_detection_fix/single_player_result.json').write_text(json.dumps(record,indent=2))
    print('Single-player tracking passed; team-context counts explicitly unavailable')

if __name__=='__main__':main()
