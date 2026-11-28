import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import unittest
from player_analysis import build_player_analysis,export_html,export_csv,CLASSES


class ParticipationTests(unittest.TestCase):
    def observations(self,n,**changes):
        return [dict(frame=i,players=[dict(track_id=1,confidence=.9,role='PASSER',lost_frames=0,**changes)]) for i in range(n)]

    def test_overlap_decisions_count_once_and_initial_frames_unclassified(self):
        result=build_player_analysis(self.observations(10),[dict(frame=2,tactic=CLASSES[0],confidence=.8),
            dict(frame=4,tactic=CLASSES[0],confidence=.9),dict(frame=6,tactic=CLASSES[1],confidence=.7)],2,10)
        player=result['players'][0]
        self.assertEqual(player['counts'],dict(zip(CLASSES,[1,1,0,0])))
        self.assertEqual(player['seconds_by_class'][CLASSES[0]],2)
        self.assertEqual(result['unclassified_seconds'],1)
        self.assertEqual(player['total_episodes'],2)
        self.assertEqual(player['observed_seconds'],5)

    def test_occluded_and_low_confidence_tracks_not_counted(self):
        rows=[dict(frame=0,players=[dict(track_id=1,confidence=.9,lost_frames=2)]),
              dict(frame=1,players=[dict(track_id=1,confidence=.1)]),dict(frame=2,players=[dict(track_id=2,confidence=.8)])]
        result=build_player_analysis(rows,[dict(frame=0,tactic=CLASSES[0],confidence=.8)],1,3)
        self.assertEqual([p['track_id'] for p in result['players']],['2'])
        self.assertEqual(result['players'][0]['coverage'],1/3)

    def test_failed_classification_breaks_episode(self):
        decisions=[dict(frame=i,tactic=name,confidence=.8) for i,name in [(0,CLASSES[0]),(2,'Unclassified'),(4,CLASSES[0])]]
        result=build_player_analysis(self.observations(6),decisions,1,6)
        self.assertEqual(result['players'][0]['counts'][CLASSES[0]],2)
        self.assertEqual(result['unclassified_seconds'],2)

    def test_bounded_overlapping_windows_count_each_frame_once(self):
        decisions=[dict(frame=3,start_frame=1,end_frame=4,tactic=CLASSES[0],confidence=.8),
                   dict(frame=5,start_frame=3,end_frame=6,tactic=CLASSES[1],confidence=.7)]
        result=build_player_analysis(self.observations(8),decisions,1,8)
        player=result['players'][0]
        self.assertEqual(player['seconds_by_class'][CLASSES[0]],2)
        self.assertEqual(player['seconds_by_class'][CLASSES[1]],3)
        self.assertEqual(result['unclassified_seconds'],3)
        self.assertEqual(sum(player['counts'].values()),2)

    def test_no_predictions_does_not_fabricate_attack(self):
        result=build_player_analysis(self.observations(8),[],4,8)
        self.assertEqual(result['players'][0]['total_episodes'],0)
        self.assertEqual(result['unclassified_seconds'],2)
        self.assertEqual(build_player_analysis([],[],4,8)['players'],[])

    def test_exports_escape_names_and_include_counting_rule(self):
        result=build_player_analysis(self.observations(4),[dict(frame=0,tactic=CLASSES[0],confidence=.8)],1,4)
        player=result['players'][0]; player.update(name='<script>alert(1)</script>',jersey='=1+1',notes='@unsafe')
        record=dict(id='a'*24,filename='<match>.mp4',created_at='2026-11-24',result=dict(duration_sec=4,model_used='HGB'))
        page=export_html(record,player)
        self.assertNotIn('<script>',page); self.assertIn('&lt;script&gt;',page)
        self.assertIn("'=1+1",export_csv(record,player)); self.assertIn("'@unsafe",export_csv(record,player))
        self.assertIn('not verified individual attacks',page)


if __name__=='__main__': unittest.main()
