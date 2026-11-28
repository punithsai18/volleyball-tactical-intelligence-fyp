import os
os.environ.setdefault('QT_QPA_PLATFORM','offscreen')
import json
from pathlib import Path
import socket
import tempfile
import unittest
import types
from unittest.mock import patch
from offline_desktop.runtime import NetworkGuard
from offline_desktop.storage import Database
from offline_desktop.recognition import unavailable_actions
from offline_desktop.narrative import compose
from offline_desktop.reports import render_html,write_pdf


def fixture():
    player=dict(track_id='7',counts={'Coordinated Attack':2,'Coordinated Defense':0,'Delayed Support':0,'Spacing Breakdown':0},
        seconds_by_class={'Coordinated Attack':3.,'Coordinated Defense':0.,'Delayed Support':0.,'Spacing Breakdown':0.},
        observed_seconds=4.,coverage=.8,events=[],notes='<script>not HTML</script>')
    return dict(filename='match.mp4',jersey='12',team='Near side',duration_sec=5.,processed_frames=150,
                selected_player=player,individual_actions=unavailable_actions(),player_analysis={'unclassified_seconds':2.},
                narrative=compose(player,use_llm=False))


class OfflineTests(unittest.TestCase):
    def test_network_connections_are_denied(self):
        guard=NetworkGuard().install()
        try:
            with self.assertRaises(OSError):socket.create_connection(('example.com',443))
            with self.assertRaises(OSError):socket.getaddrinfo('example.com',443)
            with socket.socket() as handle:
                with self.assertRaises(OSError):handle.connect(('127.0.0.1',8000))
            self.assertEqual(len(guard.attempts),3)
        finally:guard.restore()

    def test_unknown_actions_are_null_not_zero(self):
        result=unavailable_actions();self.assertTrue(all(value is None for value in result['counts'].values()))
        html=render_html(fixture());self.assertIn('Unavailable',html);self.assertNotIn('<script>',html)

    def test_failed_action_model_retains_unavailable_counts(self):
        from offline_desktop.recognition import safe_recognize_actions
        with patch('offline_desktop.recognition.recognize_actions',side_effect=ValueError('bad checkpoint')):
            result=safe_recognize_actions('unused',{},10,30)
        self.assertEqual(result['status'],'unavailable');self.assertTrue(all(v is None for v in result['counts'].values()))

    def test_sqlite_persistence(self):
        with tempfile.TemporaryDirectory() as folder:
            db=Database(Path(folder));record=db.save(fixture());second=Database(Path(folder))
            self.assertEqual(second.get(record['id'])['jersey'],'12')
            self.assertEqual(len(second.list()),1)
            record['selected_player']['notes']='review';db.save(record,record['id'])
            self.assertEqual(len(second.list()),1)

    def test_missing_llm_uses_grounded_template(self):
        with patch('offline_desktop.narrative.asset',return_value=Path('missing_test_model.gguf')):
            narrative=compose(fixture()['selected_player'])
        self.assertEqual(narrative['method'],'deterministic template')
        self.assertIn('2 episode(s)',' '.join(narrative['paragraphs']))
        self.assertIn('unavailable',' '.join(narrative['paragraphs']))

    def test_llm_cannot_introduce_invented_facts(self):
        closed=[]
        class FakeLlama:
            def __init__(self,**kwargs):pass
            def create_chat_completion(self,**kwargs):
                return {'choices':[{'message':{'content':'{"fact_ids":["invented_99_spikes"]}'}}]}
            def close(self):closed.append(True)
        with tempfile.TemporaryDirectory() as folder:
            model=Path(folder)/'test.gguf';model.touch()
            with patch('offline_desktop.narrative.asset',return_value=model),patch('offline_desktop.narrative.importlib.util.find_spec',return_value=True),patch.dict('sys.modules',{'llama_cpp':types.SimpleNamespace(Llama=FakeLlama)}):
                narrative=compose(fixture()['selected_player'])
        self.assertEqual(narrative['method'],'deterministic template');self.assertEqual(closed,[True])
        self.assertNotIn('99_spikes',' '.join(narrative['paragraphs']))

    def test_unknown_team_counts_remain_unavailable(self):
        record=fixture();p=record['selected_player']
        p['counts']={name:None for name in p['counts']};p['seconds_by_class']={name:None for name in p['seconds_by_class']}
        record['narrative']=compose(p,use_llm=False)
        page=render_html(record)
        self.assertGreaterEqual(page.count('Unavailable'),4)
        self.assertNotIn('None episode',page)

    def test_native_pdf_without_browser(self):
        from PySide6.QtWidgets import QApplication
        app=QApplication.instance() or QApplication([])
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'report.pdf';write_pdf(fixture(),path)
            self.assertTrue(path.read_bytes().startswith(b'%PDF'))


if __name__=='__main__':unittest.main()
