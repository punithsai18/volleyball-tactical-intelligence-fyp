import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import tempfile
import types
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from main import app
import player_routes as routes
import player_analysis as store


class WorkspaceAPITests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(); self.patcher=patch.object(store,'DATA',Path(self.temp.name)); self.patcher.start()
        self.client=TestClient(app)

    def tearDown(self):
        with routes.TASK_LOCK: routes.TASKS.clear()
        self.client.close(); self.patcher.stop(); self.temp.cleanup()

    def completed(self):
        record=store.create('match.mp4','hist_gradient_boosting')
        analysis=store.build_player_analysis([dict(frame=0,players=[dict(track_id=1,confidence=.9)])],
            [dict(frame=0,tactic=store.CLASSES[0],confidence=.8)],1,1)
        record.update(status='completed',progress=100,result=dict(player_analysis=analysis,duration_sec=1,model_used='HGB'))
        store.save(record); return record

    def test_workspace_and_legacy_tools_are_available(self):
        response=self.client.get('/')
        self.assertEqual(response.status_code,200); self.assertIn('Player performance workspace',response.text)
        self.assertEqual(self.client.get('/legacy').status_code,200)

    def test_profile_persists_without_changing_counts(self):
        record=self.completed(); url=f'/api/player-workspace/analyses/{record["id"]}'
        response=self.client.patch(url+'/players/1',json=dict(name='Jordan',jersey='12',notes='Review coverage',identity_confirmed=True,counts={'Coordinated Attack':99}))
        self.assertEqual(response.status_code,200)
        player=self.client.get(url).json()['result']['player_analysis']['players'][0]
        self.assertEqual(player['name'],'Jordan'); self.assertTrue(player['identity_confirmed'])
        self.assertEqual(player['counts'][store.CLASSES[0]],1)
        self.assertEqual(self.client.patch(url+'/players/1',json={'name':'a'*81}).status_code,422)

    def test_report_formats_and_missing_player(self):
        record=self.completed(); base=f'/api/player-workspace/analyses/{record["id"]}/players/1/report'
        for format in ('html','csv','json'):
            response=self.client.get(base+'?format='+format)
            self.assertEqual(response.status_code,200); self.assertIn('attachment;',response.headers['content-disposition'])
        self.assertEqual(self.client.get(base+'?format=invalid').status_code,422)
        self.assertEqual(self.client.get(base.replace('/players/1/','/players/99/')).status_code,404)
        self.assertEqual(self.client.get('/api/player-workspace/analyses/'+'0'*24).status_code,404)

    def test_upload_validation_and_safe_filename(self):
        url='/api/player-workspace/analyses'
        self.assertEqual(self.client.post(url,files={'file':('note.txt',b'abc')}).status_code,422)
        self.assertEqual(self.client.post(url,files={'file':('empty.mp4',b'')}).status_code,422)
        self.assertEqual(self.client.post(url,data={'model_key':'invalid'},files={'file':('a.mp4',b'abc')}).status_code,422)
        with patch.object(routes.WORKER,'submit') as submit:
            response=self.client.post(url,files={'file':('../../match.mp4',b'video bytes')},data={'max_duration_sec':'0'})
            self.assertEqual(response.status_code,202); record=response.json()
            self.assertEqual(record['filename'],'match.mp4'); self.assertEqual(record['status'],'queued')
            submit.assert_called_once(); source=Path(submit.call_args.args[2])
            self.assertTrue(source.is_relative_to(store.DATA)); self.assertEqual(source.read_bytes(),b'video bytes')
            self.assertEqual(self.client.get(url).json()['analyses'][0]['status'],'queued')

    def test_interrupted_job_is_reported_after_restart(self):
        record=store.create('match.mp4','hist_gradient_boosting'); record['status']='running'; store.save(record)
        result=self.client.get('/api/player-workspace/analyses').json()['analyses'][0]
        self.assertEqual(result['status'],'failed'); self.assertIn('restarted',store.load(record['id'])['error'])

    def test_failed_worker_cleans_upload_and_sets_status(self):
        record=store.create('broken.mp4','hist_gradient_boosting'); source=store.DATA/'broken.mp4'; source.write_bytes(b'bad')
        def fail(*args,**kwargs): raise ValueError('decoder failed')
        with patch.dict(sys.modules,{'video_service':types.SimpleNamespace(process_video_file=fail)}),self.assertLogs(level='ERROR'):
            routes.run_job(record['id'],source,30,True)
        self.assertFalse(source.exists()); self.assertEqual(store.load(record['id'])['status'],'failed')


if __name__=='__main__': unittest.main()
