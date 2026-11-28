"""Exercise a real upload, processing progress and persisted analysis in browser."""
import json
from pathlib import Path
import httpx
from playwright.sync_api import sync_playwright

BASE='http://127.0.0.1:8767'; OUT=Path('results/app_workspace_qa')


def main():
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
        page=browser.new_page(viewport={'width':1512,'height':1100}); errors=[]
        page.on('pageerror',lambda error:errors.append(str(error)))
        page.goto(BASE,wait_until='networkidle')
        page.get_by_role('button',name='New analysis',exact=True).click()
        page.locator('#videoFile').set_input_files('app/static/raw_match_sample.mp4')
        page.locator('#durationSelect').select_option('0')
        with page.expect_response(lambda response:response.request.method=='POST' and response.url.endswith('/api/player-workspace/analyses')) as posted:
            page.locator('#uploadSubmit').click()
        response=posted.value; assert response.status==202,response.text(); record=response.json()
        page.locator('#jobPanel:not([hidden])').wait_for(timeout=15000)
        page.screenshot(path=str(OUT/'upload_processing.png'))
        page.locator('#analysisWorkspace:not([hidden])').wait_for(timeout=240000)
        page.wait_for_function("document.querySelector('#matchName').textContent === 'raw_match_sample.mp4'")
        assert page.locator('.roster-item').count()==6
        saved=httpx.get(f'{BASE}/api/player-workspace/analyses/'+record['id']).json()
        assert saved['status']=='completed' and saved['result']['processed_frames']==31
        assert saved['result']['player_analysis']['classified_seconds']>0
        assert all(player['total_episodes']==1 for player in saved['result']['player_analysis']['players'])
        assert all(not player['identity_confirmed'] for player in saved['result']['player_analysis']['players'])
        assert saved['result']['inference_errors']==0
        for ext in ('html','csv','json'):
            download=httpx.get(f"{BASE}/api/player-workspace/analyses/{record['id']}/players/1/report?format={ext}")
            download.raise_for_status(); (OUT/('example_player_report.'+ext)).write_bytes(download.content)
        page.screenshot(path=str(OUT/'workspace_uploaded_match.png'),full_page=True)
        assert not errors,errors
        # Persistence after the earlier server restart is also required.
        analyses=httpx.get(BASE+'/api/player-workspace/analyses').json()['analyses']
        assert len([a for a in analyses if a['status']=='completed'])>=2
        (OUT/'upload_checks.json').write_text(json.dumps(dict(analysis_id=record['id'],processed_frames=31,
            players=6,zero_inference_errors=True,full_video_option=True,persisted_prior_analysis=True,page_errors=errors),indent=2))
        browser.close()
    print('Real upload and processing checks passed')


if __name__=='__main__': main()
