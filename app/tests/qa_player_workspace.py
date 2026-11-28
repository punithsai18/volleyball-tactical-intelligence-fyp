"""Browser smoke test against an owned local FastAPI preview.

Uses a real analysis and restores temporary profile edits. Screenshots and
downloaded reports stay in results/app_workspace_qa, separate from source.
"""
import json
from pathlib import Path
import httpx
from playwright.sync_api import sync_playwright

BASE='http://127.0.0.1:8767'
OUT=Path('results/app_workspace_qa'); OUT.mkdir(parents=True,exist_ok=True)


def main():
    errors=[]
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
        context=browser.new_context(viewport={'width':1512,'height':1100},accept_downloads=True)
        page=context.new_page(); page.on('pageerror',lambda error:errors.append(str(error)))
        page.route('**/api/player-workspace/analyses',lambda route:route.fulfill(json={'analyses':[]}))
        page.goto(BASE,wait_until='networkidle'); page.locator('#emptyState').wait_for(state='visible')
        page.screenshot(path=str(OUT/'workspace_empty_desktop.png'),full_page=True)
        page.get_by_role('button',name='New analysis',exact=True).click(); page.locator('#uploadDialog').wait_for(state='visible')
        page.screenshot(path=str(OUT/'upload_dialog.png')); page.locator('[data-close="uploadDialog"]').first.click()
        page.unroute('**/api/player-workspace/analyses'); page.reload(wait_until='domcontentloaded')
        page.locator('#analysisWorkspace:not([hidden])').wait_for(timeout=240000)
        page.locator('.roster-item').first.wait_for(timeout=10000)
        assert page.locator('.roster-item').count()>0
        page.screenshot(path=str(OUT/'workspace_player_desktop.png'),full_page=True)
        if page.locator('.roster-item').count()>1: page.locator('.roster-item').nth(1).click()
        page.locator('#editPlayerButton').click()
        original_name=page.locator('#profileName').input_value(); original_jersey=page.locator('#profileJersey').input_value()
        original_reviewed=page.locator('#identityConfirmed').is_checked()
        original_notes=page.locator('#coachNotes').input_value()
        page.locator('#profileName').fill('QA review player'); page.locator('#profileJersey').fill('12')
        page.locator('#identityConfirmed').check(); page.get_by_role('button',name='Save player',exact=True).click()
        page.wait_for_function("document.querySelector('#selectedName').textContent === 'QA review player'")
        page.locator('#coachNotes').fill('QA note: review positioning in the video.'); page.locator('#saveNotes').click()
        page.wait_for_function("document.querySelector('#saveNotes').disabled")
        track_text=page.locator('#selectedTrack').inner_text(); selected_id=track_text.split(' ')[1]
        analysis_id=page.evaluate("localStorage.getItem('volleytactix.analysis')")
        page.reload(wait_until='domcontentloaded'); page.locator('#analysisWorkspace:not([hidden])').wait_for()
        page.get_by_role('button',name='QA review player',exact=False).click()
        assert page.locator('#coachNotes').input_value()=='QA note: review positioning in the video.'
        page.locator('#reportButton').click(); page.locator('#reportDialog').wait_for(state='visible')
        for format,button in [('html','htmlReport'),('csv','csvReport'),('json','jsonReport')]:
            with page.expect_download() as download_info: page.locator('#'+button).click()
            download_info.value.save_as(str(OUT/('player_report.'+format)))
        report=json.loads((OUT/'player_report.json').read_text(encoding='utf-8'))
        assert report['player']['track_id']==selected_id
        assert report['player']['name']=='QA review player'
        assert sum(report['player']['counts'].values())==report['player']['total_episodes']
        page.locator('[data-close="reportDialog"]').click()
        if page.locator('.seek-button').count():
            page.locator('.seek-button').first.click(); page.wait_for_timeout(300); page.locator('#matchVideo').evaluate('(v)=>v.pause()')
        page.locator('#classFilter').select_option('Coordinated Defense')
        assert page.locator('#episodeRows .class-tag').count()==0 or all(x=='Coordinated Defense' for x in page.locator('#episodeRows .class-tag').all_text_contents())
        page.locator('#classFilter').select_option('all')
        # Restore the identity/notes so QA does not invent a real roster name.
        response=httpx.patch(f'{BASE}/api/player-workspace/analyses/{analysis_id}/players/{selected_id}',json=dict(
            name=original_name,jersey=original_jersey,identity_confirmed=original_reviewed,notes=original_notes))
        response.raise_for_status(); page.reload(wait_until='domcontentloaded'); page.locator('#analysisWorkspace:not([hidden])').wait_for()
        page.screenshot(path=str(OUT/'workspace_player_desktop.png'),full_page=True)
        page.locator('[data-view="library"]').click(); assert page.locator('#matchLibrary .library-card').count()>0
        page.locator('[data-view="reports"]').click(); assert page.locator('#reportLibrary .library-card').count()>0
        page.locator('[data-view="players"]').click()
        page.set_viewport_size({'width':390,'height':844})
        page.screenshot(path=str(OUT/'workspace_player_mobile.png'),full_page=True)
        assert page.evaluate('document.documentElement.scrollWidth <= window.innerWidth+1'),'Mobile page overflows horizontally'
        assert not errors,errors
        (OUT/'browser_checks.json').write_text(json.dumps(dict(analysis_id=analysis_id,selected_track=selected_id,
            player_count=page.locator('.roster-item').count(),page_errors=errors,
            checks=['empty state','upload dialog','actual-video analysis','player selection','identity editing',
                    'notes persistence','HTML/CSV/JSON downloads','episode seek','class filter','match library','report library','mobile no overflow']),indent=2))
        browser.close()
    print('Browser checks passed; screenshots and reports:',OUT)


if __name__=='__main__': main()
