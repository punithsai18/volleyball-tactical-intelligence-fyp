"""Save a real, unnamed-track example report and a print-to-PDF QA artifact."""
import json
from pathlib import Path
import httpx
from playwright.sync_api import sync_playwright


def main():
    out=Path('results/app_workspace_qa'); base='http://127.0.0.1:8767'
    analyses=httpx.get(base+'/api/player-workspace/analyses').json()['analyses']
    record=next(row for row in analyses if row['status']=='completed')
    for format in ('html','csv','json'):
        response=httpx.get(f'{base}/api/player-workspace/analyses/{record["id"]}/players/1/report?format={format}')
        response.raise_for_status(); (out/('example_player_report.'+format)).write_bytes(response.content)
    report=json.loads((out/'example_player_report.json').read_text())
    assert report['player']['name']=='' and report['player']['identity_confirmed'] is False
    with sync_playwright() as p:
        browser=p.chromium.launch(headless=True,executable_path=r'C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe')
        page=browser.new_page(viewport={'width':1100,'height':900})
        page.set_content((out/'example_player_report.html').read_text(encoding='utf-8'),wait_until='load')
        page.screenshot(path=str(out/'player_report_preview.png'),full_page=True)
        page.pdf(path=str(out/'example_player_report.pdf'),format='A4',print_background=True)
        browser.close()
    assert (out/'example_player_report.pdf').read_bytes().startswith(b'%PDF')
    print('Saved real-track example report in HTML, CSV, JSON and PDF')


if __name__=='__main__': main()
