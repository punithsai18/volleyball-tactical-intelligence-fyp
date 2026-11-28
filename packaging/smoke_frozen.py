"""Run the frozen EXE with developer Python/CUDA paths absent from PATH.

This is a path-isolation check on this workstation, not a clean-PC OS test.
"""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    root=Path(__file__).resolve().parents[1];out=root/'results/offline_desktop';isolated=out/'isolated_working_directory';isolated.mkdir(parents=True,exist_ok=True)
    corrected=root/'dist/player_detection_v3/VolleyTactixOfflineCore/VolleyTactixOfflineCore.exe'
    if not corrected.is_file():corrected=root/'dist/player_detection_v2/VolleyTactixOfflineCore/VolleyTactixOfflineCore.exe'
    executable=corrected if corrected.is_file() else root/'dist/VolleyTactixOfflineCore/VolleyTactixOfflineCore.exe'
    if not executable.is_file():raise FileNotFoundError('Build the native core preview first')
    environment=os.environ.copy();environment.pop('PYTHONHOME',None);environment.pop('PYTHONPATH',None)
    environment['PATH']=str(Path(os.environ.get('SystemRoot',r'C:\Windows'))/'System32')
    environment['VOLLEYTACTIX_DATA_DIR']=str(out/'frozen_user_data')
    output=out/'frozen_self_test.json'
    output.unlink(missing_ok=True)
    command=[str(executable),'--self-test',str(output),'--smoke-video',str(root/'app/static/raw_match_sample.mp4'),
             '--selection-fixture',str(root/'offline_desktop/tests/fixtures/sample_match_roster.json')]
    with (out/'frozen_process.log').open('wb') as log:
        result=subprocess.run(command,cwd=isolated,env=environment,stdout=log,stderr=log,timeout=240)
    if not output.exists():raise RuntimeError('Frozen application produced no self-test result; inspect frozen_process.log')
    data=json.loads(output.read_text())
    if result.returncode or not data.get('passed'):raise RuntimeError(json.dumps(data,indent=2))
    if data.get('tracking_pipeline_version')!=2:raise AssertionError('Corrected tracking pipeline was not packaged')
    # Independent verification that HGB produced classified evidence, not only
    # that the UI launched. pypdf is a developer QA dependency, not app runtime.
    sys.path.insert(0,str(root/'.codex_deps'))
    from pypdf import PdfReader
    pdf_text=' '.join(' '.join(page.extract_text().split()) for page in PdfReader(out/'frozen_player_report.pdf').pages)
    team_text=pdf_text.split('Team-context involvement',1)[1].split('Individual actions',1)[0]
    if 'Unavailable' in team_text or ' 1 ' not in team_text:raise AssertionError('Frozen HGB did not produce classified team evidence')
    data.update(developer_paths_removed=True,clean_pc_test_performed=False,
                hgb_pdf_evidence_verified=True,
                executable_sha256=hashlib.sha256(executable.read_bytes()).hexdigest())
    output.write_text(json.dumps(data,indent=2));print(json.dumps(data,indent=2))
    (executable.parent/'bundle_complete.json').write_text(json.dumps(dict(edition='core',tracking_pipeline_version=2,
        full_release_ready=False,frozen_qa_passed=True),indent=2))


if __name__=='__main__':main()
