"""Fetch small official dataset resources; never fetch the 57.76 GB archive."""
import hashlib,json,re,shutil,zipfile
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parents[1]
FOLDER='https://drive.google.com/drive/folders/1rmsrG1mgkwxOKhsr-QYoi9Ss92wQmCOS'

def main():
    out=ROOT/'datasets/player_actions/public_reference';out.mkdir(parents=True,exist_ok=True)
    report={'source':FOLDER,'free_gib':round(shutil.disk_usage(ROOT).free/2**30,2),
        'full_archive_display_size':'57.76 GB','full_archive_downloaded':False,
        'original_classes':['waiting','setting','digging','falling','spiking','blocking','jumping','moving','standing'],
        'unsupported_requested_classes':['serve','pass'],'new_weights_trained':False,'resources':[]}
    for name,identifier in [('videos_sample.zip','1gaNwCMGHQPnI4Lmzuv7djUJXHQIcQmSF'),
                            ('volleyball_tracking_annotation.zip','1Ng_NfJpOREolyzVCQ8Sz-GAQne_rA8bv')]:
        entry={'name':name,'file_id':identifier};report['resources'].append(entry)
        path=out/name
        try:
            if not path.exists():
                with requests.get('https://drive.usercontent.google.com/download',params={'id':identifier,'export':'download','confirm':'t'},stream=True,timeout=(15,45)) as response:
                    response.raise_for_status()
                    if 'text/html' in response.headers.get('Content-Type',''):raise ValueError('Google Drive returned an HTML page, not an archive')
                    total=0;temporary=path.with_suffix('.partial')
                    try:
                        with temporary.open('wb') as handle:
                            for block in response.iter_content(1024*1024):
                                total+=len(block)
                                if total>100*1024**2:raise ValueError('Small-resource download exceeded 100 MiB limit')
                                handle.write(block)
                        if not zipfile.is_zipfile(temporary):raise ValueError('Response is not a ZIP archive')
                        temporary.replace(path)
                    finally:temporary.unlink(missing_ok=True)
            with zipfile.ZipFile(path) as archive:
                names=archive.namelist();entry.update(status='downloaded',bytes=path.stat().st_size,
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),members=len(names),
                    expanded_bytes=sum(item.file_size for item in archive.infolist()),member_examples=names[:15],
                    annotation_files=[n for n in names if n.lower().endswith(('.txt','.csv','.json'))][:80])
                texts=[n for n in names if 'readme' in n.lower() or n.endswith('annotations.txt')][:3]
                entry['annotation_examples']={n:archive.read(n).decode('utf-8',errors='replace')[:2500] for n in texts if archive.getinfo(n).file_size<10*1024**2}
        except Exception as exc:entry.update(status='unavailable',error=str(exc))
        print(name,entry['status'],flush=True)
    target=ROOT/'results/player_detection_fix/public_action_data_audit.json'
    target.write_text(json.dumps(report,indent=2),encoding='utf-8');print(target)

if __name__=='__main__':main()
