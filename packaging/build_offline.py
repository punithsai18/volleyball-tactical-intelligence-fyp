"""Developer build: --edition core is an explicitly incomplete preview.

--edition full refuses to build while any mandatory model/license/validation
record is missing. No models are downloaded by this script or the installed app.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import importlib.util
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from offline_desktop.runtime import asset
from offline_desktop.capabilities import release_readiness


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as handle:
        for chunk in iter(lambda:handle.read(1024*1024),b''):digest.update(chunk)
    return digest.hexdigest()


def main():
    parser=argparse.ArgumentParser(__doc__);parser.add_argument('--edition',choices=['core','full'],default='full');parser.add_argument('--check-only',action='store_true');parser.add_argument('--installer',action='store_true');parser.add_argument('--dist-dir',type=Path,default=ROOT/'dist');args=parser.parse_args()
    distribution=args.dist_dir.resolve()
    readiness=release_readiness(); out=ROOT/'results/offline_desktop';out.mkdir(parents=True,exist_ok=True)
    (out/'release_readiness.json').write_text(json.dumps(readiness,indent=2))
    if args.edition=='full' and not readiness['full_release_ready']:
        print('FULL RELEASE BLOCKED:\n'+'\n'.join(readiness['blockers']));return 2
    if args.check_only:print(json.dumps(readiness,indent=2));return 0
    if shutil.disk_usage(ROOT).free<5*1024**3:raise RuntimeError('At least 5 GB free space is needed for this build')
    staging=ROOT/'build/offline_staging/models';staging.mkdir(parents=True,exist_ok=True)
    mapping={'players':'player_yolo.pt','ball':'ball_yolo.pt','hgb':'tactical_hgb.joblib'}
    manifest={}
    for key,target in mapping.items():
        source=asset(key)
        if not source.is_file():raise FileNotFoundError('Required core asset missing: '+key)
        shutil.copy2(source,staging/target);manifest[target]=dict(sha256=sha(source),bytes=source.stat().st_size,redistribution_review='pending')
    # This implementation intentionally keeps full-edition release gated until
    # asset and runtime integration has been reviewed. Core never claims full.
    if args.edition=='full':
        shutil.copytree(ROOT/'models',staging,dirs_exist_ok=True)
        for key,target in [('ocr','jersey_ocr/model.onnx'),('ocr_alphabet','jersey_ocr/alphabet.txt'),
                           ('actions','individual_actions.pt'),('action_contract','action_contract.json'),('llm','llm/report_model.gguf')]:
            destination=staging/target;destination.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(asset(key),destination)
        shutil.copy2(ROOT/'models/release_manifest.json',staging/'release_manifest.json')
    (staging/'asset_inventory.json').write_text(json.dumps(dict(edition=args.edition,assets=manifest,release_ready=readiness['full_release_ready']),indent=2))
    subprocess.run([sys.executable,'-m','PyInstaller','--noconfirm','--workpath',str(ROOT/'build/offline_pyinstaller'),
                    '--distpath',str(distribution),str(ROOT/'packaging/offline_desktop.spec')],cwd=ROOT,check=True)
    # New TorchVision wheels use _C_stable/image_stable; current PyInstaller
    # hooks still look for _C/image. These are loaded by torch.ops rather than
    # Python imports, so explicitly preserve the native files and codec DLLs.
    vision=Path(importlib.util.find_spec('torchvision').origin).parent
    destination=distribution/'VolleyTactixOfflineCore/_internal/torchvision';destination.mkdir(parents=True,exist_ok=True)
    for pattern in ('*.pyd','*.dll'):
        for binary in vision.glob(pattern):shutil.copy2(binary,destination/binary.name)
    (distribution/'VolleyTactixOfflineCore/bundle_complete.json').write_text(json.dumps(dict(edition=args.edition,
        tracking_pipeline_version=2,full_release_ready=readiness['full_release_ready']),indent=2))
    print('Built native offline CORE PREVIEW at',distribution/'VolleyTactixOfflineCore')
    if args.installer:
        compiler=shutil.which('ISCC') or r'C:\Program Files (x86)\Inno Setup 6\ISCC.exe'
        if not Path(compiler).is_file():raise FileNotFoundError('Inno Setup compiler not installed; one-folder build is available')
        subprocess.run([compiler,'/DAppSource='+str(distribution/'VolleyTactixOfflineCore'),str(ROOT/'packaging/VolleyballAI.iss')],cwd=ROOT/'packaging',check=True)
    return 0


if __name__=='__main__':sys.exit(main())
