from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files,collect_submodules,copy_metadata,collect_all
import json
root=Path(SPECPATH).parent
datas=[(str(root/'build/offline_staging/models'),'models'),
       (str(root/'offline_desktop/resources'),'offline_desktop/resources')]
for name in ('features.py','ml_classifier.py','train_utils.py','label_clips.py'):
    datas.append((str(root/'fyp'/name),'fyp'))
datas.append((str(root/'app/player_analysis.py'),'app'))
datas+=collect_data_files('ultralytics')+copy_metadata('ultralytics')
hidden=['features','ml_classifier','train_utils','label_clips','player_analysis','ultralytics.trackers.bot_sort','lap',
        'sklearn.ensemble._hist_gradient_boosting.gradient_boosting','sklearn.calibration']
hidden+=collect_submodules('ultralytics.nn')
edition=json.loads((root/'build/offline_staging/models/asset_inventory.json').read_text())['edition']
binaries=[]
if edition=='full':
    llm_data,llm_binaries,llm_hidden=collect_all('llama_cpp');datas+=llm_data;binaries+=llm_binaries;hidden+=llm_hidden
a=Analysis([str(root/'offline_player_app.py')],pathex=[str(root),str(root/'fyp'),str(root/'app')],
           datas=datas,binaries=binaries,hiddenimports=hidden,excludes=['PyQt5','PyQt6','PySide2','tkinter','customtkinter',
           'fastapi','uvicorn','playwright','matplotlib','IPython','pytest','jupyter','pyarrow','numba','llvmlite','tensorflow'])
pyz=PYZ(a.pure)
exe=EXE(pyz,a.scripts,[],exclude_binaries=True,name='VolleyTactixOfflineCore',console=False,disable_windowed_traceback=False)
coll=COLLECT(exe,a.binaries,a.datas,strip=False,upx=False,name='VolleyTactixOfflineCore')
