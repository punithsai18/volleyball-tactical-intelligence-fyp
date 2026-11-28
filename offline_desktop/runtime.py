"""Installed-resource resolution, writable data and process-level network guard."""
import os
from pathlib import Path
import socket
import sys

ROOT=Path(__file__).resolve().parents[1]


def resource_root():
    return Path(getattr(sys,'_MEIPASS',ROOT))


def data_root():
    base=Path(os.environ.get('VOLLEYTACTIX_DATA_DIR') or (Path(os.environ.get('LOCALAPPDATA',Path.home()/'.local'/'share'))/'VolleyTactixOffline'))
    base.mkdir(parents=True,exist_ok=True)
    return base


def asset(name):
    paths={'players':'models/player_yolo.pt','ball':'models/ball_yolo.pt','hgb':'models/tactical_hgb.joblib',
           'ocr':'models/jersey_ocr/model.onnx','ocr_alphabet':'models/jersey_ocr/alphabet.txt',
           'actions':'models/individual_actions.pt','action_contract':'models/action_contract.json',
           'llm':'models/llm/report_model.gguf'}
    path=resource_root()/paths[name]
    # Source checkout only; frozen editions never search the user's checkout.
    if not getattr(sys,'frozen',False) and not path.exists():
        legacy={'players':'OUTPUTS/yolo11m-pose.pt','ball':'fyp/volleyball_best.pt',
                'hgb':'ALL_13_MODELS/ML_models/hist_gradient_boosting.joblib'}
        if name in legacy: path=ROOT/legacy[name]
    return path


class NetworkGuard:
    """Deny Python socket networking, including localhost; no local server needed.

    This complements network-disconnected OS testing, not an OS firewall.
    """
    def __init__(self): self.originals=[]; self.attempts=[]
    def install(self):
        def denied(*args,**kwargs):
            self.attempts.append(str(args[1:2])); raise OSError('Networking is disabled in VolleyTactix Offline')
        for target,name in [(socket,'create_connection'),(socket,'getaddrinfo'),(socket.socket,'connect'),
                            (socket.socket,'connect_ex'),(socket.socket,'sendto')]:
            self.originals.append((target,name,getattr(target,name))); setattr(target,name,denied)
        os.environ.update(HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',YOLO_AUTOINSTALL='false',
                          YOLO_OFFLINE='true',YOLO_VERBOSE='false',YOLO_CONFIG_DIR=str(data_root()/'ultralytics'))
        return self
    def restore(self):
        for target,name,value in reversed(self.originals): setattr(target,name,value)
        self.originals=[]


def configure_paths():
    for folder in ('fyp','app'):
        value=str(resource_root()/folder)
        if value not in sys.path: sys.path.insert(0,value)


def ensure_font():
    from PySide6.QtGui import QFontDatabase
    path=resource_root()/'offline_desktop/resources/DejaVuSans.ttf'
    if not path.is_file():raise FileNotFoundError('Bundled report font is missing')
    families=QFontDatabase.families()
    if 'DejaVu Sans' not in families:
        if QFontDatabase.addApplicationFont(str(path))<0:raise RuntimeError('Bundled font could not load')
    return 'DejaVu Sans'
