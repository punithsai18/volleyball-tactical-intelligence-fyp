"""Refresh native GUI/PDF artifacts from an already analyzed local record."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
OUT=ROOT/'results/offline_desktop'
os.environ['VOLLEYTACTIX_DATA_DIR']=str(OUT/'smoke_user_data')
from offline_desktop.runtime import NetworkGuard,configure_paths
guard=NetworkGuard().install();configure_paths()
from PySide6.QtWidgets import QApplication
from offline_desktop.gui import Window
from offline_desktop.storage import Database
from offline_desktop.reports import write_pdf
app=QApplication([]);db=Database();record=db.get(db.list()[0]['id']);window=Window();window.record=record;window.render_record();window.show();app.processEvents()
window.grab().save(str(OUT/'native_desktop.png'));write_pdf(record,OUT/'native_player_report.pdf');window.close();app.processEvents()
assert not guard.attempts
