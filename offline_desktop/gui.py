"""Native Qt Widgets application; deliberately no WebEngine or local server."""
from pathlib import Path
import threading
from PySide6.QtCore import Qt,QThread,Signal,QTimer,QRectF,QPointF,QSize
from PySide6.QtGui import QImage,QPixmap,QPainter,QPen,QColor,QIcon,QIntValidator,QPolygonF
from PySide6.QtWidgets import (QApplication,QMainWindow,QWidget,QVBoxLayout,QHBoxLayout,QGridLayout,QLabel,
    QPushButton,QFileDialog,QComboBox,QLineEdit,QCheckBox,QListWidget,QListWidgetItem,QProgressBar,
    QPlainTextEdit,QScrollArea,QMessageBox,QSlider,QSplitter,QGroupBox)
from .storage import Database
from .capabilities import inventory,release_readiness
from .reports import text,write_pdf,write_csv,render_html,individual_action_display


def pixmap(frame):
    import cv2
    rgb=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB); h,w=rgb.shape[:2]
    return QPixmap.fromImage(QImage(rgb.data,w,h,rgb.strides[0],QImage.Format.Format_RGB888).copy())


class Canvas(QLabel):
    selected=Signal(int); region=Signal(object)
    def __init__(self):
        super().__init__(); self.frame=None; self.people=[]; self.index=-1; self.roi=(0,.55,1,1); self.drawing=False; self.start=None
        self.court_points=[];self.calibrating=False;self.approved=set();self.overlay_active=True
        self.setMinimumSize(450,260); self.setAlignment(Qt.AlignmentFlag.AlignCenter); self.setText('Choose a local volleyball video to begin')
        self.setStyleSheet('background:#132c26;color:#c5d6cf;border-radius:12px;')
    def image_rect(self):
        if self.frame is None: return QRectF()
        h,w=self.frame.shape[:2]; factor=min(self.width()/w,self.height()/h)
        return QRectF((self.width()-w*factor)/2,(self.height()-h*factor)/2,w*factor,h*factor)
    def paintEvent(self,event):
        super().paintEvent(event)
        if self.frame is None: return
        painter=QPainter(self); rect=self.image_rect(); painter.drawPixmap(rect.toRect(),pixmap(self.frame))
        if not self.overlay_active:return
        painter.setPen(QPen(QColor('#b5ebc2'),2,Qt.PenStyle.DashLine))
        points=[QPointF(rect.x()+x*rect.width(),rect.y()+y*rect.height()) for x,y in self.court_points]
        for n,point in enumerate(points):painter.drawEllipse(point,4,4);painter.drawText(point+QPointF(6,-6),str(n+1))
        if len(points)==4:painter.drawPolygon(QPolygonF(points))
        h,w=self.frame.shape[:2]
        for i,person in enumerate(self.people):
            if i not in self.approved and i!=self.index:continue
            a,b,c,d=person['bbox']; painter.setPen(QPen(QColor('#78ef91') if i==self.index else QColor('#ffdc83'),3 if i==self.index else 1))
            painter.drawRect(QRectF(rect.x()+a/w*rect.width(),rect.y()+b/h*rect.height(),(c-a)/w*rect.width(),(d-b)/h*rect.height()))
    def point(self,event):
        rect=self.image_rect()
        if rect.isEmpty(): return None
        return (min(1,max(0,(event.position().x()-rect.x())/rect.width())),min(1,max(0,(event.position().y()-rect.y())/rect.height())))
    def mousePressEvent(self,event):
        pos=self.point(event)
        if pos is None:return
        if not self.calibrating and not self.overlay_active:return
        if self.calibrating:
            self.court_points.append(pos);self.update()
            if len(self.court_points)==4:self.calibrating=False;self.region.emit(tuple(self.court_points))
            return
        if self.drawing: self.start=pos; return
        h,w=self.frame.shape[:2]
        for i,p in enumerate(self.people):
            x1,y1,x2,y2=p['bbox']
            if x1<=pos[0]*w<=x2 and y1<=pos[1]*h<=y2: self.selected.emit(i); break
    def mouseReleaseEvent(self,event):
        if self.drawing and self.start:
            end=self.point(event); a,b=self.start; c,d=end
            if abs(a-c)>.05 and abs(b-d)>.05: self.region.emit((min(a,c),min(b,d),max(a,c),max(b,d)))
            self.start=None; self.drawing=False


class Task(QThread):
    done=Signal(object); failed=Signal(str); progress=Signal(int,str)
    def __init__(self,fn): super().__init__(); self.fn=fn; self.cancel=threading.Event()
    def run(self):
        try: self.done.emit(self.fn(self))
        except Exception as exc: self.failed.emit(str(exc))


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        from .runtime import ensure_font
        from PySide6.QtGui import QFont
        ensure_font();QApplication.instance().setFont(QFont('DejaVu Sans',10))
        self.setWindowTitle('VolleyTactix Offline · Core preview'); self.resize(1320,920)
        self.db=Database(); self.video=None; self.people=[]; self.record=None; self.task=None; self.capture=None; self.closing=False; self.detect_after_court=False
        self.timer=QTimer(self); self.timer.timeout.connect(self.next_frame)
        self.setStyleSheet('QMainWindow,QWidget{background:#f5f8f6;color:#193f31;font:14px "DejaVu Sans";}QLabel#title{font-size:28px;font-weight:bold;}QPushButton{background:#18503c;color:white;border:0;border-radius:7px;padding:10px 15px;}QPushButton:disabled{background:#b9c9be;}QComboBox,QLineEdit,QPlainTextEdit,QListWidget{background:white;border:1px solid #d6e3da;border-radius:6px;padding:7px;}QGroupBox{border:1px solid #dce6df;border-radius:10px;margin-top:15px;padding:15px;background:white;}QGroupBox::title{subcontrol-origin:margin;left:13px;}QProgressBar{border:1px solid #dce6df;border-radius:4px;text-align:center;}QProgressBar::chunk{background:#68ab7e;}')
        root=QWidget(); self.setCentralWidget(root); layout=QVBoxLayout(root); layout.setContentsMargins(24,22,24,22)
        top=QHBoxLayout(); title=QLabel('VolleyTactix Offline'); title.setObjectName('title'); top.addWidget(title); top.addStretch()
        status=QPushButton('Bundled model status'); status.clicked.connect(self.show_capabilities); top.addWidget(status); layout.addLayout(top)
        warning=QLabel('Core preview · HGB team analysis available. OCR, individual actions and local LLM require additional bundled assets. No internet or server is used.'); warning.setWordWrap(True); layout.addWidget(warning)
        splitter=QSplitter(); layout.addWidget(splitter,1)
        left=QWidget(); controls=QVBoxLayout(left); controls.setContentsMargins(0,5,15,0); left.setMaximumWidth(330)
        self.choose=QPushButton('1. Choose video'); self.choose.clicked.connect(self.choose_video); controls.addWidget(self.choose)
        self.file_label=QLabel('No video selected'); self.file_label.setWordWrap(True); controls.addWidget(self.file_label)
        self.team=QComboBox(); self.team.addItems(['Near-side team','Far-side team','Custom team region']); self.team.currentIndexChanged.connect(self.change_team); controls.addWidget(self.team)
        self.region_button=QPushButton("Mark team's 4 court corners"); self.region_button.clicked.connect(self.draw_region); controls.addWidget(self.region_button)
        self.court_status=QLabel('Court boundary not reviewed');self.court_status.setWordWrap(True);controls.addWidget(self.court_status)
        self.device=QComboBox(); self.device.addItems(['CPU','CUDA (if available)']); controls.addWidget(self.device)
        self.find=QPushButton('2. Find players in first frame'); self.find.clicked.connect(self.find_players); self.find.setEnabled(False); controls.addWidget(self.find)
        self.roster=QListWidget(); self.roster.setMaximumHeight(240); self.roster.setIconSize(QSize(72,86)); self.roster.currentRowChanged.connect(self.select_player); controls.addWidget(self.roster)
        self.roster.itemChanged.connect(self.roster_changed)
        self.roster_help=QLabel('Select one player for tracking. Check 4–6 teammates only if you also need team-context counts.');self.roster_help.setWordWrap(True);controls.addWidget(self.roster_help)
        self.show_outside=QCheckBox('Show off-court candidates for review');self.show_outside.toggled.connect(self.invalidate_roster);controls.addWidget(self.show_outside)
        self.jersey=QLineEdit(); self.jersey.setPlaceholderText('Enter jersey number (0–99)'); self.jersey.setValidator(QIntValidator(0,99)); self.jersey.textChanged.connect(lambda:self.verified.setChecked(False)); controls.addWidget(self.jersey)
        self.ocr_label=QLabel('OCR unavailable · manually enter and verify the jersey'); self.ocr_label.setWordWrap(True); controls.addWidget(self.ocr_label)
        self.verified=QCheckBox('I confirm the selected player and jersey'); self.verified.stateChanged.connect(self.update_run); controls.addWidget(self.verified)
        self.limit=QComboBox(); self.limit.addItems(['Full video','First 15 seconds','First 30 seconds','First minute']); controls.addWidget(self.limit)
        self.run=QPushButton('3. Analyze selected player'); self.run.clicked.connect(self.run_analysis); self.run.setEnabled(False); controls.addWidget(self.run)
        self.cancel=QPushButton('Cancel processing'); self.cancel.clicked.connect(self.cancel_task); self.cancel.setEnabled(False); controls.addWidget(self.cancel)
        controls.addWidget(QLabel('Saved local analyses')); self.history=QListWidget(); self.history.itemDoubleClicked.connect(self.load_history); controls.addWidget(self.history,1)
        right=QWidget(); content=QVBoxLayout(right); content.setContentsMargins(5,5,0,0)
        self.canvas=Canvas(); self.canvas.selected.connect(self.roster.setCurrentRow); self.canvas.region.connect(self.set_region); content.addWidget(self.canvas,3)
        playback=QHBoxLayout(); self.play=QPushButton('Play / pause'); self.play.clicked.connect(self.toggle_play); playback.addWidget(self.play)
        self.seek=QSlider(Qt.Orientation.Horizontal); self.seek.sliderReleased.connect(self.seek_frame); playback.addWidget(self.seek,1); content.addLayout(playback)
        self.progress=QProgressBar(); content.addWidget(self.progress); self.phase=QLabel('All data stays on this computer. Select a video to begin.'); self.phase.setWordWrap(True); content.addWidget(self.phase)
        group=QGroupBox('Player report'); group_layout=QVBoxLayout(group)
        self.summary=QLabel('Confirm a player to see their observed team-context involvement.'); self.summary.setWordWrap(True); group_layout.addWidget(self.summary)
        self.stats=QLabel('Individual actions: unavailable until a validated model is bundled.'); self.stats.setWordWrap(True); group_layout.addWidget(self.stats)
        self.notes=QPlainTextEdit(); self.notes.setPlaceholderText('Coach notes'); self.notes.setMaximumHeight(65); group_layout.addWidget(self.notes)
        reports=QHBoxLayout(); self.pdf=QPushButton('Export PDF'); self.pdf.clicked.connect(lambda:self.export('pdf')); reports.addWidget(self.pdf)
        self.csv=QPushButton('Export CSV'); self.csv.clicked.connect(lambda:self.export('csv')); reports.addWidget(self.csv)
        self.html=QPushButton('Export HTML'); self.html.clicked.connect(lambda:self.export('html')); reports.addWidget(self.html)
        self.save_notes=QPushButton('Save notes'); self.save_notes.clicked.connect(self.persist_notes); reports.addWidget(self.save_notes); group_layout.addLayout(reports)
        for widget in (self.pdf,self.csv,self.html,self.save_notes): widget.setEnabled(False)
        content.addWidget(group)
        left_scroll=QScrollArea();left_scroll.setWidgetResizable(True);left_scroll.setWidget(left);left_scroll.setMaximumWidth(350);left_scroll.setMinimumWidth(280);left_scroll.setStyleSheet('QScrollArea{border:0;}')
        splitter.addWidget(left_scroll); splitter.addWidget(right); splitter.setStretchFactor(1,1); self.refresh_history()
    def show_capabilities(self):
        report=release_readiness(); QMessageBox.information(self,'Offline release readiness','\n'.join(value['title']+': '+('available' if value['available'] else 'UNAVAILABLE') for value in report['capabilities'].values())+'\n\nFull release blockers:\n'+'\n'.join(report['blockers']))
    def choose_video(self):
        path,_=QFileDialog.getOpenFileName(self,'Choose local match video','','Video (*.mp4 *.mov *.mkv *.avi *.webm)')
        if not path:return
        self.video=path; self.record=None; self.invalidate_roster();self.canvas.court_points=[];self.court_status.setText('Mark the four court corners before finding players')
        for widget in (self.pdf,self.csv,self.html,self.save_notes):widget.setEnabled(False)
        self.file_label.setText(Path(path).name); self.open_video(path); self.find.setEnabled(True)
    def open_video(self,path):
        import cv2
        self.timer.stop()
        if self.capture:self.capture.release()
        self.capture=cv2.VideoCapture(path); self.seek.setRange(0,max(0,int(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))-1)); self.next_frame()
    def next_frame(self):
        if self.capture:
            ok,frame=self.capture.read()
            if ok:
                self.canvas.frame=frame;self.canvas.overlay_active=int(self.capture.get(1))==1; self.canvas.update()
                if not self.seek.isSliderDown():self.seek.setValue(int(self.capture.get(1))-1)
            else:self.timer.stop()
    def toggle_play(self):
        if not self.capture:return
        if self.timer.isActive():self.timer.stop()
        else:self.timer.start(max(15,int(1000/max(self.capture.get(5),1))))
    def seek_frame(self):
        if self.capture:self.capture.set(1,self.seek.value());self.next_frame()
    def change_team(self,index):
        self.invalidate_roster()
        self.canvas.court_points=[];self.canvas.update()
        self.court_status.setText('Mark the selected team’s half of the court to filter candidates.')
        self.phase.setText('For the back/near-side team, mark only its half: two net-side corners and two baseline corners.')
    def draw_region(self):
        if not self.video:return
        self.timer.stop();self.capture.set(1,0);self.next_frame();self.invalidate_roster();self.canvas.court_points=[];self.canvas.calibrating=True
        self.phase.setText('Mark only the selected team’s half: two corners beside the net and two at its baseline, in any order. Leave off-court candidates unchecked to hide outsiders.')
    def set_region(self,roi):
        from .selection import polygon_pixels
        try:
            height,width=self.canvas.frame.shape[:2]
            ordered=polygon_pixels(roi,width,height)
            self.canvas.court_points=[(float(x)/width,float(y)/height) for x,y in ordered]
            self.canvas.update();self.court_status.setText('Court boundary marked. Review the roster next.')
        except ValueError as exc:self.canvas.court_points=[];self.court_status.setText(str(exc))
        self.invalidate_roster()
        if len(self.canvas.court_points)==4:
            self.phase.setText('Court marked. Click Find players to run the detector.')
            if self.detect_after_court:
                self.detect_after_court=False
                QTimer.singleShot(0,self.find_players)
        else:
            self.detect_after_court=False
            self.phase.setText('Invalid court boundary. Click Mark 4 court corners and try again.')
    def invalidate_roster(self,*args):
        self.people=[];self.roster.clear();self.canvas.people=[];self.canvas.approved=set();self.canvas.index=-1;self.canvas.update();self.verified.setChecked(False)
    def roster_changed(self,*args):
        self.canvas.approved={i for i in range(self.roster.count()) if self.roster.item(i).checkState()==Qt.CheckState.Checked}
        self.canvas.update();self.verified.setChecked(False)
        count=len(self.canvas.approved)
        self.roster_help.setText(f'{count} selected. '+('Player tracking only; team-class counts need 4–6 teammates.' if count<4 else 'Team-context counts enabled when enough teammates stay visible.')+' Confirm your target jersey once.')
        self.update_run()
    def start_task(self,fn,done):
        if self.task and self.task.isRunning():return
        self.timer.stop(); self.task=Task(fn); self.task.progress.connect(self.show_progress); self.task.done.connect(done); self.task.failed.connect(self.failed)
        self.task.finished.connect(self.task_finished); self.choose.setEnabled(False); self.find.setEnabled(False); self.run.setEnabled(False); self.cancel.setEnabled(True); self.task.start()
        for widget in (self.team,self.device,self.region_button,self.roster,self.jersey,self.verified,self.limit,self.show_outside,self.play,self.seek):widget.setEnabled(False)
    def task_finished(self):
        self.choose.setEnabled(True); self.find.setEnabled(bool(self.video)); self.cancel.setEnabled(False); self.update_run()
        for widget in (self.team,self.device,self.region_button,self.roster,self.jersey,self.verified,self.limit,self.show_outside,self.play,self.seek):widget.setEnabled(True)
        if self.closing:self.close()
    def show_progress(self,n,message):self.progress.setValue(n);self.phase.setText(message)
    def failed(self,message):self.phase.setText('Unavailable: '+message); QMessageBox.warning(self,'Analysis unavailable',message)
    def cancel_task(self):
        if self.task:self.task.cancel.set(); self.phase.setText('Cancellation requested; waiting for the current inference step.')
    def find_players(self):
        if not self.video:return
        if len(self.canvas.court_points)!=4:
            self.detect_after_court=True
            self.draw_region()
            self.court_status.setText('Setup required: click four corners on the video. Detection starts automatically after the fourth corner.')
            return
        from .engine import preview
        self.phase.setText('Running the bundled player detector on the first frame…')
        self.start_task(lambda task:preview(self.video,self.canvas.roi,'cpu' if self.device.currentIndex()==0 else 'cuda:0',self.canvas.court_points,self.show_outside.isChecked()),self.preview_ready)
    def preview_ready(self,payload):
        frame,self.people=payload; self.canvas.frame=frame; self.canvas.people=self.people;self.canvas.approved=set();self.canvas.index=-1; self.canvas.update(); self.roster.clear();self.verified.setChecked(False)
        self.canvas.overlay_active=True
        if self.capture:self.capture.set(1,0);self.next_frame()
        from .recognition import JerseyOCR
        try:ocr=JerseyOCR()
        except Exception:ocr=None
        for i,person in enumerate(self.people):
            x1,y1,x2,y2=map(int,person['bbox']); crop=frame[max(0,y1):max(0,y2),max(0,x1):max(0,x2)]
            item=QListWidgetItem('Candidate '+str(i+1)+(' · off court' if not person.get('on_court') else '')); item.setIcon(QIcon(pixmap(crop)))
            item.setFlags(item.flags()|Qt.ItemFlag.ItemIsUserCheckable);item.setCheckState(Qt.CheckState.Unchecked); self.roster.addItem(item)
            try:person['ocr']=ocr.read(crop) if ocr else {'status':'unavailable','jersey':None}
            except Exception:person['ocr']={'status':'unavailable','jersey':None}
        self.phase.setText(f'{len(self.people)} person candidates. Select your target for tracking. Optional: check 4–6 teammates for team-context counts. Exclude opponents and officials.' if self.people else 'No court candidates. Check the boundary or review off-court candidates for a serving/diving player.')
    def select_player(self,index):
        self.canvas.index=index;self.canvas.update();self.verified.setChecked(False)
        if 0<=index<len(self.people):
            self.timer.stop()
            if self.capture:self.capture.set(1,0);self.next_frame()
            self.roster.item(index).setCheckState(Qt.CheckState.Checked)
            result=self.people[index].get('ocr',{})
            if result.get('jersey'):self.jersey.setText(result['jersey']);self.ocr_label.setText('Unverified OCR suggestion. Confirm against the video.')
            else:self.ocr_label.setText('OCR unavailable or unreadable. Manually enter and verify the jersey.')
        self.update_run()
    def update_run(self):
        busy=self.task is not None and self.task.isRunning()
        count=len(self.canvas.approved)
        self.run.setEnabled(not busy and self.verified.isChecked() and self.jersey.hasAcceptableInput() and self.roster.currentRow() in self.canvas.approved and 1<=count<=6 and len(self.canvas.court_points)==4)
    def run_analysis(self):
        from .engine import analyze
        index=self.roster.currentRow(); selection=self.people[index]['bbox']; video=self.video; roi=self.canvas.roi; jersey=self.jersey.text(); team=self.team.currentText()
        seconds=[0,15,30,60][self.limit.currentIndex()]; device='cpu' if self.device.currentIndex()==0 else 'cuda:0'
        court=list(self.canvas.court_points);roster=[self.people[i]['bbox'] for i in sorted(self.canvas.approved)]
        self.start_task(lambda task:analyze(video,selection,roi,jersey,team,task.progress.emit,task.cancel.is_set,device,seconds,True,court,roster),self.analysis_ready)
    def analysis_ready(self,record):
        self.record=self.db.save(record);self.progress.setValue(100);self.render_record();self.refresh_history();self.phase.setText('Analysis saved locally. Report generation used '+record['narrative']['method']+'.')
    def render_record(self):
        self.video=None;self.people=[];self.roster.clear();self.verified.setChecked(False);self.find.setEnabled(False)
        self.file_label.setText('Saved analysis: '+self.record['filename'])
        self.canvas.court_points=self.record.get('reviewed_court_polygon',[]);self.canvas.approved=set()
        p=self.record['selected_player']; self.summary.setText(f"Player #{self.record['jersey']} · Track {p['track_id']} · {p['observed_seconds']:.2f}s observed · {p['coverage']:.1%} coverage\n"+'   |   '.join(name+': '+text(count) for name,count in p['counts'].items()))
        unit, values, note = individual_action_display(self.record['individual_actions'])
        self.stats.setText('Individual actions · '+unit+'\n'+'   |   '.join(name.title()+': '+text(value) for name,value in values.items())+'\n'+note)
        if self.record.get('analysis_scope')=='player_tracking_only':
            self.summary.setText(self.summary.text()+'\nTracking-only report. Team-class counts require 4–6 reviewed teammates and sufficient visibility.')
        self.notes.setPlainText(p.get('notes',''));self.canvas.people=[];self.open_video(self.record['output_video'])
        for widget in (self.pdf,self.csv,self.html,self.save_notes):widget.setEnabled(True)
        if self.record.get('tracking_pipeline_version',1)<2:
            self.summary.setText('Legacy analysis: team inputs were not reviewed. Re-analyze with court corners and a checked team roster before using these counts.')
            for widget in (self.pdf,self.csv,self.html):widget.setEnabled(False)
    def persist_notes(self):
        if self.record:self.record['selected_player']['notes']=self.notes.toPlainText();self.record=self.db.save(self.record,self.record['id']);self.phase.setText('Notes saved to the local SQLite database.')
    def export(self,kind):
        if not self.record:return
        self.persist_notes();path,_=QFileDialog.getSaveFileName(self,'Save player report',f"player_{self.record['jersey']}.{kind}",f'{kind.upper()} (*.{kind})')
        if not path:return
        try:
            if kind=='pdf':write_pdf(self.record,path)
            elif kind=='csv':write_csv(self.record,path)
            else:Path(path).write_text(render_html(self.record),encoding='utf-8')
            self.phase.setText('Report saved: '+path)
        except Exception as exc:self.failed(str(exc))
    def refresh_history(self):
        self.history.clear()
        for row in self.db.list():
            item=QListWidgetItem(row['title']);item.setData(Qt.ItemDataRole.UserRole,row['id']);self.history.addItem(item)
    def load_history(self,item):
        if self.task and self.task.isRunning():return
        self.record=self.db.get(item.data(Qt.ItemDataRole.UserRole));self.render_record()
    def closeEvent(self,event):
        if self.task and self.task.isRunning():self.closing=True;self.task.cancel.set();event.ignore();return
        self.timer.stop()
        if self.capture:self.capture.release()
        event.accept()
