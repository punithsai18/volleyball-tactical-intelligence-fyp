"""Local YOLO + BoT-SORT + HGB pipeline; no web service or heuristic labels."""
import gc
import json
from pathlib import Path
import uuid
from .runtime import asset,configure_paths,data_root,resource_root
from .selection import on_court,polygon_pixels,match_roster,iou,suppress_duplicates,classification_ready,person_class_id,shirt_histogram,same_shirt


def inside(box,roi,width,height):
    x=(box[0]+box[2])/2/width; y=box[3]/height
    return roi[0]<=x<=roi[2] and roi[1]<=y<=roi[3]


def preview(video,roi,device='cpu',court_polygon=None,show_off_court=False):
    import cv2
    from ultralytics import YOLO
    if not asset('players').is_file(): raise FileNotFoundError('Bundled player detector is missing')
    cap=cv2.VideoCapture(str(video)); ok,frame=cap.read(); cap.release()
    if not ok: raise ValueError('Video has no readable first frame')
    if court_polygon is None:raise ValueError('Mark the four court corners before finding players')
    polygon_pixels(court_polygon,frame.shape[1],frame.shape[0])
    model=YOLO(str(asset('players')))
    try:
        result=model.predict(frame,imgsz=1024,device=device,classes=[person_class_id(model.names)],conf=.35,iou=.5,verbose=False)[0]
        rows=[]; h,w=frame.shape[:2]
        keypoints=result.keypoints.data.cpu().numpy() if result.keypoints is not None else [None]*len(result.boxes)
        for box,confidence,kp in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.conf.cpu().numpy(),keypoints):
            court=on_court(box,court_polygon,w,h,kp)
            if (court or show_off_court) and box[3]-box[1]>h*.07:
                rows.append(dict(bbox=list(map(float,box)),confidence=float(confidence),on_court=court))
        return frame,sorted(suppress_duplicates(rows),key=lambda row:row['bbox'][0])
    finally: del model; gc.collect()


def analyze(video,selection,roi,jersey,team,progress=lambda *_:None,cancel=lambda:False,device='cpu',max_seconds=0,identity_reviewed=False,court_polygon=None,team_selections=None):
    configure_paths()
    import cv2
    import numpy as np
    import torch
    import joblib
    import imageio_ffmpeg
    import subprocess
    from ultralytics import YOLO
    from features import build_model_sequence,FEATURE_VERSION
    from ml_classifier import features_from_model_sequence
    from player_analysis import build_player_analysis
    from .recognition import safe_recognize_actions
    if court_polygon is None or team_selections is None:raise ValueError('A reviewed court boundary and a selected player are required')
    if not 1<=len(team_selections)<=6:raise ValueError('Select one player, or up to six reviewed teammates')
    target_index=max(range(len(team_selections)),key=lambda i:iou(selection,team_selections[i]))
    if iou(selection,team_selections[target_index])<.8:raise ValueError('The selected player must be checked in the team roster')
    for key in ('players','ball','hgb'):
        if not asset(key).is_file(): raise FileNotFoundError('Required local model missing: '+key)
    progress(0,'Loading bundled detectors and HGB')
    pose=YOLO(str(asset('players'))); ball=YOLO(str(asset('ball')))
    bundle=joblib.load(asset('hgb'))
    if bundle.get('feature_version')!=FEATURE_VERSION: raise ValueError('HGB feature-version mismatch; no heuristic fallback is allowed')
    cap=cv2.VideoCapture(str(video)); fps=cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(fps) or fps<=0: raise ValueError('Video FPS is unavailable')
    expected=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); limit=int(max_seconds*fps) if max_seconds>0 else None
    if limit is not None: expected=min(expected,limit) if expected else limit
    session=data_root()/'analyses'/uuid.uuid4().hex; session.mkdir(parents=True)
    output=session/'annotated.mp4'; pipe=None; frame_index=0; observations=[]; decisions=[]; raw=[]; portraits={}; target=None; target_boxes={}; errors=0
    tactic='Unclassified'; cancelled=False; roster={}; shirt_references={}; rejected_identity_frames=0
    try:
        while limit is None or frame_index<limit:
            if cancel(): cancelled=True; raise InterruptedError('Analysis cancelled; no complete report generated')
            ok,frame=cap.read()
            if not ok: break
            h,w=frame.shape[:2]
            polygon_pixels(court_polygon,w,h)
            if pipe is None:
                size=(w-w%2,h-h%2)
                pipe=subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24',
                    '-s',f'{size[0]}x{size[1]}','-r',str(fps),'-i','-','-c:v','libx264','-preset','ultrafast','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(output)],stdin=subprocess.PIPE,stderr=subprocess.DEVNULL)
            result=pose.track(frame,persist=True,tracker=str(resource_root()/'offline_desktop'/'resources'/'botsort.yaml'),classes=[person_class_id(pose.names)],imgsz=1024,device=device,conf=.35,iou=.5,verbose=False)[0]
            visible=[]
            if result.boxes.id is not None:
                for box,tid,confidence in zip(result.boxes.xyxy.cpu().numpy(),result.boxes.id.cpu().numpy(),result.boxes.conf.cpu().numpy()):
                    if box[3]-box[1]>h*.07:
                        visible.append(dict(track_id=int(tid),confidence=float(confidence),bbox=list(map(float,box)),lost_frames=0,role='Unknown'))
            # Only map the manually selected first-frame player once. Never
            # silently reassign an occluded player's identity to a new track.
            if frame_index==0:
                roster=match_roster(team_selections,visible);target=roster[target_index]
                shirt_references={p['track_id']:shirt_histogram(frame,p['bbox']) for p in visible if p['track_id'] in roster.values()}
            accepted=[]
            for person in visible:
                tid=person['track_id']
                if tid not in roster.values():continue
                if not same_shirt(shirt_references[tid],shirt_histogram(frame,person['bbox'])):
                    rejected_identity_frames+=1;continue
                accepted.append(person)
            visible=accepted
            ball_result=ball.predict(frame,imgsz=1280,device=device,conf=.15,verbose=False)[0]
            ball_class=[int(k) for k,v in ball.names.items() if str(v).lower()=='ball']
            if not ball_class: raise ValueError('Bundled ball model has no ball class')
            candidates=[(float(conf),box) for box,conf,cls in zip(ball_result.boxes.xyxy.cpu().numpy(),ball_result.boxes.conf.cpu().numpy(),ball_result.boxes.cls.cpu().numpy()) if int(cls) in ball_class]
            bp=None
            if candidates:
                _,box=max(candidates,key=lambda pair:pair[0]); bp=((box[0]+box[2])/2,(box[1]+box[3])/2)
            row=[bp[0]*1600/w,bp[1]*900/h] if bp else [np.nan,np.nan]
            formation=list(visible)
            formation.sort(key=lambda person:person['bbox'][0])
            for i in range(6):
                if i<len(formation):
                    box=formation[i]['bbox']; row.extend([(box[0]+box[2])/2*1600/w,box[3]*900/h])
                else: row.extend([np.nan,np.nan])
            raw.append(row); observations.append(dict(frame=frame_index,players=visible))
            for person in visible:
                tid=str(person['track_id']); x1,y1,x2,y2=map(int,person['bbox'])
                if tid not in portraits:
                    crop=frame[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]
                    if crop.size:
                        path=session/f'track_{tid}.jpg'; cv2.imwrite(str(path),crop); portraits[tid]=str(path)
                if person['track_id']==target: target_boxes[frame_index]=person['bbox']
                color=(80,215,90) if person['track_id']==target else (180,175,100)
                cv2.rectangle(frame,(x1,y1),(x2,y2),color,2)
                label=(f'#{jersey} / track {target}' if identity_reviewed else f'Selected track {target} (unverified)') if person['track_id']==target else 'Track '+tid
                cv2.putText(frame,label,(x1,max(20,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.5,color,2)
            if len(team_selections)>=4 and len(raw)>=29 and (frame_index%15==0 or expected and frame_index==expected-1):
                try:
                    if not classification_ready(raw):raise ValueError('Fewer than four reviewed teammates visible reliably')
                    seq=build_model_sequence(np.asarray(raw[-29:]),target_len=29)
                    x=features_from_model_sequence(seq,bundle.get('feature_mode','invariant'))
                    p=np.asarray(bundle['pipeline'].predict_proba(x.reshape(1,-1))[0],float)
                    if not np.isfinite(p).all(): raise ValueError('Nonfinite model probabilities')
                    tactic=str(bundle['class_names'][int(p.argmax())]); confidence=float(p.max())
                except Exception: tactic='Unclassified'; confidence=0.; errors+=1
                decisions.append(dict(frame=frame_index,start_frame=frame_index-28,end_frame=frame_index+1,tactic=tactic,confidence=confidence))
            cv2.putText(frame,tactic,(15,30),cv2.FONT_HERSHEY_SIMPLEX,.7,(50,210,255),2)
            if bp: cv2.circle(frame,tuple(map(int,bp)),8,(40,190,255),2)
            pipe.stdin.write(frame[:size[1],:size[0]].tobytes()); frame_index+=1
            if frame_index%10==0: progress(min(88,int(frame_index/max(expected,1)*88)) if expected else 0,f'Tracking frame {frame_index} · BoT-SORT · {device}')
    finally:
        cap.release()
        if pipe is not None:
            pipe.stdin.close(); pipe.wait()
        del pose,ball,bundle; gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    if not frame_index or pipe is None or pipe.returncode: raise RuntimeError('Video could not be rendered')
    progress(90,'Computing deterministic player statistics')
    context=build_player_analysis(observations,decisions,fps,frame_index,portraits)
    selected=next((p for p in context['players'] if p['track_id']==str(target)),None)
    if selected is None: raise ValueError('No reliable observations for the selected track')
    selected.update(jersey=jersey,identity_confirmed=identity_reviewed,name='',notes='')
    if not context['classified_seconds']:
        selected['counts']={key:None for key in selected['counts']}; selected['seconds_by_class']={key:None for key in selected['seconds_by_class']}; selected['total_episodes']=None
    progress(93,'Preparing report; unused detector resources released')
    actions=safe_recognize_actions(video,target_boxes,frame_index,fps,cancel)
    if torch.cuda.is_available():torch.cuda.empty_cache()
    gc.collect()
    from .narrative import compose
    narrative=compose(selected,actions=actions)
    if cancel():raise InterruptedError('Analysis cancelled; no complete report generated')
    return dict(filename=Path(video).name,source_path=str(Path(video).resolve()),model_used='HistGradientBoosting' if len(team_selections)>=4 else 'YOLO + BoT-SORT (player tracking only)',
        duration_sec=frame_index/fps,fps=fps,processed_frames=frame_index,output_video=str(output),
        team=team,roi=list(roi),jersey=jersey,selected_player=selected,player_analysis=context,individual_actions=actions,
        analysis_scope='team_context' if len(team_selections)>=4 else 'player_tracking_only',
        narrative=narrative,tracking='BoT-SORT; heuristic identity continuity',court_calibration='Uncalibrated image-region selection; no metric distance or speed claims',
        inference_errors=errors,tracking_pipeline_version=2,team_selection='user-reviewed first-frame roster; no automatic lower-screen team assignment',
        approved_track_ids=list(roster.values()),reviewed_court_polygon=court_polygon,
        identity_rejections=rejected_identity_frames,detector_imgsz=1024)
