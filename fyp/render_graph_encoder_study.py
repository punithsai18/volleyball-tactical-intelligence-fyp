"""Render a new encoder on cached real sample detections, without rerunning YOLO.

This is an unlabelled visualization demo, not an accuracy/held-out evaluation.
"""
import hashlib
import itertools
import json
from pathlib import Path
import subprocess
import cv2
import numpy as np
import torch
from infer_graph_encoder_study import load_encoder,infer_positions


def label(image,value,xy,color=(240,240,240),scale=.55):
    cv2.putText(image,value,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,(0,0,0),3,cv2.LINE_AA)
    cv2.putText(image,value,xy,cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)


def main():
    torch.set_num_threads(1)
    out=Path('results/scene_graph_encoder/visual_output'); out.mkdir(exist_ok=True)
    checkpoint=Path('results/scene_graph_encoder/study/mean_geometry/fold_0.pt')
    cache=Path('results/scene_graph/visual_output/detected_graph_inputs.npz')
    detections=np.load(cache); players=detections['players']; ball=detections['ball']; fps=float(detections['fps'])
    model,normalizer,metadata=load_encoder(checkpoint); classes=metadata['classes']
    cap=cv2.VideoCapture('app/static/raw_match_sample.mp4'); frames=[]
    for _ in players:
        ok,frame=cap.read()
        if not ok: raise ValueError('Source cannot reproduce cached detection frame count')
        frames.append(frame)
    cap.release(); windows=[]
    for start in range(0,len(frames),29):
        end=min(start+29,len(frames)); idx=np.round(np.linspace(max(0,end-29),end-1,29)).astype(int)
        p=infer_positions(model,normalizer,players[idx],ball[idx])
        windows.append(dict(start=start,end=end,label=classes[int(p.argmax())],probabilities=dict(zip(classes,map(float,p)))))
    h,w=frames[0].shape[:2]; temporary=out/'encoder_demo_mp4v.mp4'
    writer=cv2.VideoWriter(str(temporary),cv2.VideoWriter_fourcc(*'mp4v'),fps/4,(w,h+150))
    if not writer.isOpened(): raise RuntimeError('Cannot open video encoder')
    snapshots=[]; chosen=set(np.round(np.linspace(7,len(frames)-8,4)).astype(int))
    for t,frame in enumerate(frames):
        canvas=np.full((h+150,w,3),(22,26,35),np.uint8); canvas[:h]=frame
        valid=np.flatnonzero(np.isfinite(players[t]).all(-1))
        for i,j in itertools.combinations(valid,2):
            cv2.line(canvas,tuple(players[t,i].astype(int)),tuple(players[t,j].astype(int)),(220,170,60),1,cv2.LINE_AA)
        for i in valid:
            xy=tuple(players[t,i].astype(int)); cv2.circle(canvas,xy,7,(100,240,90),2,cv2.LINE_AA)
            label(canvas,'S'+str(i+1),(xy[0]+8,xy[1]-8),scale=.5)
        if np.isfinite(ball[t]).all():
            xy=tuple(ball[t].astype(int)); cv2.circle(canvas,xy,10,(20,200,255),2,cv2.LINE_AA)
            for i in valid: cv2.line(canvas,tuple(players[t,i].astype(int)),xy,(20,200,255),1,cv2.LINE_AA)
        prediction=windows[t//29]; maximum=max(prediction['probabilities'].values())
        label(canvas,'ENCODER PILOT | mean pooling + geometry | exchange OFF',(24,h+28),scale=.65)
        label(canvas,prediction['label']+' | probability %.1f%% | UNCALIBRATED DEMO'%(100*maximum),(24,h+59),(70,200,255),.6)
        label(canvas,'Real sample video / cached detections | 4x slow motion | offline 29-frame context',(24,h+89),scale=.5)
        label(canvas,'S = frame slot, not verified identity | no verified court registration | sample-specific team filter',(24,h+119),scale=.48)
        writer.write(canvas)
        if t in chosen:
            cv2.imwrite(str(out/f'encoder_frame_{t:04d}.jpg'),canvas); snapshots.append(cv2.resize(canvas,(640,435)))
    writer.release()
    montage=np.vstack([np.hstack(snapshots[:2]),np.hstack(snapshots[2:])])
    cv2.imwrite(str(out/'encoder_frames_contact_sheet.jpg'),montage)
    final=temporary
    try:
        import imageio_ffmpeg
        target=out/'encoder_demo_slowmotion.mp4'
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(),'-y','-loglevel','error','-i',str(temporary),'-c:v','libx264',
                        '-pix_fmt','yuv420p','-movflags','+faststart',str(target)],check=True)
        final=target
    except ImportError: pass
    (out/'demo_predictions.json').write_text(json.dumps(dict(video='app/static/raw_match_sample.mp4',
        checkpoint=str(checkpoint),checkpoint_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        detection_cache=str(cache),detection_cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
        frames=len(frames),fps=fps,playback_speed=.25,windows=windows,output=str(final),
        notes=['Visualization only; no labelled accuracy evaluation or verified source-disjoint demo claim.',
               'Predetermined mean+geometry fold0 model, not selected using outer accuracy.',
               'Cached YOLO detections use sample-specific team filtering; slots are not physical identities.',
               'No court calibration, ball interpolation or verified motion added.']),indent=2))
    print('Saved',final,'and 4 real video frames',flush=True)


if __name__=='__main__': main()
