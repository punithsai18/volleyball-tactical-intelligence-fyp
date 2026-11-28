"""Render the trained graph's predictions on a short broadcast clip.

Near-team selection below is a red/white-jersey filter for this sample clip.
Displayed S labels are frame slots, not verified persistent player identities.
"""
import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO
from scene_graph import graph_inputs, load_graph_checkpoint


def text(frame, value, point, size=.6, color=(235,240,245)):
    cv2.putText(frame,value,point,cv2.FONT_HERSHEY_SIMPLEX,size,(10,10,10),4,cv2.LINE_AA)
    cv2.putText(frame,value,point,cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)


def main():
    ap=argparse.ArgumentParser(__doc__)
    ap.add_argument('--video',default='app/static/raw_match_sample.mp4')
    ap.add_argument('--output-dir',default='results/scene_graph/visual_output')
    ap.add_argument('--checkpoint',default='results/scene_graph/player_graph.pt')
    ap.add_argument('--max-frames',type=int,default=127)
    args=ap.parse_args()
    torch.set_num_threads(4)
    out=Path(args.output_dir)
    out.mkdir(parents=True,exist_ok=True)
    cap=cv2.VideoCapture(args.video)
    fps=cap.get(cv2.CAP_PROP_FPS) or 30
    frames=[]
    while len(frames)<args.max_frames:
        ok,frame=cap.read()
        if not ok: break
        frames.append(frame)
    cap.release()
    if not frames: raise ValueError('No readable video frames')
    players=YOLO('OUTPUTS/yolo11m-pose.pt')
    ball_detector=YOLO('fyp/volleyball_best.pt')
    positions=np.full((len(frames),6,2),np.nan)
    balls=np.full((len(frames),2),np.nan)
    boxes_by_frame=[]
    for fi,frame in enumerate(frames):
        result=players.predict(frame,imgsz=640,conf=.25,device='cpu',verbose=False)[0]
        selected=[]
        for box in result.boxes.xyxy.cpu().numpy():
            x1,y1,x2,y2=box.astype(int)
            x1,y1=max(x1,0),max(y1,0)
            x2,y2=min(x2,frame.shape[1]-1),min(y2,frame.shape[0]-1)
            cx=(x1+x2)/2
            if y2<420 or not 15<cx<1190 or y2-y1<65: continue
            patch=frame[int(y1+.15*(y2-y1)):int(y1+.55*(y2-y1)),
                        int(x1+.2*(x2-x1)):int(x1+.8*(x2-x1))]
            if not patch.size: continue
            hsv=cv2.cvtColor(patch,cv2.COLOR_BGR2HSV)
            red=(((hsv[...,0]<12)|(hsv[...,0]>168)) & (hsv[...,1]>90) & (hsv[...,2]>65)).mean()
            white=((hsv[...,1]<65)&(hsv[...,2]>145)).mean()
            if red>.17 or (white>.35 and y2>530 and 300<cx<1000):
                selected.append((float(red+.3*white),[x1,y1,x2,y2]))
        selected=sorted(selected,reverse=True)[:6]
        chosen=sorted([v[1] for v in selected],key=lambda b:(b[0]+b[2])/2)
        boxes_by_frame.append(chosen)
        for slot,(x1,y1,x2,y2) in enumerate(chosen): positions[fi,slot]=[(x1+x2)/2,y2]
        result=ball_detector.predict(frame,imgsz=1280,conf=.15,classes=[0],device='cpu',verbose=False)[0]
        if len(result.boxes):
            j=int(result.boxes.conf.argmax())
            x1,y1,x2,y2=result.boxes.xyxy[j].cpu().numpy()
            balls[fi]=[(x1+x2)/2,(y1+y2)/2]
        if (fi+1)%30==0: print(f'Detected {fi+1}/{len(frames)} frames',flush=True)
    model,classes=load_graph_checkpoint(args.checkpoint)
    windows=[]
    for start in range(0,len(frames),29):
        end=min(start+29,len(frames))
        # Tail windows use real preceding context instead of repeating two frames.
        idx=np.round(np.linspace(max(0,end-29),end-1,29)).astype(int)
        g={k:v.unsqueeze(0) for k,v in graph_inputs(positions[idx],balls[idx]).items()}
        with torch.no_grad(): p=model(g)[0].softmax(-1)[0].numpy()
        windows.append(dict(start=start,end=end,label=classes[int(p.argmax())],confidence=float(p.max()),
                            probabilities=dict(zip(classes,map(float,p)))))
    h,w=frames[0].shape[:2]
    writer=cv2.VideoWriter(str(out/'dynamic_scene_graph.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h+150))
    if not writer.isOpened(): raise RuntimeError('Cannot create output video')
    snapshots=[]
    sample_indices=set(np.round(np.linspace(8,len(frames)-9,4)).astype(int))
    for fi,source in enumerate(frames):
        image=source.copy()
        present=np.flatnonzero(np.isfinite(positions[fi]).all(-1))
        layer=image.copy()
        for i,j in itertools.combinations(present,2):
            a,b=tuple(positions[fi,i].astype(int)),tuple(positions[fi,j].astype(int))
            cv2.line(layer,a,b,(245,200,45),2,cv2.LINE_AA)
        image=cv2.addWeighted(image,.55,layer,.45,0)
        if np.isfinite(balls[fi]).all():
            ball=tuple(balls[fi].astype(int))
            for slot in present:
                cv2.line(image,tuple(positions[fi,slot].astype(int)),ball,(30,190,255),1,cv2.LINE_AA)
            cv2.circle(image,ball,11,(30,210,255),2,cv2.LINE_AA)
        for slot,(x1,y1,x2,y2) in enumerate(boxes_by_frame[fi]):
            cv2.rectangle(image,(x1,y1),(x2,y2),(150,245,75),2)
            text(image,f'S{slot+1}',(x1,max(20,y1-8)),.55)
            cv2.circle(image,tuple(positions[fi,slot].astype(int)),5,(150,245,75),-1)
        canvas=np.full((h+150,w,3),(22,26,35),np.uint8)
        canvas[:h]=image
        prediction=windows[fi//29]
        text(canvas,'DYNAMIC PLAYER GRAPH | trained model inference',(24,h+30),.7)
        text(canvas,f'{prediction["label"]}  |  {prediction["confidence"]:.1%} confidence  |  UNCERTAIN',(24,h+61),.62,(70,200,255))
        text(canvas,f'Blue: player relations   Gold: detected ball edges   Players: {len(present)}/6   Ball: {"detected" if np.isfinite(balls[fi]).all() else "missing"}',(24,h+91),.52)
        text(canvas,'Offline 29-frame windows | S labels are frame slots | uncalibrated geometry | sample-specific team filter',(24,h+122),.48)
        writer.write(canvas)
        if fi in sample_indices:
            path=out/f'graph_frame_{fi:04d}.jpg'
            cv2.imwrite(str(path),canvas)
            snapshots.append(canvas)
    writer.release()
    montage=np.vstack([np.hstack([cv2.resize(v,(640,435)) for v in snapshots[:2]]),
                       np.hstack([cv2.resize(v,(640,435)) for v in snapshots[2:]])])
    cv2.imwrite(str(out/'graph_frames_contact_sheet.jpg'),montage)
    np.savez_compressed(out/'detected_graph_inputs.npz',players=positions,ball=balls,fps=fps)
    (out/'video_predictions.json').write_text(json.dumps(dict(video=args.video,fps=fps,frames=len(frames),
         windows=windows,notes=['Visualization demo, not an accuracy evaluation.',
         'Red/white near-team filtering is specific to this sample.',
         'No ball interpolation; missing detections remove ball edges.',
         'No verified identity links or court calibration.']),indent=2))
    print(f'Wrote video and {len(snapshots)} frames to {out}',flush=True)


if __name__=='__main__': main()
