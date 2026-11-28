"""Court constraints and explicit roster identity; never infer teams by screen y."""
import math
import numpy as np


def polygon_pixels(points,width,height):
    p=np.asarray(points,dtype=np.float32)
    if p.shape!=(4,2) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():
        raise ValueError('Mark four distinct court corners')
    import cv2
    pixels=p*np.array([width,height],dtype=np.float32)
    boundary=cv2.convexHull(pixels).reshape(-1,2)
    if len(boundary)!=4 or abs(cv2.contourArea(boundary))<width*height*.03:
        raise ValueError('Choose four distinct outer corners of the court; avoid duplicate points or points inside the boundary')
    return boundary


def ground_point(box,keypoints=None):
    """Use directly observed ankles when reliable; box bottom is the fallback."""
    if keypoints is not None:
        points=np.asarray(keypoints)
        if points.shape[0]>=17 and points.shape[1]>=3:
            ankles=[row[:2] for row in points[[15,16]] if row[2]>=.45 and np.isfinite(row[:2]).all() and (row[:2]>0).all()]
            if ankles:return tuple(np.mean(ankles,axis=0))
    return ((float(box[0])+float(box[2]))/2,float(box[3]))


def on_court(box,polygon,width,height,keypoints=None):
    import cv2
    boundary=polygon_pixels(polygon,width,height)
    point=ground_point(box,keypoints)
    # A small margin handles feet at painted lines; no half-screen team rule.
    return cv2.pointPolygonTest(boundary,tuple(map(float,point)),True)>=-min(width,height)*.015


def iou(a,b):
    intersection=max(0,min(a[2],b[2])-max(a[0],b[0]))*max(0,min(a[3],b[3])-max(a[1],b[1]))
    return intersection/max((a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-intersection,1e-8)


def suppress_duplicates(rows,threshold=.65):
    kept=[]
    for row in sorted(rows,key=lambda item:item['confidence'],reverse=True):
        if all(iou(row['bbox'],other['bbox'])<threshold for other in kept):kept.append(row)
    return kept


def match_roster(selections,observations,minimum_iou=.45):
    from scipy.optimize import linear_sum_assignment
    if not 1<=len(selections)<=6:raise ValueError('Select one player, or up to six reviewed teammates')
    if not observations:raise ValueError('No tracked court players in first frame')
    overlap=np.array([[iou(box,person['bbox']) for person in observations] for box in selections])
    rows,cols=linear_sum_assignment(-overlap)
    matched={int(r):observations[int(c)]['track_id'] for r,c in zip(rows,cols) if overlap[r,c]>=minimum_iou}
    if len(matched)!=len(selections):raise ValueError('The reviewed roster could not be matched reliably. Re-preview the first frame.')
    return matched


def classification_ready(history,window=29):
    """Do not classify a one-player or mostly missing team formation."""
    if len(history)<window:return False
    players=np.asarray(history[-window:],float)[:,2:].reshape(window,6,2)
    count=np.isfinite(players).all(-1).sum(-1)
    return bool((count>=4).mean()>=.8)


def person_class_id(names):
    items=names.items() if isinstance(names,dict) else enumerate(names)
    ids=[int(key) for key,name in items if str(name).lower() in ('person','player','players','athlete')]
    if len(ids)!=1:raise ValueError('Player detector must expose one person/player class by name')
    return ids[0]


def shirt_histogram(frame,box):
    import cv2
    h,w=frame.shape[:2];x1,y1,x2,y2=box
    crop=frame[max(0,int(y1+(y2-y1)*.20)):min(h,int(y1+(y2-y1)*.55)),
               max(0,int(x1+(x2-x1)*.2)):min(w,int(x2-(x2-x1)*.2))]
    if not crop.size:return None
    hsv=cv2.cvtColor(crop,cv2.COLOR_BGR2HSV)
    hist=cv2.calcHist([hsv],[0,1],None,[16,8],[0,180,0,256])
    return cv2.normalize(hist,hist,alpha=1,norm_type=cv2.NORM_L1)


def same_shirt(reference,current,threshold=.70):
    import cv2
    return reference is not None and current is not None and cv2.compareHist(reference,current,cv2.HISTCMP_BHATTACHARYYA)<=threshold
