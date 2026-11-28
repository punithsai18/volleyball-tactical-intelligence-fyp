"""Local-only OCR adapter and explicit unavailable individual-action contract."""
import json
import hashlib
from .runtime import asset

ACTION_NAMES=('set','pass','serve','spike','block','dig')


def unavailable_actions():
    return dict(status='unavailable',counts={name:None for name in ACTION_NAMES},
                reason='No validated individual-action checkpoint is bundled. Team episodes are not individual action counts.')


def action_contract():
    """Require an explicit, reproducible interface and counting validation."""
    if not asset('actions').is_file() or not asset('action_contract').is_file(): return None
    value=json.loads(asset('action_contract').read_text(encoding='utf-8'))
    if value.get('input_contract')!='player_rgb_clip_v1' or value.get('classes')!=list(ACTION_NAMES)+['unknown']:
        raise ValueError('Unsupported individual-action model contract')
    if value.get('counting_protocol')!='consecutive_clip_runs_v1' or not value.get('validated'):
        raise ValueError('Action counting has not been validated')
    report=asset('action_contract').parent/value.get('validation_report','')
    if not report.resolve().is_relative_to(asset('action_contract').parent.resolve()):raise ValueError('Validation report must be bundled inside models')
    if not report.is_file(): raise ValueError('Action validation report is missing')
    digest=hashlib.sha256(asset('actions').read_bytes()).hexdigest()
    if value.get('sha256')!=digest: raise ValueError('Action checkpoint does not match validation contract')
    return value


def recognize_actions(video,boxes,frame_count,fps,cancel=lambda:False):
    contract=action_contract()
    if contract is None:
        from .runtime import resource_root
        path=resource_root()/'models/track_action_classifier.joblib'
        if not path.is_file():return unavailable_actions()
        import joblib
        from .track_motion import features
        from collections import Counter
        model=joblib.load(path)
        votes=Counter()
        for start in range(0,frame_count-15,16):
            if cancel():raise InterruptedError('Action recognition cancelled')
            window=[boxes.get(i) for i in range(start,start+16)]
            if all(box is not None for box in window):
                votes.update(model.predict([features(window)]).tolist())
        result=unavailable_actions()
        result['motion_clip_predictions']=dict(votes)
        result['reason']='Experimental 16-frame clip predictions: '+(', '.join(f'{k} {v}' for k,v in sorted(votes.items())) or 'insufficient continuous tracking')+'. Match event counts require validation. Serve and pass are unsupported.'
        return result
    import cv2
    import numpy as np
    import torch
    model=torch.jit.load(str(asset('actions')),map_location='cpu').eval()
    cap=cv2.VideoCapture(str(video)); buffer=[]; events=[]; classified=0; current=None
    try:
        for frame_index in range(frame_count):
            if cancel():raise InterruptedError('Action recognition cancelled')
            ok,frame=cap.read()
            if not ok:break
            box=boxes.get(frame_index)
            if box is None:buffer=[];current=None;continue
            x1,y1,x2,y2=map(int,box);h,w=frame.shape[:2];crop=frame[max(0,y1):min(h,y2),max(0,x1):min(w,x2)]
            if not crop.size:buffer=[];current=None;continue
            crop=cv2.cvtColor(cv2.resize(crop,(224,224)),cv2.COLOR_BGR2RGB).astype('float32')/255
            buffer.append((frame_index,crop))
            if len(buffer)!=16:continue
            tensor=torch.from_numpy(np.stack([row[1] for row in buffer])).permute(3,0,1,2)[None]
            with torch.no_grad():logits=model(tensor)
            if tuple(logits.shape)!=(1,7) or not torch.isfinite(logits).all():raise ValueError('Invalid action model output')
            probability,index=logits.softmax(-1)[0].max(0); label=contract['classes'][int(index)]
            start=buffer[0][0];end=buffer[-1][0]+1;buffer=[]
            if label=='unknown' or float(probability)<float(contract.get('confidence_threshold',.7)):
                current=None;continue
            classified+=16
            if current and current['action']==label and current['end_frame']==start:current['end_frame']=end
            else:
                current=dict(action=label,start_frame=start,end_frame=end);events.append(current)
    finally:cap.release();del model
    return dict(status='available' if classified==frame_count else 'partial' if classified else 'unavailable',
        counts={name:sum(event['action']==name for event in events) if classified else None for name in ACTION_NAMES},
        unknown_seconds=(frame_count-classified)/fps,events=events,
        reason='Model-estimated consecutive action-clip episodes; unknown frames are excluded. Not ball-touch or point counts.')


def safe_recognize_actions(*args,**kwargs):
    try:return recognize_actions(*args,**kwargs)
    except InterruptedError:raise
    except Exception as exc:
        result=unavailable_actions();result['reason']='Individual action inference unavailable ('+type(exc).__name__+'). Team statistics were retained.'
        return result


class JerseyOCR:
    """Greedy CTC ONNX adapter, blank index 0; weights/alphabet must be bundled.

    Contract: grayscale NCHW 1x1x32x128, normalized [-1,1]; output 1xTxC.
    No model discovery or download takes place. Suggestions require review.
    """
    def __init__(self):
        self.net=None
        if asset('ocr').is_file() and asset('ocr_alphabet').is_file():
            import cv2
            self.net=cv2.dnn.readNetFromONNX(str(asset('ocr')))
            self.alphabet=asset('ocr_alphabet').read_text(encoding='utf-8').strip()
    def read(self,crop):
        if self.net is None: return dict(status='unavailable',jersey=None,reason='OCR weights are not bundled; use manual confirmation')
        import cv2
        import numpy as np
        gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY); image=cv2.resize(gray,(128,32)).astype('float32')/127.5-1
        self.net.setInput(image[None,None]); logits=self.net.forward()
        if logits.ndim!=3 or logits.shape[0]!=1 or logits.shape[2]!=len(self.alphabet)+1:
            raise ValueError('OCR model does not match the bundled CTC contract')
        ids=logits[0].argmax(-1); text=''; previous=-1
        for index in ids:
            if index and index!=previous: text+=self.alphabet[int(index)-1]
            previous=index
        valid=text.isdigit() and 1<=len(text)<=2
        return dict(status='suggestion' if valid else 'unreadable',jersey=text if valid else None,
                    reason='Unverified OCR suggestion; confirm against the video')
