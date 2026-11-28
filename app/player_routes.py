"""Persistent local analysis jobs, player roster review and report exports."""
from concurrent.futures import ThreadPoolExecutor
import json
import logging
from pathlib import Path
import threading
from fastapi import APIRouter,File,Form,HTTPException,UploadFile
from fastapi.responses import Response
from pydantic import BaseModel,Field
import player_analysis as store

router=APIRouter(prefix='/api/player-workspace',tags=['Player workspace'])
WORKER=ThreadPoolExecutor(max_workers=1,thread_name_prefix='player-analysis')
TASKS=set(); TASK_LOCK=threading.Lock()
APP_DIR=Path(__file__).resolve().parent


def read(analysis_id):
    try: return store.load(analysis_id)
    except (FileNotFoundError,ValueError): raise HTTPException(404,'Analysis not found')


def run_job(analysis_id,source,seconds,remove_source=False):
    try:
        record=store.load(analysis_id); record.update(status='running',phase='Loading detection and tactical models',progress=1); store.save(record)
        import video_service
        def progress(update):
            current=store.load(analysis_id); current.update(update); store.save(current)
        result=video_service.process_video_file(str(source),'player_analysis_'+analysis_id+'.mp4',
            model_key=record['model_key'],max_duration_sec=seconds,progress_callback=progress)
        record=store.load(analysis_id); record.update(status='completed',progress=100,phase='Analysis ready',result=result)
        store.save(record)
    except Exception:
        logging.exception('Player analysis %s failed',analysis_id)
        record=store.load(analysis_id); record.update(status='failed',phase='Analysis failed',
            error='The video could not be analyzed. Check that it is a readable volleyball video and try again. See the server log for details.')
        store.save(record)
    finally:
        if remove_source: Path(source).unlink(missing_ok=True)
        with TASK_LOCK: TASKS.discard(analysis_id)


def enqueue(record,source,seconds,remove_source=False):
    with TASK_LOCK:
        TASKS.add(record['id'])
        record.update(status='queued',phase='Waiting to analyze'); store.save(record)
    WORKER.submit(run_job,record['id'],source,seconds,remove_source)
    return record


def validate(model_key,seconds):
    import model_service
    if model_key not in model_service.MODEL_REGISTRY: raise HTTPException(422,'Unknown tactical model')
    if seconds<0 or seconds>3600: raise HTTPException(422,'Choose full video (0) or a duration up to 3600 seconds')


@router.get('/analyses')
def list_analyses():
    result=[]
    if store.DATA.exists():
        for path in store.DATA.glob('*.json'):
            try:
                record=store.load(path.stem)
                with TASK_LOCK: active=record['id'] in TASKS
                if record['status'] in ('queued','running','uploading') and not active:
                    record.update(status='failed',phase='Analysis interrupted',error='The server restarted during analysis. Upload the video again to retry.'); store.save(record)
                payload=record.get('result') or {}
                result.append({**{k:record.get(k) for k in ('id','filename','created_at','status','phase','progress','model_key')},
                    'duration_sec':payload.get('duration_sec'),'player_count':len(payload.get('player_analysis',{}).get('players',[]))})
            except (ValueError,OSError,json.JSONDecodeError): continue
    return {'analyses':sorted(result,key=lambda row:row['created_at'],reverse=True)}


@router.post('/analyses',status_code=202)
async def upload(file:UploadFile=File(...),model_key:str=Form('hist_gradient_boosting'),max_duration_sec:float=Form(30)):
    validate(model_key,max_duration_sec)
    name=(file.filename or 'match.mp4').replace('\\','/').split('/')[-1]
    suffix=Path(name).suffix.lower()
    if suffix not in ('.mp4','.mov','.avi','.mkv','.webm'): raise HTTPException(422,'Choose an MP4, MOV, AVI, MKV or WebM video')
    record=store.create(name,model_key)
    with TASK_LOCK: TASKS.add(record['id'])
    uploads=store.DATA/'uploads'; uploads.mkdir(parents=True,exist_ok=True)
    source=uploads/(record['id']+suffix); size=0
    try:
        with source.open('wb') as handle:
            while chunk:=await file.read(1024*1024):
                size+=len(chunk)
                if size>1024*1024*1024: raise HTTPException(413,'Video exceeds the 1 GB upload limit')
                handle.write(chunk)
        if not size: raise HTTPException(422,'The uploaded video is empty')
        return enqueue(record,source,max_duration_sec,True)
    except BaseException:
        source.unlink(missing_ok=True); store.record_path(record['id']).unlink(missing_ok=True)
        with TASK_LOCK: TASKS.discard(record['id'])
        raise
    finally: await file.close()


@router.post('/sample',status_code=202)
def sample(model_key:str=Form('hist_gradient_boosting')):
    validate(model_key,5)
    source=APP_DIR/'static'/'raw_match_sample.mp4'
    if not source.exists(): raise HTTPException(404,'Local sample video is unavailable')
    record=store.create('Sample match · actual video analysis',model_key)
    return enqueue(record,source,5)


@router.get('/analyses/{analysis_id}')
def get_analysis(analysis_id:str): return read(analysis_id)


class PlayerProfile(BaseModel):
    name:str=Field('',max_length=80)
    jersey:str=Field('',max_length=12)
    identity_confirmed:bool=False
    notes:str=Field('',max_length=5000)


@router.patch('/analyses/{analysis_id}/players/{track_id}')
def update_player(analysis_id:str,track_id:str,profile:PlayerProfile):
    with store.LOCK:
        record=read(analysis_id)
        try: player=store.player_record(record,track_id)
        except KeyError: raise HTTPException(404,'Player track not found')
        player.update(name=profile.name.strip(),jersey=profile.jersey.strip(),identity_confirmed=profile.identity_confirmed,notes=profile.notes)
        store.save(record)
    return player


@router.get('/analyses/{analysis_id}/players/{track_id}/report')
def report(analysis_id:str,track_id:str,format:str='html'):
    record=read(analysis_id)
    try: player=store.player_record(record,track_id)
    except KeyError: raise HTTPException(404,'Player track not found')
    filename='player_'+str(int(player['track_id']))+'_'+record['id']
    if format=='html': body,media,ext=store.export_html(record,player),'text/html','html'
    elif format=='csv': body,media,ext='\ufeff'+store.export_csv(record,player),'text/csv','csv'
    elif format=='json': body,media,ext=json.dumps(dict(analysis_id=record['id'],source=record['filename'],model=record['result']['model_used'],
        analyzed_duration_sec=record['result']['duration_sec'],classified_seconds=record['result']['player_analysis']['classified_seconds'],
        unclassified_seconds=record['result']['player_analysis']['unclassified_seconds'],
        counting_rule=store.COUNTING_RULE,identity_note=record['result']['player_analysis']['identity_note'],player=player),ensure_ascii=False),'application/json','json'
    else: raise HTTPException(422,'Report format must be html, csv or json')
    return Response(body,media_type=media,headers={'Content-Disposition':f'attachment; filename="{filename}.{ext}"'})
