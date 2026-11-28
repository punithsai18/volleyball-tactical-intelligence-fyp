"""Observed player participation in team-classification episodes.

Track IDs are heuristic within one video. Team labels never establish that a
particular player caused an attack, delay, point, or spacing breakdown.
"""
from collections import Counter
import csv
from datetime import datetime, timezone
import html
import io
import json
import math
from pathlib import Path
import threading
import uuid

CLASSES=('Coordinated Attack','Coordinated Defense','Delayed Support','Spacing Breakdown')
DATA=Path(__file__).resolve().parent/'data'/'player_analyses'
LOCK=threading.RLock()
COUNTING_RULE=('One episode is a continuous run of the same predicted team label. A player is counted once per episode '
               'when directly observed with detection confidence >=0.25. Each frame uses its latest covering inference window; '
               'overlapping windows are not separate actions and uncovered frames remain unclassified. '
               'These are observed team-context episodes, not verified individual attacks, defensive actions, faults, or points.')


def build_player_analysis(observations, decisions, fps, frame_count, portraits=None):
    """Resolve bounded inference windows once per frame; never fabricate labels."""
    if not math.isfinite(fps) or fps<=0: raise ValueError('FPS must be positive')
    frames={int(row['frame']):row['players'] for row in observations if 0<=int(row['frame'])<frame_count}
    labels=[None]*frame_count
    for decision in sorted(decisions,key=lambda d:int(d['frame'])):
        start=max(0,int(decision.get('start_frame',decision['frame'])))
        end=min(frame_count,int(decision.get('end_frame',frame_count)))
        for f in range(start,end): labels[f]=decision if decision.get('tactic') in CLASSES else None
    episodes=[]; tracks={}
    for f in range(frame_count):
        current=labels[f]
        label=current['tactic'] if current else 'Unclassified'
        if not episodes or episodes[-1]['class']!=label:
            episodes.append(dict(id=len(episodes)+1,**{'class':label},start_frame=f,end_frame=f+1,
                                 confidence_sum=0.,classified_frames=0,observed={}))
        episode=episodes[-1]; episode['end_frame']=f+1
        probability=float(current.get('confidence',0)) if current else 0.
        episode['confidence_sum']+=probability; episode['classified_frames']+=1
        seen=set()
        for player in frames.get(f,[]):
            tid=str(player['track_id'])
            if tid in seen or player.get('lost_frames',0)>0 or float(player.get('confidence',0))<.25: continue
            seen.add(tid)
            track=tracks.setdefault(tid,dict(track_id=tid,label='Track '+tid,observed_frames=0,first_frame=f,last_frame=f,
                detection_sum=0.,roles=Counter()))
            track['observed_frames']+=1; track['last_frame']=f
            track['detection_sum']+=float(player['confidence']); track['roles'][player.get('role','Unknown')]+=1
            episode['observed'][tid]=episode['observed'].get(tid,0)+1
    public_episodes=[]
    for episode in episodes:
        n=episode['end_frame']-episode['start_frame']
        public_episodes.append(dict(id=episode['id'],**{'class':episode['class']},
            start_sec=episode['start_frame']/fps,end_sec=episode['end_frame']/fps,
            duration_sec=n/fps,model_probability=episode['confidence_sum']/n,
            observations={tid:dict(frames=count,seconds=count/fps,coverage=count/n) for tid,count in episode['observed'].items()}))
    players=[]
    for tid,track in sorted(tracks.items(),key=lambda item:int(item[0])):
        events=[dict(id=e['id'],**{'class':e['class']},start_sec=e['start_sec'],end_sec=e['end_sec'],
                     duration_sec=e['duration_sec'],observed_seconds=e['observations'][tid]['seconds'],
                     visibility=e['observations'][tid]['coverage'],model_probability=e['model_probability'])
                for e in public_episodes if tid in e['observations'] and e['class'] in CLASSES]
        counts={name:sum(e['class']==name for e in events) for name in CLASSES}
        seconds={name:sum(e['observed_seconds'] for e in events if e['class']==name) for name in CLASSES}
        players.append(dict(track_id=tid,label=track['label'],name='',jersey='',identity_confirmed=False,notes='',
            portrait_url=(portraits or {}).get(tid),coverage=track['observed_frames']/max(frame_count,1),
            observed_seconds=track['observed_frames']/fps,first_seen_sec=track['first_frame']/fps,
            last_seen_sec=(track['last_frame']+1)/fps,mean_detection_confidence=track['detection_sum']/track['observed_frames'],
            suggested_role=track['roles'].most_common(1)[0][0],counts=counts,seconds_by_class=seconds,
            total_episodes=sum(counts.values()),events=events))
    return dict(classes=list(CLASSES),players=players,episodes=public_episodes,counting_rule=COUNTING_RULE,
                identity_note='Track identities and suggested roles are heuristic. Review video before assigning a roster name or jersey.',
                classified_seconds=sum(e['duration_sec'] for e in public_episodes if e['class'] in CLASSES),
                unclassified_seconds=sum(e['duration_sec'] for e in public_episodes if e['class']=='Unclassified'))


def record_path(analysis_id):
    if len(analysis_id)!=24 or any(c not in '0123456789abcdef' for c in analysis_id): raise ValueError('Invalid analysis ID')
    return DATA/(analysis_id+'.json')


def save(record):
    DATA.mkdir(parents=True,exist_ok=True)
    with LOCK:
        path=record_path(record['id']); temporary=path.with_suffix('.tmp')
        temporary.write_text(json.dumps(record,ensure_ascii=False,allow_nan=False),encoding='utf-8'); temporary.replace(path)


def load(analysis_id):
    with LOCK: return json.loads(record_path(analysis_id).read_text(encoding='utf-8'))


def create(filename,model_key):
    record=dict(id=uuid.uuid4().hex[:24],filename=filename,model_key=model_key,status='uploading',progress=0,
                created_at=datetime.now(timezone.utc).isoformat(),phase='Uploading video',result=None,error=None)
    save(record); return record


def player_record(record,track_id):
    for player in (record.get('result') or {}).get('player_analysis',{}).get('players',[]):
        if player['track_id']==str(track_id): return player
    raise KeyError('Player track not found')


def export_csv(record,player):
    output=io.StringIO(); writer=csv.writer(output)
    def safe(value):
        value=str(value)
        return "'"+value if value.lstrip().startswith(('=','+','-','@')) or value.startswith(('\t','\r','\n')) else value
    writer.writerow(['Player',safe(player['name'] or player['label']),'Jersey',safe(player['jersey'])])
    writer.writerow(['Source',safe(record['filename'])]); writer.writerow(['Model',safe(record['result']['model_used'])])
    writer.writerow(['Analyzed seconds',record['result']['duration_sec']])
    writer.writerow(['Player observed seconds',player['observed_seconds'],'Tracking coverage',player['coverage']])
    writer.writerow(['Track ID',player['track_id'],'Identity manually reviewed',player['identity_confirmed']])
    writer.writerow(['Counting rule',COUNTING_RULE])
    writer.writerow(['Class','Observed episodes','Observed seconds'])
    for name in CLASSES: writer.writerow([name,player['counts'][name],round(player['seconds_by_class'][name],3)])
    writer.writerow([]); writer.writerow(['Episode','Team class','Start seconds','End seconds','Player observed seconds','Visibility','Model probability'])
    for e in player['events']: writer.writerow([e['id'],e['class'],round(e['start_sec'],3),round(e['end_sec'],3),round(e['observed_seconds'],3),round(e['visibility'],4),round(e['model_probability'],4)])
    writer.writerow([]); writer.writerow(['Coach notes',safe(player['notes'])])
    return output.getvalue()


def export_html(record,player):
    esc=lambda value:html.escape(str(value))
    title=player['name'] or player['label']; result=record['result']
    rows=''.join(f'<tr><td>{esc(name)}</td><td>{player["counts"][name]}</td><td>{player["seconds_by_class"][name]:.2f}s</td></tr>' for name in CLASSES)
    events=''.join(f'<tr><td>{e["id"]}</td><td>{esc(e["class"])}</td><td>{e["start_sec"]:.2f}–{e["end_sec"]:.2f}s</td><td>{e["observed_seconds"]:.2f}s</td><td>{e["visibility"]:.0%}</td><td>{e["model_probability"]:.1%}</td></tr>' for e in player['events'])
    return f'''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{esc(title)} — Player report</title><style>body{{font:16px system-ui;color:#18263a;max-width:920px;margin:40px auto;padding:24px;line-height:1.6}}h1{{font-size:36px}}small{{color:#526377}}table{{width:100%;border-collapse:collapse;margin:24px 0}}td,th{{text-align:left;padding:12px;border-bottom:1px solid #dce3ec}}.note{{background:#eef4fb;padding:18px;border-radius:12px}}button{{padding:12px 20px;background:#184a3c;color:white;border:0;border-radius:8px;cursor:pointer}}@media print{{button{{display:none}}body{{margin:0}}tr{{break-inside:avoid}}}}</style>
<button onclick="window.print()">Print / save as PDF</button><p>VOLLEYTACTIX · PLAYER PARTICIPATION REPORT</p><h1>{esc(title)}</h1>
<p>Jersey: {esc(player['jersey'] or 'Not assigned')} · Track {esc(player['track_id'])} · Identity: {'manually reviewed' if player['identity_confirmed'] else 'unverified'}</p>
<small>Source: {esc(record['filename'])}<br>Analysis: {esc(record['id'])} · Created: {esc(record['created_at'])}<br>Model: {esc(result['model_used'])}</small>
<h2>Observation summary</h2><p>Analyzed duration: {result['duration_sec']:.2f}s · Observed: {player['observed_seconds']:.2f}s ({player['coverage']:.1%} coverage)<br>Observed classified episodes: {player['total_episodes']} · First seen: {player['first_seen_sec']:.2f}s · Last seen: {player['last_seen_sec']:.2f}s</p>
<p>Team-context classified time: {result.get('player_analysis',{}).get('classified_seconds',0):.2f}s · Unclassified time: {result.get('player_analysis',{}).get('unclassified_seconds',0):.2f}s. These totals describe the analyzed video; player-observed time is listed separately.</p>
<div class="note">{esc(COUNTING_RULE)}<br>Track identities may swap. “Manually reviewed” records the user's review, not independently verified tracking. Model probabilities are uncalibrated. This report does not measure points, touches, effectiveness, or individual responsibility.</div>
<table><thead><tr><th>Predicted team class</th><th>Observed episodes</th><th>Player observed time</th></tr></thead><tbody>{rows}</tbody></table>
<h2>Episode log</h2><table><thead><tr><th>ID</th><th>Team class</th><th>Video interval</th><th>Observed</th><th>Visibility</th><th>Model probability</th></tr></thead><tbody>{events or '<tr><td colspan="6">No classified episodes observed.</td></tr>'}</tbody></table>
<h2>Coach notes</h2><p style="white-space:pre-wrap">{esc(player['notes'] or 'No notes added.')}</p><p>Generated from the analyzed portion only. Counts are model-derived observations for review.</p></html>'''
