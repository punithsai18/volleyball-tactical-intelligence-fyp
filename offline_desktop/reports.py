"""Direct local HTML, CSV and Qt PDF export. No browser/server/network required."""
import csv
import html
import io
from pathlib import Path


def text(value): return 'Unavailable' if value is None else str(value)


def individual_action_display(actions):
    votes = actions.get('motion_clip_predictions')
    if votes is None:
        return 'Count', actions['counts'], actions.get('reason', '')
    total = sum(votes.values())
    rows = {name: votes.get(name, 0) if total else None
            for name in ('set', 'spike', 'block', 'dig', 'other')}
    rows.update({'pass': 'Unsupported', 'serve': 'Unsupported'})
    note = (f'{total} complete 16-frame clips classified. One action can span several clips.'
            if total else 'Insufficient continuous tracking for a 16-frame prediction.')
    return 'Predicted clips', rows, note


def render_html(record):
    p=record['selected_player']; esc=lambda value:html.escape(str(value))
    rows=''.join(f'<tr><td>{esc(name)}</td><td>{text(count)}</td><td>{"Unavailable" if p["seconds_by_class"][name] is None else format(p["seconds_by_class"][name],".2f")+"s"}</td></tr>' for name,count in p['counts'].items())
    unit, values, note = individual_action_display(record['individual_actions'])
    actions=''.join(f'<tr><td>{esc(name.title())}</td><td>{esc(text(count))}</td></tr>' for name,count in values.items())
    events=''.join(f'<tr><td>{esc(e["class"])}</td><td>{e["start_sec"]:.2f}–{e["end_sec"]:.2f}s</td><td>{e["observed_seconds"]:.2f}s</td></tr>' for e in p['events'])
    narrative=''.join('<p>'+esc(line)+'</p>' for line in record['narrative']['paragraphs'])
    return f'''<!doctype html><html><head><meta charset="utf-8"><style>body{{font-family:Arial,sans-serif;color:#183b30;font-size:11pt;line-height:1.5}}h1{{font-size:24pt}}h2{{font-size:15pt;margin-top:22pt}}table{{border-collapse:collapse;width:100%;margin:12pt 0}}th,td{{border-bottom:1px solid #d9e4df;padding:8pt;text-align:left}}.note{{background:#eef5f0;padding:12pt;font-size:10pt}}small{{color:#61786c}}</style></head><body>
<p>VOLLEYTACTIX · OFFLINE PLAYER PERFORMANCE ANALYZER</p><h1>Player #{esc(record['jersey'])}</h1>
<p>Team region: {esc(record['team'])} · Track {esc(p['track_id'])} · {'User-confirmed initial identity' if p.get('identity_confirmed') else 'Unverified track identity'}</p>
<small>Source: {esc(record['filename'])}<br>Analyzed: {record['duration_sec']:.2f}s · {record['processed_frames']} frames<br>Team model: HGB · Tracker: BoT-SORT</small>
<h2>Observation coverage</h2><p>Directly observed: {p['observed_seconds']:.2f}s ({p['coverage']:.1%}). Unclassified video: {record['player_analysis']['unclassified_seconds']:.2f}s.</p>
<div class="note">Team-class episode counts describe visible participation, not individual touches, successes or blame. Identity continuity is heuristic after the user's initial confirmation. Court geometry is uncalibrated. Unknown actions are unavailable, not zero.</div>
<h2>Team-context involvement</h2><table><tr><th>Predicted team class</th><th>Observed episodes</th><th>Observed time</th></tr>{rows}</table>
<h2>Individual actions</h2><p>{esc(note)}</p><table><tr><th>Action</th><th>{unit}</th></tr>{actions}</table>
<h2>Coaching review</h2>{narrative}<small>Narrative method: {esc(record['narrative']['method'])}. {esc(record['narrative'].get('fallback_reason') or '')}</small>
<h2>Timestamped evidence</h2><table><tr><th>Team class</th><th>Video interval</th><th>Observed time</th></tr>{events or '<tr><td colspan="3">No reliable classified episodes available.</td></tr>'}</table>
<h2>Coach notes</h2><p>{esc(p.get('notes','') or 'No notes entered.')}</p></body></html>'''


def write_pdf(record,path):
    from PySide6.QtGui import QTextDocument,QPdfWriter,QPageSize
    from .runtime import ensure_font
    from PySide6.QtGui import QFont
    ensure_font()
    doc=QTextDocument();doc.setDefaultFont(QFont('DejaVu Sans',10)); doc.setHtml(render_html(record).replace('Arial,sans-serif','DejaVu Sans,sans-serif'))
    writer=QPdfWriter(str(path)); writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4)); writer.setResolution(96)
    doc.print_(writer)


def write_csv(record,path):
    def safe(value):
        value=text(value)
        return "'"+value if value.lstrip().startswith(('=','+','-','@')) else value
    p=record['selected_player']
    with Path(path).open('w',newline='',encoding='utf-8-sig') as handle:
        writer=csv.writer(handle); writer.writerow(['Player jersey',safe(record['jersey']),'Track',p['track_id']]); writer.writerow(['Source',safe(record['filename'])])
        writer.writerow(['Category','Class/action','Observed count'])
        for name,count in p['counts'].items(): writer.writerow(['Team context',name,text(count)])
        unit, values, _ = individual_action_display(record['individual_actions'])
        category = 'Individual action (predicted clips)' if unit == 'Predicted clips' else 'Individual action'
        for name,count in values.items(): writer.writerow([category,name,text(count)])
        writer.writerow([]); writer.writerow(['Team class','Start seconds','End seconds','Observed seconds'])
        for e in p['events']: writer.writerow([e['class'],e['start_sec'],e['end_sec'],e['observed_seconds']])
