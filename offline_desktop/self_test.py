"""Automatable frozen-executable check; no developer Python interpreter needed."""
import json
import os
from pathlib import Path
import traceback


def run(output,guard,video=None,selection_fixture=None):
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    try:
        os.environ['QT_QPA_PLATFORM']='offscreen'
        from PySide6.QtWidgets import QApplication
        from .runtime import asset,resource_root,ensure_font
        from .capabilities import inventory
        from .gui import Window
        from .reports import write_pdf
        import imageio_ffmpeg
        import joblib
        import torch
        import cv2
        import lap
        app=QApplication([]);ensure_font()
        status=inventory()
        for key in ('players','ball','hgb'):
            if not status[key]['available']:raise ValueError('Core model unavailable: '+key)
        bundle=joblib.load(asset('hgb'))
        assert 'pipeline' in bundle
        ffmpeg=Path(imageio_ffmpeg.get_ffmpeg_exe())
        if getattr(__import__('sys'),'frozen',False) and not ffmpeg.resolve().is_relative_to(resource_root().resolve()):
            raise ValueError('FFmpeg was not bundled inside the application')
        record=None
        if video:
            from .engine import preview,analyze
            if selection_fixture is None:raise ValueError('Real-video QA requires an explicitly reviewed court/roster fixture')
            fixture=json.loads(Path(selection_fixture).read_text())
            frame,people=preview(video,(0,0,1,1),court_polygon=fixture['court_polygon'],show_off_court=True)
            if not people:raise ValueError('No players detected in smoke video')
            record=analyze(video,fixture['selection'],(0,0,1,1),fixture['jersey'],'Reviewed team',
                court_polygon=fixture['court_polygon'],team_selections=fixture['team_selections'])
            if record['inference_errors'] or not record['player_analysis']['classified_seconds']:raise ValueError('HGB did not classify reliable reviewed-team inputs')
        window=Window()
        if record:
            window.record=record;window.render_record();write_pdf(record,output.parent/'frozen_player_report.pdf')
        window.show();app.processEvents();window.grab().save(str(output.parent/'frozen_desktop.png'));window.close();app.processEvents()
        if guard.attempts:raise ValueError('Networking was attempted during the offline test')
        data=dict(passed=True,frozen=bool(getattr(__import__('sys'),'frozen',False)),network_attempts=guard.attempts,
            models={k:str(asset(k)) for k in ('players','ball','hgb')},ffmpeg=str(ffmpeg),
            processed_frames=record['processed_frames'] if record else None,
            tracking_pipeline_version=record.get('tracking_pipeline_version') if record else None,
            approved_track_ids=record.get('approved_track_ids') if record else None,
            action_counts=record['individual_actions']['counts'] if record else None)
        output.write_text(json.dumps(data,indent=2));return 0
    except Exception:
        output.write_text(json.dumps(dict(passed=False,error=traceback.format_exc(),network_attempts=guard.attempts),indent=2));return 1
