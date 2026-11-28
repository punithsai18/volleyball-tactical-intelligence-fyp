"""Fail-closed capability inventory; a file alone is not model validation."""
import importlib.util
import json
from .runtime import asset,resource_root


def inventory():
    entries={}
    for key,title in [('players','Player detector'),('ball','Ball detector'),('hgb','Team-behaviour HGB'),
                      ('ocr','Jersey OCR'),('actions','Individual action recognition'),('llm','Local report language model')]:
        path=asset(key); ready=path.is_file()
        detail='Local weights present; runtime compatibility checked on load' if ready else 'Required model weights are not bundled'
        if key=='ocr' and ready and not asset('ocr_alphabet').is_file(): ready=False; detail='OCR alphabet is missing'
        if key=='actions':
            from .recognition import action_contract
            try: ready=action_contract() is not None
            except (ValueError,OSError) as exc:ready=False;detail=str(exc)
            if not ready and not path.is_file():detail='Requires a validated seven-class player_rgb_clip_v1 action checkpoint and validation record'
        if key=='llm' and ready and importlib.util.find_spec('llama_cpp') is None: ready=False; detail='Bundled llama.cpp Python runtime is missing'
        entries[key]=dict(title=title,available=ready,path=str(path),detail=detail)
    return entries


def release_readiness():
    capabilities=inventory(); blockers=[]
    for key,value in capabilities.items():
        if not value['available']: blockers.append(value['title']+': '+value['detail'])
    manifest=resource_root()/'models'/'release_manifest.json'
    if not manifest.is_file(): blockers.append('Reviewed redistribution/license and validation manifest is missing')
    else:
        data=json.loads(manifest.read_text(encoding='utf-8'))
        if not data.get('redistribution_reviewed'): blockers.append('Model redistribution has not been approved in release manifest')
    return dict(full_release_ready=not blockers,blockers=blockers,capabilities=capabilities)
