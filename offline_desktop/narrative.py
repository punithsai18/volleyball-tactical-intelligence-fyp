"""Fact-grounded local report composition, with deterministic fallback.

LLM selects fact IDs/order only. Rendered numbers always come from structured
statistics, so an unconstrained model cannot invent action counts or blame.
"""
import importlib.util
import json
from .runtime import asset


def facts_for(player,actions=None):
    facts={'coverage':f"The selected track was directly observed for {player['observed_seconds']:.2f} seconds ({player['coverage']:.1%} of the analyzed video).",
        'identity':('Jersey-to-track identity was confirmed by the user; automatic tracking may still contain identity swaps.' if player.get('identity_confirmed') else 'Jersey-to-track identity is unverified; this report refers only to the selected automatic track.'),
        'actions':'Individual set, pass, serve, spike, block and dig counts are unavailable because a validated action model is not bundled.',
        'review':'Review the timestamped video evidence before drawing coaching conclusions. Team labels do not assign individual responsibility.'}
    for name,count in player['counts'].items():
        facts[name]='Observed '+name.lower()+(' episodes are unavailable: no reliable classified observation exists.' if count is None else f' context: {count} episode(s), {player["seconds_by_class"][name]:.2f} observed seconds.')
    if actions and actions.get('status') in ('available','partial'):
        facts['actions']='Model-estimated individual action episodes: '+', '.join(name+': '+('unavailable' if count is None else str(count)) for name,count in actions['counts'].items())+'. Unknown frames are excluded.'
    return facts


def compose(player,use_llm=True,actions=None):
    facts=facts_for(player,actions); order=list(facts); method='deterministic template'; reason=None; llm=None
    if use_llm and asset('llm').is_file() and importlib.util.find_spec('llama_cpp') is not None:
        try:
            from llama_cpp import Llama
            llm=Llama(model_path=str(asset('llm')),n_ctx=2048,n_gpu_layers=0,verbose=False)
            schema={'type':'object','properties':{'fact_ids':{'type':'array','items':{'type':'string','enum':list(facts)}}},'required':['fact_ids'],'additionalProperties':False}
            output=llm.create_chat_completion(messages=[{'role':'system','content':'Order the supplied fact IDs for a volleyball coaching report. Return JSON only. Never add facts.'},
                {'role':'user','content':json.dumps(facts)}],response_format={'type':'json_object','schema':schema},temperature=0,max_tokens=256)
            selection=json.loads(output['choices'][0]['message']['content'])['fact_ids']
            if not isinstance(selection,list) or any(not isinstance(item,str) or item not in facts for item in selection): raise ValueError('Unrecognized fact IDs')
            order=list(dict.fromkeys(selection+list(facts))); method='local LLM fact ordering with deterministic text'
        except Exception as exc: reason=type(exc).__name__+': local LLM failed; fixed-text report retained'
        finally:
            if llm is not None:
                try:llm.close()
                except Exception:reason='Local LLM cleanup failed; fixed statistics retained'
    elif use_llm: reason='Bundled GGUF model or llama.cpp runtime unavailable; fixed-text report retained'
    return dict(method=method,fallback_reason=reason,paragraphs=[facts[key] for key in order])
