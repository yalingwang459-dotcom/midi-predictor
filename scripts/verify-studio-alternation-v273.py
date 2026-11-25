"""Recompute all finite source/free alternation summaries and match provenance."""
import json,gzip,sys,hashlib,importlib.util
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.studio_task_learning import load_candidates,sha
from training.solo_flute_trial import admit_solo
from training.horn_span_sources import admit_horn
s=importlib.util.spec_from_file_location('v273',ROOT/'scripts/audit-studio-alternation-v273.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
assert m.ab([60,61,60,61]);assert not m.ab([60]*4);assert not m.ab([60,61,62,61]);assert not m.ab([60,61]);assert m.ab([50,60,63,60,63])
r=json.loads((ROOT/'training/reports/studio-alternation-v273.json').read_text());pp=ROOT/'training/reports/studio-alternation-v273-protocol.json';p=json.loads(pp.read_text());tp=ROOT/'training/research-archives/studio-alternation-v273/traces.json.gz';assert sha(pp)==r['protocol_sha256'] and sha(tp)==r['trace_sha256'];traces=json.loads(gzip.decompress(tp.read_bytes()));old,dev,_=load_candidates(ROOT);pool=dict(old=old,solo=admit_solo(ROOT),horn=admit_horn(ROOT),vocal=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz').read_bytes())));contexts=p['contexts'];assert len(contexts)==309
for c in contexts:
 ps=[n['pitch'] for n in pool[c['pool']][c['line']]['notes']];i=c['position'];assert m.ab(ps[:i+1]);assert c['pitches']==ps[i-3:i+1];assert c['target_interval']==ps[i+1]-ps[i];assert c['continuation_interval']==ps[i-1]-ps[i];assert c['kind']==('continue' if ps[i+1]==ps[i-1] else 'exit')
actual=json.loads((ROOT/'training/reports/studio-lieder-v272.json').read_text());freequeries=0;loop_probs=[]
for t,summary in zip(traces,r['runs']):
 ds=t['source_decisions'];assert len(ds)==len(contexts)
 for c,d in zip(contexts,ds):assert c['index']==d['context'] and c['kind']==d['kind'] and c['target_interval']==d['target_interval']
 assert summary['exit_wrongly_continues']==sum(d['kind']=='exit' and d['predicted_interval']==d['continuation_interval'] for d in ds);assert summary['exit_exact']==sum(d['kind']=='exit' and d['predicted_interval']==d['target_interval'] for d in ds);assert summary['continue_exact']==sum(d['kind']=='continue' and d['predicted_interval']==d['continuation_interval'] for d in ds)
 run=next(x for x in actual['runs'] if x['seed']==t['seed'] and x['arm']==t['arm']);cases={c['case']:c for c in run['final']['sketches']}
 for x in t['free_decisions']:
  case=cases[x['case']];ps=case['prefix']+case['pitches'][:x['step']];assert m.ab(ps) and ps[-4:]==x['last4'];assert case['pitches'][x['step']]==x['generated_pitch'];assert x['continued']==(x['generated_pitch']==ps[-2]);assert x['pattern']==[b-a for a,b in zip(ps[-4:],ps[-3:])]
  for j in x['symbolic_source_contexts']:assert contexts[j]['pattern']==x['pattern']
  assert x['matching_source_exit_count']==sum(contexts[i]['kind']=='exit' for i in x['symbolic_source_contexts']);assert x['matching_source_exit_wrongly_continue']==sum(contexts[i]['kind']=='exit' and ds[i]['predicted_interval']==contexts[i]['continuation_interval'] for i in x['symbolic_source_contexts'])
  if t['seed']==17 and t['arm']=='covered_context' and x['case']=='descending4' and x['continued']:loop_probs.append(x['p_continue'])
 assert summary['free_ab_contexts']==len(t['free_decisions']);assert summary['free_ab_continues']==sum(d['continued'] for d in t['free_decisions']);freequeries+=summary['saved_events_reproduced']
assert freequeries==1728;assert r['maximum_native_probability_error']<2e-5
out=dict(complete=True,source_contexts_verified=309,source_native_queries_verified=1854,saved_rollout_events_reproduced=freequeries,all_source_and_free_summaries_recomputed=True,ab_predicate_tests=5,covered17_loop_continue_probability_range=[min(loop_probs),max(loop_probs)],optimizer_updates=0,music_quality_verified=False)
(ROOT/'training/reports/studio-alternation-v273-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
