#!/usr/bin/env python3
"""Posthoc descriptive failure windows, using saved same-context decisions only."""
import gzip, hashlib, importlib.util, json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('audit132',ROOT/'scripts/audit-prefix-components-v132.py')
audit=importlib.util.module_from_spec(spec);spec.loader.exec_module(audit)
path=ROOT/'training/research-archives/prefix-components-v132.json.gz'
raw=gzip.decompress(path.read_bytes());data=json.loads(raw);out=[]
for seed in (17,29):
 for mode in ('token','history'):
  trajectories=[t for t in data['trajectories'] if t['seed']==seed and t['mode']==mode]
  windows={}
  for kind in ('same24','directional24'):
   starts=[];established=[];all_contexts=[];other_exits=0
   for t in trajectories:
    at=t['triggers'][kind]
    if at is None:continue
    start=at-23;assert start>=0
    window=t['records'][start:at+1];assert len(window)==24
    starts.append(window[0]);established.append(window[-1]);all_contexts.extend(window)
    other_exits+=sum((d['other_joint_delta'] != 0) if kind=='same24' else (not(0<d['other_joint_delta']<=2) if d['joint_delta']>0 else not(-2<=d['other_joint_delta']<0)) for d in window[1:])
   windows[kind]=dict(cases=len(starts),first_generated_attack_in_first_qualifying_run=audit.summarize(starts),
      all24contexts=audit.summarize(all_contexts),other_model_breaks_at_following23_contexts=other_exits,
      comparison_contexts=23*len(starts))
  out.append(dict(seed=seed,mode=mode,windows=windows))
report=dict(scope='Posthoc descriptive first qualifying24event windows. Generated events only, no claim this is first onset including observed prefix. Other-model decisions are on original trajectory contexts, not ablation rollouts or musical targets. No training or candidate selection.',archive_uncompressed_sha256=hashlib.sha256(raw).hexdigest(),results=out,installed=False)
(ROOT/'training/reports/prefix-components-v132-windows.json').write_text(json.dumps(report,indent=2)+'\n')
for r in out:print(r)
