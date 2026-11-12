#!/usr/bin/env python3
"""All-model onset and pause probe summaries; exploratory, no selection."""
import gzip,hashlib,json
from collections import Counter
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def main():
 p=ROOT/'training/reports/failure-onsets-v145.json';r=json.loads(p.read_text());v=json.loads((ROOT/'training/reports/failure-onsets-v145-verification.json').read_text());assert v['all_checks_passed'] and v['audit_sha256']==hashlib.sha256(p.read_bytes()).hexdigest();results=json.loads(gzip.decompress((ROOT/r['raw_path']).read_bytes()));out=[]
 for a in results:
  item=dict(arm=a['arm'],seed=a['seed'],kinds={},pause_groups={})
  for kind in ['real','cold']:
   cases=[c for c in a['cases'] if c['kind']==kind];direction=[c for c in cases if c['onsets']['first_directional24_window_start'] is not None]
   item['kinds'][kind]=dict(n=len(cases),boundaries=sum(c['onsets']['first_physical_midi_bound_attack'] is not None for c in cases),directional=len(direction),direction_onset_histogram=dict(Counter(c['onsets']['first_directional24_window_start'] for c in direction)),direction_before_full_context=sum(c['onsets']['first_full64_context_step'] is None or c['onsets']['first_directional24_window_start']<c['onsets']['first_full64_context_step'] for c in direction),direction_starts_at_seen_anchor=sum(c['self_trace96'][c['onsets']['first_directional24_window_start']]['train_anchor_positions']>0 for c in direction),unseen_anchor_cases=sum(c['onsets']['first_unseen_train_anchor_step'] is not None for c in cases))
  for name,condition in [('TP',lambda p:p['actual_positive_wait'] and p['predicted_positive_wait']),('FP',lambda p:not p['actual_positive_wait'] and p['predicted_positive_wait']),('FN',lambda p:p['actual_positive_wait'] and not p['predicted_positive_wait'])]:
   rows=[p for p in a['pause_rows'] if condition(p)];item['pause_groups'][name]=dict(n=len(rows),last_duration_histogram=dict(Counter(p['context_last8'][-1]['written_duration_quarters'] for p in rows)),per_work=dict(Counter(p['work'] for p in rows)),last8contains_silence=sum(any(t['pitch'] is None for t in p['context_last8']) for p in rows),mean_pause_mass=sum(p['state']['pause_mass'] for p in rows)/len(rows) if rows else None)
  out.append(item)
 output=dict(scope='All models and cases; onset indices zero-based. Original source agreement is not aesthetic quality. Last-duration/next-silence association is observational, not proof of an exclusive causal shortcut. No optimization or output rule.',audit_sha256=v['audit_sha256'],results=out,installed=False)
 path=ROOT/'training/reports/failure-onsets-v145-summary.json';path.write_text(json.dumps(output,indent=2)+'\n')
 for a in out:print(a['arm'],a['seed'],a['kinds'])
if __name__=='__main__':main()
