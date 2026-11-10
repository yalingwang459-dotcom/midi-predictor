#!/usr/bin/env python3
"""Model-free repeat-count and whole-study terminal evidence reconstruction."""
import gzip,hashlib,json
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=json.loads((ROOT/'training/reports/future-attacks-v113-protocol.json').read_text())['source_protocol'];rows=[]
 for name in ['spacing-events-v90','division-sources-v96','horn-studies-v105']:rows.extend(json.loads(s) for s in gzip.decompress((ROOT/f'training/research-archives/{name}/review-records.jsonl.gz').read_bytes()).splitlines())
 train=[(i,r) for i,r in enumerate(rows) if r['split_group'] not in p['validation_work_groups']];assert len(train)==17400;r=json.loads((ROOT/'training/reports/repeat-evidence-v114-audit.json').read_text())
 for result in r['results']:
  k=result['zero_intervals'];selected=[]
  for i,row in train:
   pitches=[t['pitch'] for t in row['observed'] if t['pitch'] is not None]
   if len(pitches)>k and all(x==pitches[-1] for x in pitches[-k-1:]):selected.append((i,row))
  assert len(selected)==result['contexts'];assert sum(row['target']['pitch']==row['observed'][-1]['pitch'] for _,row in selected)==result['next_repeat'];assert dict(Counter(row['canonical_work'] for _,row in selected))==result['per_work']
  if k==8:assert [i for i,_ in selected]==[c['record_index'] for c in result['cases']]
 source=ROOT/'training/source-candidates/kopprasch-op6/notation-events-quarantined.json';h=sha(source);a=json.loads((ROOT/'training/reports/horn-studies-v105-audit.json').read_text());assert h==a['notation_archive_sha256']==p['source_notation_sha256'];raw=json.loads(source.read_text())['studies']['40']['concert_events'];music=[e for e in raw if e['kind']=='note'];last=music[-1];count=0
 for e in reversed(music):
  if e['pitch_midi']!=last['pitch_midi']:break
  count+=1
 assert count==r['terminal_source_evidence']['terminal_same_pitch_attacks']==12;assert raw[-1]['kind']=='bar' and raw[-1]['mark']=='|.';assert all(row['source_previous_event_index']!=297 for _,row in train if row['canonical_work']=='KoppraschG:Op6:40');assert sum(c['next_interval']!=0 for c in r['results'][-1]['cases'])==0
 out=dict(all_checks_passed=True,independent_archive_train_rows=len(train),repeat_context_counts_and_successors_rebuilt=True,source_notation_sha256=h,hash_matches_original_v105_and_v113_training_protocol=True,terminal_run_independently_counted_from_raw_notes=count,final_barline_verified=True,optimizer_updates=0,installed=False);(ROOT/'training/reports/terminal-source-v114-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED',len(train),count)
if __name__=='__main__':main()
