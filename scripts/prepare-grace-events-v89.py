#!/usr/bin/env python3
import gzip,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.grace_notation import next_attack_rows
ROOT=Path(__file__).resolve().parents[1]
def main():
 lines=[];inputs=[]
 p=ROOT/'training/source-candidates/quantz/notation-structure-quarantined.json';q=json.loads(p.read_text());inputs.append(p)
 for x in q['relations']:lines.append((q['canonical_work'],x['source_variable'],x['all_notation_events']))
 p=ROOT/'training/source-candidates/giuliani-op38/named-voices-quarantined.json';g=json.loads(p.read_text());inputs.append(p)
 for x in g['voices']:
  if x['source_voice']=='upperVoice':lines.append((g['canonical_work'],x['role']+':upperVoice',x['events']))
 for slug in ['cpe-wq132','quantz-capricio','bach-1005-allegro','bach-1006-gigue']:
  p=ROOT/'training/source-candidates'/slug/'notation-events-quarantined.json';x=json.loads(p.read_text());inputs.append(p)
  for key,events in x['streams'].items():lines.append((x['canonical_work'],slug+':stream'+key,events))
 checks=[];allrows=[];grace_targets=0
 for work,line,events in lines:
  assert 'BWV1013' not in work
  try:rows,tokens,trace=next_attack_rows(events,work,line)
  except ValueError as error:checks.append(dict(work=work,line=line,codec_eligible=False,reason=str(error)));continue
  allrows.extend(rows);n=sum(r['target']['role']=='grace' for r in rows);grace_targets+=n
  assert len(tokens)==len([e for e in events if e['kind'] in ('note','rest')])
  checks.append(dict(work=work,line=line,codec_eligible=True,source_attacks=sum(t['role']!='rest' for t in tokens),grace_attacks=sum(t['role']=='grace' for t in tokens),records=len(rows),grace_targets=n))
 out=ROOT/'training/research-archives/grace-events-v89';out.mkdir(exist_ok=True);raw=''.join(json.dumps(r,separators=(',',':'))+'\n' for r in allrows).encode()
 with (out/'review-records.jsonl.gz').open('wb') as f:
  with gzip.GzipFile(filename='',fileobj=f,mode='wb',mtime=0) as z:z.write(raw)
 assert gzip.decompress((out/'review-records.jsonl.gz').read_bytes())==raw
 report=dict(status='CAUSAL_GRACE_CODEC_REVIEW_RECORDS_NOT_TRAINED',inputs_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},lines=checks,records=len(allrows),grace_targets=grace_targets,work_groups=sorted(set(r['canonical_work'] for r in allrows)),uncompressed_sha256=hashlib.sha256(raw).hexdigest(),training_admitted=False,optimizer_updates=0,limitations=['Written notation events, not performed grace-note timing or a current-runtime replacement.','Negative grace offsets depend on total group duration and are audit-only; input has no absolute onset, bar, phase, offset or future group length.','Context ends at prior attack; intervening future rests are labels. Each target is one note/grace attack.','Source-written duration and role preserved; ties, chords, main-clock gaps/overlaps rejected whole-line.','No invented velocity/harmony, pitch folding, source retrieval, optimizer updates or Studio changes.','Same-source examples replace rather than add to v87/v88 rows; never pool duplicates or split a work across partitions.'])
 (ROOT/'training/reports/grace-events-v89-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['records','grace_targets','work_groups']},indent=2));print('eligible',sum(x['codec_eligible'] for x in checks),'of',len(checks))
if __name__=='__main__':main()
