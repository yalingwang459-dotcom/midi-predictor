#!/usr/bin/env python3
"""Create review-only exact next-event records, preserving whole-work grouping."""
import gzip,hashlib,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from training.monophonic_admission import check_line,next_event_rows
ROOT=Path(__file__).resolve().parents[1]
def main():
 qfile=ROOT/'training/source-candidates/quantz/notation-structure-quarantined.json';gfile=ROOT/'training/source-candidates/giuliani-op38/named-voices-quarantined.json';q=json.loads(qfile.read_text());g=json.loads(gfile.read_text());lines=[]
 for source in q['relations']:lines.append((q['canonical_work'],source['source_variable'],source['all_notation_events'],'explicit solo flute source'))
 for source in g['voices']:
  if source['source_voice']=='upperVoice':lines.append((g['canonical_work'],source['role']+':upperVoice',source['events'],'explicit upper voice; melodic function unverified'))
 checks=[];rows=[]
 for work,name,events,scope in lines:
  result=check_line(events);count=0
  if result['structurally_eligible']:
   try:prepared=next_event_rows(events,work,name)
   except ValueError:result['structurally_eligible']=False;result['reasons'].append('rest_outside_runtime_0_to_48')
   else:rows.extend(prepared);count=len(prepared)
  checks.append(dict(canonical_work=work,source_line=name,identity_scope=scope,structurally_eligible=result['structurally_eligible'],reasons=result['reasons'],principal_note_count=result['principal_note_count'],next_event_records=count,training_admitted=False))
 out=ROOT/'training/research-archives/source-lines-v87';out.mkdir(exist_ok=True)
 content=''.join(json.dumps(row,separators=(',',':'))+'\n' for row in rows).encode()
 with (out/'review-records.jsonl.gz').open('wb') as stream:
  with gzip.GzipFile(filename='',mode='wb',fileobj=stream,mtime=0) as z:z.write(content)
 assert gzip.decompress((out/'review-records.jsonl.gz').read_bytes())==content
 report=dict(status='EXACT_SOURCE_NEXT_EVENT_RECORDS_FOR_REVIEW_NOT_TRAINING_ADMITTED',inputs_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (qfile,gfile)},checked_lines=checks,structurally_eligible_lines=sum(x['structurally_eligible'] for x in checks),independent_work_groups=sorted(set(r['canonical_work'] for r in rows)),records=len(rows),uncompressed_sha256=hashlib.sha256(content).hexdigest(),training_admitted=False,optimizer_updates=0,limitations=['Structural eligibility is not melodic-function or aesthetic approval. Only two canonical families are considered; variations must never be split across train/validation.','Entire ornate/chordal/off-grid lines rejected, not cropped to make them pass. This reduces style coverage and must not become a bias toward simple music.','Notation clocks are written, not unfolded repeat performances. No velocity, key, harmonic or phrase labels fabricated.','No optimizer-ready conversion or independent-work train/test split is asserted; reviewed records remain quarantined.'])
 (ROOT/'training/reports/source-lines-v87-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:report[k] for k in ['structurally_eligible_lines','independent_work_groups','records']},indent=2))
if __name__=='__main__':main()
