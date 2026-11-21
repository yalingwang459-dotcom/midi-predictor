"""Supplemental documented source-path numeric-row screen; no model loading."""
import gzip,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 lines=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-loeillet-v225/candidates.json.gz').read_bytes()));patterns={n:{} for n in (8,16)}
 for line in lines:
  p=[x['pitch'] for x in line['notes']];d=[b-a for a,b in zip(p,p[1:])]
  for n in patterns:
   for i in range(len(d)-n+1):patterns[n].setdefault(tuple(d[i:i+n]),[]).append(dict(line=line['line'],offset=i))
 paths=sorted((ROOT/'training/weights/research').glob('*memory.json.gz'));pp=ROOT/'training/reports/studio-numeric-memory-v227-protocol.json';p=dict(date='2026-11-21',prior_report_sha256=sha(ROOT/'training/reports/studio-source-lineage-v226.json'),decoder_source='training/source_path_model.py',decoder_sha256=sha(ROOT/'training/source_path_model.py'),files=[dict(path=str(x.relative_to(ROOT)),sha256=sha(x)) for x in paths],design='Documented source-path context/future numeric rows: onset,channel,pitch,duration,velocity. Screen context plus contiguous future for relative pitch8/16patterns. Strictly validate row types/ranges; record nonmatching schemas. No model or optimizer, no inference, no training admission. Supplemental finite memory-file inventory, not exhaustive numeric-event schema coverage.')
 if pp.exists():assert json.loads(pp.read_text())==p
 else:pp.write_text(json.dumps(p,indent=2)+'\n')
 result=[]
 for path in paths:
  obj=json.loads(gzip.decompress(path.read_bytes()));counts={8:0,16:0};recognized=0;other=0;examples=[]
  def valid(rows):return isinstance(rows,list) and all(isinstance(e,list) and len(e)==5 and all(type(v) in (int,float) for v in e) and type(e[2]) is int and 0<=e[2]<=127 and 0<=e[1]<=15 and e[3]>0 and 0<=e[4]<=127 for e in rows)
  def walk(x):
   nonlocal recognized,other
   if isinstance(x,dict):
    if 'context' in x and 'future' in x:
     if valid(x['context']) and valid(x['future']):
      recognized+=1;notes=x['context']+x['future'];pitches=[e[2] for e in notes];d=[b-a for a,b in zip(pitches,pitches[1:])]
      for n in patterns:
       for i in range(len(d)-n+1):
        matches=patterns[n].get(tuple(d[i:i+n]))
        if matches:
         counts[n]+=1
         if len(examples)<12:examples.append(dict(work=x.get('work'),intervals=n,offset=i,candidate=matches[:4]))
     else:other+=1
    else:
     for value in x.values():walk(value)
   elif isinstance(x,list):
    for value in x:walk(value)
  walk(obj);result.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path),recognized_context_future_pairs=recognized,other_context_future_schemas=other,window_match_counts=counts,examples=examples))
 out=dict(complete=True,protocol_sha256=sha(pp),files=result,models_loaded=False,optimizer_updates=0,training_admitted=False,fresh_blind_certified=False,limitations='Pitch-only8/16is a descriptive overlap screen, not proof of copying or historical training. Numeric schema validated against documented source-path code, not arbitrary arrays. Does not close large-artifact/other-schema gaps in v226. Whole collection stays reserved.')
 (ROOT/'training/reports/studio-numeric-memory-v227.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps([{k:v for k,v in x.items() if k!='examples'} for x in result],indent=2))
if __name__=='__main__':main()
