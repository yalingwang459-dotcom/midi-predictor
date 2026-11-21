"""Independent per-record in-memory reference for streamed JSONL, bounded by one row."""
import gzip,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 pp=ROOT/'training/reports/studio-large-lineage-v228-protocol.json';p=json.loads(pp.read_text());r=json.loads((ROOT/'training/reports/studio-large-lineage-v228.json').read_text());assert sha(pp)==r['protocol_sha256'];prior=json.loads((ROOT/'training/reports/studio-source-lineage-v226.json').read_text());assert {x['path'] for x in r['results']}=={x['path'] for x in prior['skipped']};assert len(r['results'])==5;patterns={8:set(),16:set()}
 for line in json.loads(gzip.decompress((ROOT/'training/research-archives/studio-loeillet-v225/candidates.json.gz').read_bytes())):
  seq=[x['pitch'] for x in line['notes']];d=tuple(b-a for a,b in zip(seq,seq[1:]))
  for n in patterns:patterns[n].update(d[i:i+n] for i in range(len(d)-n+1))
 checks=[]
 for item in r['results']:
  path=ROOT/item['path'];assert sha(path)==item['sha256'];assert not item['named_hits'];assert item['window_match_counts']['16']==0
  if not path.name.endswith('.jsonl.gz'):continue
  counts={'8':0,'16':0};records=0
  def check(p,last=False):
   for n in patterns:
    positions=[len(p)-n-1] if last and len(p)>=n+1 else [] if last else range(len(p)-n)
    for i in positions:
     q=p[i:i+n+1]
     if tuple(b-a for a,b in zip(q,q[1:])) in patterns[n]:counts[str(n)]+=1
  def pitch(e):return e.get('pitch',e.get('pitch_midi'))
  def walk(obj):
   if isinstance(obj,dict):
    if isinstance(obj.get('observed'),list) and isinstance(obj.get('target'),dict):
     tail=[]
     for e in obj['observed']:
      v=pitch(e)
      if type(v) is int and 0<=v<=127:tail.append(v)
      else:tail=[]
     t=pitch(obj['target'])
     if type(t) is int and 0<=t<=127:check(tail+[t],last=True)
    for key,v in obj.items():
     if key=='pitches' and isinstance(v,list):check(v)
     else:walk(v)
   elif isinstance(obj,list):
    if obj and all(isinstance(e,dict) and ('pitch' in e or 'pitch_midi' in e) for e in obj):
     seq=[]
     for e in obj:
      v=pitch(e)
      if type(v) is int and 0<=v<=127:seq.append(v)
      else:check(seq);seq=[]
     check(seq)
    else:
     for e in obj:walk(e)
  with gzip.open(path,'rt') as f:
   for line in f:
    if line.strip():walk(json.loads(line));records+=1
  assert counts==item['window_match_counts'];checks.append(dict(path=item['path'],records=records,counts=counts))
 out=dict(complete=True,five_artifact_hashes_verified=True,all_five_size_skips_parsed=True,independent_jsonl_replays=checks,files_with_recognized_pitch_arrays=sum(x['recognized_pitch_values']>0 for x in r['results']),files_without_supported_pitch_arrays=[x['path'] for x in r['results'] if not x['recognized_pitch_values']],optimizer_updates=0,models_loaded=False,fresh_blind_certified=False,limitations='Two diagnostic files have no supported raw-pitch arrays. No independent full JSON replay for other three files, no universal schema or historical lineage certification.')
 (ROOT/'training/reports/studio-large-lineage-v228-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
