"""Close five size-limit skips with streaming JSON parsing."""
import gzip,json,hashlib,sys
from pathlib import Path
import ijson
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.streaming_pitch_overlap import scan_events

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 prior=ROOT/'training/reports/studio-source-lineage-v226.json';r=json.loads(prior.read_text());files=[dict(path=x['path'],sha256=sha(ROOT/x['path'])) for x in r['skipped']];pp=ROOT/'training/reports/studio-large-lineage-v228-protocol.json';protocol=dict(date='2026-11-21',prior_sha256=sha(prior),files=files,ijson_version=ijson.__version__,design='Streaming JSON/JSONL dictionaries with pitch/pitch_midi fields, direct pitches arrays and observed+target boundary. Retain at most17pitches per active array; no32MiB size skip. Same normalized9/17note-window overlap, case-insensitive source names. No model/optimizer, future-score inference or candidate admission.',limitations='Other numeric event schemas and binary/notation-only lineage remain unsupported. Generated traces not equivalent to training exposure; short pitch-only motifs not proof of copying.')
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:pp.write_text(json.dumps(protocol,indent=2)+'\n')
 lines=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-loeillet-v225/candidates.json.gz').read_bytes()));patterns={8:{},16:{}}
 for line in lines:
  p=[n['pitch'] for n in line['notes']]
  for n in patterns:
   for i in range(len(p)-n):
    q=p[i:i+n+1];patterns[n].setdefault(tuple(v-q[0] for v in q),[]).append(dict(line=line['line'],offset=i))
 results=[]
 for item in files:
  with gzip.open(ROOT/item['path'],'rb') as f:result=scan_events(ijson.basic_parse(f,multiple_values=True),patterns)
  results.append(dict(**item,**result));print(item['path'],result['window_match_counts'],result['recognized_pitch_values'],flush=True)
 out=dict(complete=True,protocol_sha256=sha(pp),results=results,size_limit_skips_closed=len(results),optimizer_updates=0,models_loaded=False,training_admitted=False,fresh_blind_certified=False,remaining_limits=protocol['limitations']);(ROOT/'training/reports/studio-large-lineage-v228.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
