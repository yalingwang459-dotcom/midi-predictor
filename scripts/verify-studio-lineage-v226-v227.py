"""Inventory integrity and independent normalized-pitch memory-window replay."""
import gzip,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=ROOT/'training/reports/studio-source-lineage-v226-protocol.json';a=json.loads(p.read_text());r=json.loads((ROOT/'training/reports/studio-source-lineage-v226.json').read_text());assert sha(p)==r['protocol_sha256'];assert len(a['files'])==r['inventory_files'];assert len(r['scanned'])==r['parsed_artifacts'];assert sum(x['recognized_sequences'] for x in r['scanned'])==r['recognized_sequences']
 for f in a['files']:assert sha(ROOT/f['path'])==f['sha256'] and (ROOT/f['path']).stat().st_size==f['bytes']
 lines=json.loads(gzip.decompress((ROOT/'training/research-archives/studio-loeillet-v225/candidates.json.gz').read_bytes()));normalized={n:set() for n in (8,16)}
 for line in lines:
  pitches=[x['pitch'] for x in line['notes']]
  for n in normalized:
   for start in range(len(pitches)-n):
    q=pitches[start:start+n+1];normalized[n].add(tuple(v-q[0] for v in q))
 p2=ROOT/'training/reports/studio-numeric-memory-v227-protocol.json';b=json.loads(p2.read_text());s=json.loads((ROOT/'training/reports/studio-numeric-memory-v227.json').read_text());assert sha(p2)==s['protocol_sha256'];assert b['prior_report_sha256']==sha(ROOT/'training/reports/studio-source-lineage-v226.json')
 for item in s['files']:
  path=ROOT/item['path'];assert sha(path)==item['sha256'];data=json.loads(gzip.decompress(path.read_bytes()));counts={str(n):0 for n in normalized}
  for row in data:
   notes=row['context']+row['future'];pitches=[note[2] for note in notes]
   for n in normalized:
    for i in range(len(pitches)-n):
     q=pitches[i:i+n+1]
     if tuple(v-q[0] for v in q) in normalized[n]:counts[str(n)]+=1
  assert counts==item['window_match_counts'];assert len(data)==item['recognized_context_future_pairs']
 assert not r['named_source_hits'];assert all(x['window_match_counts']['16']==0 for x in r['pitch_interval_window_hits']);assert all(x['window_match_counts']['16']==0 for x in s['files'])
 out=dict(complete=True,inventory_files_hash_verified=len(a['files']),parsed_artifact_count=r['parsed_artifacts'],recognized_sequence_count=r['recognized_sequences'],numeric_memory_files_independently_replayed=len(s['files']),unique_numeric_memory_contents=len({x['sha256'] for x in s['files']}),all_numeric8_and16window_counts_reproduced_by_normalized_pitch_windows=True,reported_named_hits=0,reported16interval_hits=0,large_artifact_skips=r['skipped'],optimizer_updates=0,models_loaded=False,fresh_blind_certified=False,training_admitted=False,scope='Inventory and supplemental numeric matching independently verified. Does not independently re-run every v226schema parser or resolve skipped artifacts; finite screening only.')
 (ROOT/'training/reports/studio-lineage-v226-v227-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
if __name__=='__main__':main()
