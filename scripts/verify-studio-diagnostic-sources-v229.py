"""Verify source chain hashes, complete linkage counts and actual archive metadata."""
import gzip,json,hashlib
from pathlib import Path
from collections import Counter
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 pp=ROOT/'training/reports/studio-diagnostic-sources-v229-protocol.json';p=json.loads(pp.read_text());r=json.loads((ROOT/'training/reports/studio-diagnostic-sources-v229.json').read_text());assert sha(pp)==r['protocol_sha256']
 for f in p['datasets']+p['diagnostics']:assert sha(ROOT/f['path'])==f['sha256']
 for path,h in p['generator_scripts'].items():assert sha(ROOT/path)==h
 for entry in r['source_inventory']:
  h=hashlib.sha256();works=Counter();count=0
  with gzip.open(ROOT/entry['path'],'rb') as f:
   for raw in f:
    h.update(raw)
    if raw.strip():q=json.loads(raw);works[q['canonical_work']]+=1;count+=1
  assert h.hexdigest()==entry['uncompressed_sha256'] and count==entry['rows'] and dict(works)==entry['works']
 for entry in r['results']:
  assert entry['counts']['records']==entry['counts']['resolved']==sum(entry['works'].values());assert not entry['counts'].get('unresolved') and not entry['unresolved_examples'];assert set(entry['linked_sources'])<={x['path'] for x in r['source_inventory']}
 assert r['all_source_fed_records_linked'] and not r['new_candidate_work_present_in_linked_names'];out=dict(complete=True,all_source_archive_rows_counted=sum(x['rows'] for x in r['source_inventory']),diagnostic_links_verified=sum(x['counts']['resolved'] for x in r['results']),source_archive_work_counts_and_uncompressed_hashes_reproduced=True,generator_script_and_diagnostic_hashes_verified=True,scope='Independent hashes/metadata/count verification; target/anchor linkage itself is the primary audit, not a second replay of all joins. No model ancestry or blind certification.',models_loaded=False,optimizer_updates=0,fresh_blind_certified=False)
 (ROOT/'training/reports/studio-diagnostic-sources-v229-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
if __name__=='__main__':main()
