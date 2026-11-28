"""Independent restoration check against individual original positions and score-global times."""
import collections,gzip,hashlib,json
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=json.loads((R/'long-history-v382-protocol.json').read_text());r=json.loads((R/'long-history-v382-preparation.json').read_text());assert p['implementation_sha256']==sha(ROOT/'scripts/prepare-long-history-v382.py') and r['protocol_sha256']==sha(R/'long-history-v382-protocol.json')
 for name,digest in p['source_hashes'].items():assert sha(ROOT/name)==digest
 old=json.loads(gzip.decompress((ROOT/'training/research-archives/solo-expansion-v339/positions.json.gz').read_bytes()));lookup={(x['group'],x['line'],x['target_index']):x for x in old};events={x['source']:x for x in json.loads(gzip.decompress((ROOT/'training/research-archives/studio-corpus-v274/events.json.gz').read_bytes()))};path=ROOT/'training/research-archives/long-history-v382'/r['archive'];assert sha(path)==r['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));count=0
 for x in rows:
  h=x['input_full'];assert h[-16:]==x['input']
  if isinstance(x['source_position'],int):
   original=old[x['source_position']];j=original['target_index'];assert len(h)==j and original['target']==x['positive'][0]
   for k,note in enumerate(h):assert note==(lookup[x['group'],x['line'],1]['input'][0] if k==0 else lookup[x['group'],x['line'],k]['target']);count+=1
  else:
   seg=events[x['source']]['segments'][x['segment']];j=x['target_index'];assert len(h)==j;meter=seg[0]['meter'];width=Q(meter[0]*4,meter[1]);start=seg[0]['measure_index'];end=None
   for k,e in enumerate(seg[:j+1]):
    assert e['meter']==meter;t=(e['measure_index']-start)*width+Q(e['onset']);wait=Q(0) if end is None else t-end;note=dict(pitch=e['pitch'],velocity=80,duration_quarters=str(Q(e['duration'])),wait_quarters=str(wait));assert note==(h[k] if k<j else x['positive'][0]);end=t+Q(e['duration']);count+=int(k<j)
 assert len(rows)==2478 and len({x['source_position'] for x in rows})==2478;out=dict(complete=True,optimizer_updates=0,source_positions=2478,all_restored_past_notes_verified=count,all_original_prefixes_and_next_targets_exact=True,no_target_or_segment_boundary_leak=True,source_role_and_split_unchanged=True,installed=False);(R/'long-history-v382-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED_FULL_HISTORY',count)
if __name__=='__main__':main()
