"""Finite research trial admission, including previous vocal-pilot overlap check."""
import json,gzip,hashlib
from pathlib import Path
from collections import defaultdict
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def windows(line):
 ns=line['notes'];t=tuple((b['pitch']-a['pitch'],str(Q(str(a['duration_beats']))),str(Q(str(b['start_beat']))-Q(str(a['start_beat'])))) for a,b in zip(ns,ns[1:]))
 return {t[i:i+15] for i in range(len(t)-14)}
def main():
 rp=ROOT/'training/reports/studio-corpus-v276-admission.json';assert not rp.exists(),'Frozen admission'
 oldp=ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz';newp=ROOT/'training/research-archives/studio-expanded-v275/research-eligible-segments.json.gz';old=json.loads(gzip.decompress(oldp.read_bytes()));new=json.loads(gzip.decompress(newp.read_bytes()));proofpath=ROOT/'training/reports/studio-corpus-v275-verification.json';proof=json.loads(proofpath.read_text());assert proof['complete'] and proof['retained_targets_verified']==5662;assert {x['group'] for x in old}.isdisjoint({x['group'] for x in new});pool=defaultdict(set)
 for l in old:
  for w in windows(l):pool[w].add(l['group'])
 hits=[];quarantined=set()
 for i,l in enumerate(new):
  shared=set().union(*(pool[w] for w in windows(l) if w in pool))
  if shared:hits.append(dict(new_segment=i,new_group=l['group'],old_groups=sorted(shared)));quarantined.add(l['group'])
 retained=[l for l in new if l['group'] not in quarantined];assert retained
 protected=set(json.loads((ROOT/'training/reports/studio-midi-task-v196.json').read_text())['protected_groups']);assert {l['group'] for l in old+retained}.isdisjoint(protected)
 folder=ROOT/'training/research-archives/studio-corpus-v276';folder.mkdir(exist_ok=True);out=folder/'admitted-new-segments.json.gz';out.write_bytes(gzip.compress(json.dumps(retained,separators=(',',':')).encode(),mtime=0))
 r=dict(complete=True,old_vocal_sha256=sha(oldp),new_candidates_sha256=sha(newp),source_verification_sha256=sha(proofpath),admitted_sha256=sha(out),retained_targets=sum(len(l['targets']) for l in retained),retained_collections=len({l['group'] for l in retained}),old_vocal_exact16_overlap=hits,whole_group_quarantine=sorted(quarantined),research_training_admitted=True,production_admitted=False,music_quality_verified=False,license_scope='Pinned OpenScore source project declares CC0; accompanied vocal personal research only, not global clearance of underlying compositions or mixed prior weights.',limits='Adds explicit finite old-vocal-pilot16window check missing from earlier indexed-history screen. Same conservative canonical exclusion/group splits retained, not exhaustive alias/arrangement/near-duplicate clearance. No new reserved source/model queries.',optimizer_updates=0,installed=False);rp.write_text(json.dumps(r,indent=2)+'\n');print('ADMITTED research only',r['retained_targets'],'targets',r['retained_collections'],'groups; matches',len(hits))
if __name__=='__main__':main()
