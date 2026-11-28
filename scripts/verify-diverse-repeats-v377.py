"""Independent score-global onset reconstruction and full supplemental selection verification."""
import collections,gzip,hashlib,json
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=json.loads((R/'diverse-repeats-v377-protocol.json').read_text());r=json.loads((R/'diverse-repeats-v377-preparation.json').read_text());assert p['implementation_sha256']==sha(ROOT/'scripts/prepare-diverse-repeats-v377.py') and r['protocol_sha256']==sha(R/'diverse-repeats-v377-protocol.json');assert sha(R/'studio-corpus-v274.json')==p['source_audit_sha256'] and sha(R/'studio-corpus-v274-verification.json')==p['source_verification_sha256'];audit=json.loads((R/'studio-corpus-v274.json').read_text());ep=ROOT/'training/research-archives/studio-corpus-v274/events.json.gz';assert sha(ep)==p['events_sha256'];assert sha(ROOT/'training/research-archives/studio-corpus-v274/source-evidence.tar.gz')==audit['source_archive_sha256'];mp=ROOT/'training/research-archives/macro-notes-v323/rows.json.gz';assert sha(mp)==p['macro_sha256'];macro=json.loads(gzip.decompress(mp.read_bytes()));train={x['metadata']['work_group'] for x in macro if x['metadata']['domain']=='old' and x['metadata']['split']=='train'};dev={x['metadata']['work_group'] for x in macro if x['metadata']['split']=='development'};info={x['source']:x for x in audit['results']};data=json.loads(gzip.decompress(ep.read_bytes()));expected={};checked=0
 for score in data:
  s=info[score['source']]
  if s['collection_group'] not in train:continue
  assert s['eligible'] and s['collection_group'] not in dev and s['split']=='train_source_candidate_NOT_admitted'
  for si,segment in enumerate(score['segments']):
   if not segment:continue
   meter=segment[0]['meter'];width=Q(meter[0]*4,meter[1]);start=segment[0]['measure_index'];notes=[];lastend=None
   for e in segment:
    assert e['meter']==meter;time=(e['measure_index']-start)*width+Q(e['onset']);wait=Q(0) if lastend is None else time-lastend;assert wait>=0;notes.append(dict(pitch=e['pitch'],velocity=80,duration_quarters=str(Q(e['duration'])),wait_quarters=str(wait)));lastend=time+Q(e['duration'])
   for j in range(2,len(segment)):
    if segment[j-2]['pitch']!=segment[j-1]['pitch']:continue
    expected[(score['source'],si,j)]=(s,notes[max(0,j-16):j],notes[j]);checked+=1
 path=ROOT/'training/research-archives/diverse-repeats-v377'/r['archive'];assert sha(path)==r['sha256'];rows=json.loads(gzip.decompress(path.read_bytes()));assert len(rows)==len(expected)==2101;assert {(x['source'],x['segment'],x['target_index']) for x in rows}==set(expected);hist=collections.Counter();groups=collections.defaultdict(set)
 for x in rows:
  s,past,target=expected[x['source'],x['segment'],x['target_index']];assert x['input']==past and x['positive']==[target];assert x['group']==s['collection_group'] and x['score_sha256']==s['source_sha256'] and x['score_path']==s['path'];kind='repeat_continue' if target['pitch']==past[-1]['pitch'] else 'repeat_exit';assert x['kind']==kind;assert x['allowed_lengths']==[l for l in (2,4,8,16) if l<=len(past)];hist[kind]+=1
  for l in x['allowed_lengths']:groups[kind,l].add(x['group'])
 assert dict(hist)==r['counts'] and hist=={'repeat_continue':767,'repeat_exit':1334};assert all(len(v)>=2 for v in groups.values()) and all(len({x['group'] for x in rows if x['kind']==k})>=5 for k in hist);assert r['passes_coverage'];out=dict(complete=True,optimizer_updates=0,all_positions_and_source_contexts_verified=checked,independent_global_score_times_match_local_wait_reconstruction=True,all_scores_exact_existing_TRAIN_only=True,no_reserved_or_DEV_admission=True,source_evidence_archive_sha_verified=True,counts=dict(hist),collection_groups=len({x['group'] for x in rows}),source_role='vocal notation lines, not independent instrumental gold',installed=False);(R/'diverse-repeats-v377-verification.json').write_text(json.dumps(out,indent=2)+'\n');print('VERIFIED_DIVERSE',checked)
if __name__=='__main__':main()
