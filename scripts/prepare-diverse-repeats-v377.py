"""Conservative supplemental admission: verified vocal lines in existing TRAIN groups only."""
import collections,gzip,hashlib,json
from pathlib import Path
from fractions import Fraction as Q
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports';A=ROOT/'training/research-archives/diverse-repeats-v377'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,x):p.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n')
def main():
 A.mkdir(exist_ok=True);audit=json.loads((R/'studio-corpus-v274.json').read_text());verification=json.loads((R/'studio-corpus-v274-verification.json').read_text());assert verification['complete'] and verification['candidate_only_no_reserved_bodies'];ep=ROOT/'training/research-archives/studio-corpus-v274/events.json.gz';assert sha(ep)==audit['events_sha256'];mp=ROOT/'training/research-archives/macro-notes-v323/rows.json.gz';macro=json.loads(gzip.decompress(mp.read_bytes()));groups={split:{r['metadata']['work_group'] for r in macro if r['metadata']['domain']=='old' and r['metadata']['split']==split} for split in ('train','development')};assert groups['train'].isdisjoint(groups['development']);protocol=dict(date='2026-11-28',optimizer_updates=0,implementation_sha256=sha(Path(__file__)),events_sha256=sha(ep),source_audit_sha256=sha(R/'studio-corpus-v274.json'),source_verification_sha256=sha(R/'studio-corpus-v274-verification.json'),macro_sha256=sha(mp),selection='ALL eligible v274 score segments whose exact raw collectiongroup is alreadyoldTRAIN; no alias expansion, new/reserved/DEV groupadmission or contentranking. Actual samepitch suffix>=2, next actualnote, alltargets includingcontinueandexit; authentic2/4/8/16views. Within/acrossadjacentmeasure waits fromnotatedonsets/meters; neverjoinsegments. Uniformvelocity80 declared notation contract. Voice source, notinstrumental/performancegold. Existing CC0editionaudit retained; no globalunderlyingcopyright/commercialclaim.',minimum_groups_per_kind=5,minimum_groups_per_kind_length=2,frozen_before_counts=True,installed=False);pp=R/'diverse-repeats-v377-protocol.json'
 if pp.exists():assert json.loads(pp.read_text())==protocol
 else:write(pp,protocol)
 data=json.loads(gzip.decompress(ep.read_bytes()));results={r['source']:r for r in audit['results']};out=[];selected=set();excluded=collections.Counter();seen=set()
 for score in data:
  info=results[score['source']];g=info['collection_group'];assert info['eligible'] and info['split']=='train_source_candidate_NOT_admitted'
  if g not in groups['train']:excluded['not_exact_existing_TRAIN_group']+=1;continue
  assert g not in groups['development'];selected.add(info['source'])
  for si,segment in enumerate(score['segments']):
   notes=[];previous=None
   for e in segment:
    dur=Q(e['duration']);assert dur>0 and 0<=e['pitch']<128
    if previous is None:wait=Q(0)
    elif e['measure_index']==previous['measure_index']:wait=Q(e['onset'])-Q(previous['onset'])-Q(previous['duration'])
    else:
     assert e['measure_index']==previous['measure_index']+1,'No skipped-measure stitching';wait=Q(previous['meter'][0]*4,previous['meter'][1])-Q(previous['onset'])-Q(previous['duration'])+Q(e['onset'])
    assert wait>=0;notes.append(dict(pitch=e['pitch'],velocity=80,duration_quarters=str(dur),wait_quarters=str(wait)));previous=e
   for j in range(2,len(notes)):
    if notes[j-2]['pitch']!=notes[j-1]['pitch']:continue
    key=(info['source'],segment[j]['measure_index'],segment[j]['note_index']);assert key not in seen;seen.add(key);kind='repeat_continue' if notes[j]['pitch']==notes[j-1]['pitch'] else 'repeat_exit';sid=f"v274:{info['source']}:segment{si}:target{j}";out.append(dict(source_position=sid,source=info['source'],segment=si,target_index=j,group=g,line=f"v274:{info['source']}:segment{si}",source_archive=str(ep.relative_to(ROOT)),license='OpenScore CC0 edition declaration; underlying composition not globally cleared',source_role='explicit lyric-bearing vocal line',score_path=info['path'],score_sha256=info['source_sha256'],kind=kind,input=notes[max(0,j-16):j],positive=[notes[j]],allowed_lengths=[l for l in (2,4,8,16) if l<=min(j,16)]))
 support={};counts=collections.Counter(r['kind'] for r in out)
 for kind in ('repeat_continue','repeat_exit'):
  support[kind]=dict(groups=sorted({r['group'] for r in out if r['kind']==kind}),length_groups={str(l):len({r['group'] for r in out if r['kind']==kind and l in r['allowed_lengths']}) for l in (2,4,8,16)})
 passed=all(len(x['groups'])>=5 and min(x['length_groups'].values())>=2 for x in support.values());path=A/'rows.json.gz';path.write_bytes(gzip.compress(json.dumps(out,separators=(',',':'),ensure_ascii=False).encode(),mtime=0));write(R/'diverse-repeats-v377-preparation.json',dict(complete=True,optimizer_updates=0,protocol_sha256=sha(pp),archive=path.name,sha256=sha(path),positions=len(out),counts=dict(counts),selected_eligible_scores=len(selected),actual_position_groups=len({r['group'] for r in out}),excluded_scores=dict(excluded),support=support,passes_coverage=passed,existing_TRAIN_groups_only=True,not_new_independent_corpus=True,installed=False));print('DIVERSE_SOURCE',len(out),dict(counts),'groups',len({r['group'] for r in out}),'PASS',passed)
if __name__=='__main__':main()
