"""Explicit personal TRAIN admission of five verified solo-source groups."""
import collections
import gzip
import hashlib
import json
from fractions import Fraction as Q
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];R=ROOT/'training/reports';A=ROOT/'training/research-archives/solo-expansion-v339'
SPECS=[('studio-solo-flute-v239',None),('studio-horn-spans-v251',None),('studio-repertoire-v205','SittH:Op32:complete-collection-all-editions'),('studio-clarinet-v250',None)]
GROUPS={'BachCPE:Wq132-H562','QuantzJJ:Capricio:Gieddes-I17-mu6310.0860','KoppraschG:Op6:complete-collection','SittH:Op32:complete-collection-all-editions','CavalliniE:ThirtyCaprices:complete-collection-all-editions'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def freeze(p,v):
 if p.exists():assert json.loads(p.read_text())==v
 else:write(p,v)
def rational(value):
 q=Q(str(value)).limit_denominator(15360);assert abs(float(q)-value)<1e-9;return str(q)
def main():
 A.mkdir(exist_ok=True);protected=set(json.loads((R/'studio-midi-task-v196.json').read_text())['protected_groups']);assert GROUPS.isdisjoint(protected)
 verification_paths=[R/name for name in ['studio-solo-flute-v239-verification.json','studio-horn-spans-v251-verification.json','studio-clarinet-v249-v250-verification.json','studio-repertoire-v205-verification.json']]
 for p in verification_paths:
  proof=json.loads(p.read_text())
  if p.name=='studio-repertoire-v205-verification.json':assert proof['source_files_and_compiler_MIDI_hashes_verified'] and proof['group_disjoint'] and proof['verified_exact_targets']==8831
  else:assert proof['complete']
 raw=[];sources=[];excluded=collections.Counter()
 for folder,only in SPECS:
  path=ROOT/'training/research-archives'/folder/'candidates.json.gz';data=json.loads(gzip.decompress(path.read_bytes()))
  sources.append(dict(path=str(path.relative_to(ROOT)),sha256=sha(path)))
  for line in data:
   if only is not None and line['group']!=only:excluded[line['group']]+=1;continue
   assert line['group'] in GROUPS;assert len(line['notes'])==len(line['targets'])+1
   notes=[]
   for j,n in enumerate(line['notes']):
    duration=rational(n['duration_beats']) if j==0 else line['targets'][j-1]['duration_quarters']
    wait='0' if j==0 else line['targets'][j-1]['silence_quarters']
    assert abs(float(Q(duration))-n['duration_beats'])<1e-9 and Q(duration)>0 and Q(wait)>=0
    if j:
     previous=line['notes'][j-1];t=line['targets'][j-1]
     assert t['source_current_index']==j-1 and t['source_target_index']==j and t['pitch']==n['pitch'] and t['pitch_interval']==n['pitch']-previous['pitch']
     assert abs(float(Q(t['onset_delta_quarters']))-(n['start_beat']-previous['start_beat']))<1e-9
     assert abs(float(Q(wait))-(n['start_beat']-previous['start_beat']-previous['duration_beats']))<1e-9
    notes.append(dict(pitch=n['pitch'],velocity=n['velocity'],duration_quarters=str(Q(duration)),wait_quarters=str(Q(wait))))
   for target in range(1,len(notes)):
    run=1
    for j in range(target-2,-1,-1):
     if notes[j]['pitch']!=notes[target-1]['pitch']:break
     run+=1
    kind=('repeat_continue' if notes[target]['pitch']==notes[target-1]['pitch'] else 'repeat_exit') if run>=3 else 'background'
    raw.append(dict(group=line['group'],line=line['line'],source_archive=sources[-1]['path'],license=line['source_edition_license'],target_index=target,kind=kind,input=notes[max(0,target-16):target],target=notes[target]))
 counts=collections.Counter(r['group'] for r in raw);assert sum(counts.values())==19783 and set(counts)==GROUPS
 original=json.loads((ROOT/'training/research-archives/macro-notes-v323/train-vocabulary.json').read_text());vocab={k:list(v) if isinstance(v,list) else v for k,v in original.items()}
 for name,field in [('duration_quarters','duration_quarters'),('wait_quarters','wait_quarters')]:
  existing={Q(s) for s in vocab[name]};extra={Q(r['target'][field]) for r in raw}-existing
  vocab[name].extend(str(q) for q in sorted(extra))
 dataset=A/'positions.json.gz';payload=gzip.compress(json.dumps(raw,separators=(',',':')).encode(),mtime=0)
 if dataset.exists():assert dataset.read_bytes()==payload
 else:dataset.write_bytes(payload)
 freeze(A/'train-vocabulary.json',vocab)
 protocol=dict(date='2026-11-26',preflight_correction='First preparation accidentally copied source-description string to a character list; no model loaded/updated. First script/protocol/vocabulary retained, dataset bytes unchanged; semantic token lists unchanged. Added explicit Sitt verification-report check.',scope='Personal-research TRAIN-only reuse/admission, not new repertoire or fresh holdout. Entire collections/all editions remain TRAIN; never split their other movements into DEV.',
  groups=sorted(GROUPS),sources=sources,verification_reports=[dict(path=str(p.relative_to(ROOT)),sha256=sha(p)) for p in verification_paths],
  excluded_groups=dict(excluded),protected_groups_disjoint=True,
  source_contract='CPE/Quantz and Kopprasch use previously verified contiguous tie-free notation-observer spans with default velocity; Sitt/Cavallini use whole accepted monophonic compiled performance outputs. Mixed observation contracts disclosed; no source-symbol/performance equivalence or aesthetic-gold claim. All source rational durations/gaps/concert pitches preserved. No cross-span stitching, extra terminal successor or removal of chords/grace attacks.',
  rights='Original BY-SA2.5/3 editions and PD-declared Cavallini headers/credits remain archived. Explicitly personal research, no production/commercial-weight clearance. Earlier source exposure/transfer evaluation known; no newly-blind claim. Sitt TRAIN-candidate now explicitly admitted, Arban reserved outputs excluded.',
  vocabulary='Append only classes present in these new TRAIN targets; preserve original18duration/11wait semantic row IDs. No DEV labels used for class selection. Both controls/candidates share union. New output rows initialize weight0/bias-8, new duration embedding0; full initial state archived.',
  positions_sha256=sha(dataset),vocabulary_sha256=sha(A/'train-vocabulary.json'),implementation_sha256=sha(Path(__file__)),positions=len(raw),counts=dict(counts),models_loaded=False,optimizer_updates=0,installed=False)
 freeze(R/'solo-expansion-v339-protocol.json',protocol)
 metadata=Path('/workspace/solo-metadata-finished-v339.txt')
 if metadata.exists():
  destination=A/'mutopia-instrument-metadata.txt';destination.write_bytes(metadata.read_bytes())
  write(R/'solo-expansion-v339-inventory.json',dict(revision='2144afd6f52d56c5b6995b8b589ef1268b3139f0',repository='https://github.com/MutopiaProject/MutopiaProject',metadata_sha256=sha(destination),scope='Completed literal single-line instrument-header grep over all .ly/.ily at pinned revision, not exhaustive music-role discovery.73exact single-instrument header entries include duplicated parts/accompanied works, not73admitted solo works. The five admitted groups come from prior verified archives, not metadata alone.',optimizer_updates=0))
 print('PREPARED',len(raw),dict(counts),'vocab',{k:len(vocab[k]) for k in ('duration_quarters','wait_quarters')},'excluded',dict(excluded),flush=True)
if __name__=='__main__':main()
