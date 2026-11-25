"""Freeze prospective adaptation split; reused source is not unseen-pretraining data."""
import collections,gzip,hashlib,json,sys
from pathlib import Path
from fractions import Fraction
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.notochord_event_prefix import encode_event_prefix

def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def signature(notes):
 p0=notes[0]['pitch'];t0=Fraction(str(notes[0]['start_beat']))
 return tuple((n['pitch']-p0,str(Fraction(str(n['start_beat']))-t0),str(Fraction(str(n['duration_beats'])))) for n in notes)
def main():
 paths=[ROOT/'training/research-archives/studio-expanded-v268/candidate-segments.json.gz',ROOT/'training/research-archives/studio-corpus-v276/admitted-new-segments.json.gz'];sources=[]
 for path in paths:sources.extend(json.loads(gzip.decompress(path.read_bytes())))
 groups=sorted({d['group'] for d in sources});splits={g:('validation' if int(hashlib.sha256(('v286:'+g).encode()).hexdigest(),16)%5==0 else 'train') for g in groups}
 # Full-group quarantine of train groups sharing exact transposition-normalized
 # 16-note rhythm/pitch windows with the prospective validation partition.
 val_windows=set()
 for d in sources:
  if splits[d['group']]=='validation':
   for i in range(len(d['notes'])-15):val_windows.add(signature(d['notes'][i:i+16]))
 quarantine=set()
 for d in sources:
  if splits[d['group']]=='train' and any(signature(d['notes'][i:i+16]) in val_windows for i in range(len(d['notes'])-15)):quarantine.add(d['group'])
 for g in quarantine:splits[g]='quarantine'
 rows=[];rejects=[]
 for li,d in enumerate(sources):
  notes=d['notes']
  for i,target in enumerate(d['targets']):
   assert notes[i+1]['pitch']==target['pitch']
   if i<2:continue
   chunk=notes[max(0,i-15):i+2];origin=Fraction(str(chunk[0]['start_beat']));chunk=[dict(n,start_beat=float(Fraction(str(n['start_beat']))-origin)) for n in chunk]
   try:
    enc=encode_event_prefix(chunk,len(chunk)-1,80,0)
   except (ValueError,KeyError) as e:
    rejects.append(dict(line=li,target=i,reason=str(e)));continue
   run=1
   for j in range(i-1,-1,-1):
    if notes[j]['pitch']!=notes[i]['pitch']:break
    run+=1
   kind=('repeat_continue' if notes[i+1]['pitch']==notes[i]['pitch'] else 'repeat_exit') if run>=3 else 'background'
   rows.append(dict(group=d['group'],split=splits[d['group']],line=li,target=i,kind=kind,preceding_same_run=run,notes=chunk,events=enc['events'],target_event_index=len(enc['events'])-2,source_target_pitch=notes[i+1]['pitch']))
 folder=ROOT/'training/research-archives/notochord-v286';folder.mkdir(exist_ok=True);dest=folder/'prospective-adaptation-rows.json.gz';dest.write_bytes(gzip.compress(json.dumps(rows,separators=(',',':')).encode(),mtime=0))
 counts={split:dict(collections.Counter(r['kind'] for r in rows if r['split']==split)) for split in ('train','validation','quarantine')}
 out=dict(complete=True,source_files=[dict(path=str(p.relative_to(ROOT)),sha256=digest(p)) for p in paths],group_split=splits,quarantined_train_groups=sorted(quarantine),rows=len(rows),counts=counts,rejected_native_contract=rejects,rows_sha256=digest(dest),split_scope='Prospective adaptation-only split; all source historically used in older model training. Notochord pretraining overlap unknown. Not independent final holdout, not newly collected instrumental melodies.',dedup_scope='Whole group hash split, then whole train-group quarantine for exact transposition-normalized 16-note pitch/rhythm windows shared with validation. Short/near duplicates and undocumented aliases unresolved.',rights='Existing finite OpenScore personal-research admission only, not checkpoint/corpus commercial clearance.',optimizer_updates=0,installed=False)
 assert {r['group'] for r in rows if r['split']=='train'}.isdisjoint({r['group'] for r in rows if r['split']=='validation'})
 (ROOT/'training/reports/notochord-v286-data.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items() if k not in ('group_split','rejected_native_contract')},indent=2))
if __name__=='__main__':main()
