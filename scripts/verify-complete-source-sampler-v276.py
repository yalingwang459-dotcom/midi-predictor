"""Complete epoch, causal context and exact resume checks before training."""
import json,gzip,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from training.complete_source_sampler import CompleteSourceSampler
from training.midi_observation import runtime_window_notes
paths=['studio-expanded-v268/candidate-segments.json.gz','studio-corpus-v276/admitted-new-segments.json.gz'];old,new=[json.loads(gzip.decompress((ROOT/'training/research-archives'/p).read_bytes())) for p in paths];combined=old+new;positions={(li,i) for li,l in enumerate(combined) for i in range(len(l['targets']))};assert len(positions)==6728
s=CompleteSourceSampler(combined,276517);first=s.draw(6728);assert len(set(first))==6728 and set(first)==positions
s=CompleteSourceSampler(combined,276517);s.draw(613);state=s.state_dict();expected=s.draw(13000);restored=CompleteSourceSampler(combined,0);restored.load_state_dict(state);assert restored.draw(13000)==expected
repeat=0
for li,i in first:
 line=combined[li];ps=[n['pitch'] for n in line['notes']]
 if i>=3 and len(set(ps[i-3:i+1]))==1:
  repeat+=1
  for length in (16,32):
   ns,origin=runtime_window_notes(line['notes'],i,length,line['meter']);assert len(ns)>=4 and len({n['pitch'] for n in ns[-4:]})==1;assert line['targets'][i]['pitch_interval']==ps[i+1]-ps[i]
   future=line['notes'][:i+1]+[dict(pitch=1,start_beat=999999,duration_beats=99,velocity=1)];assert runtime_window_notes(future,i,length,line['meter'])==(ns,origin)
assert repeat==181
out=dict(complete=True,all6728targets_in_first_epoch=True,source181repeat_contexts_fully_visible=True,exact_sampler_resume_through_multiple_epochs=True,first_full_epoch_by_update=561,optimizer_updates=0)
(ROOT/'training/reports/studio-complete-sampler-v276-verification.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out))
