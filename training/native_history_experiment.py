"""Research adapters for direct note histories; no desktop inference changes."""
from .indexed_note_data import IndexedNotes
from .native_note_records import batch,unpack_record
from .temporal_note_model import features
from .trajectory_diagnostics import trajectory_pattern_summary
import torch
class NativeIndex(IndexedNotes):
 def batch(self,ids):return batch([self.row(i) for i in ids])
class View:
 def __init__(self,index,ids):self.index=index;self.ids=ids;self.meta=[index.meta[i] for i in ids]
 def __len__(self):return len(self.ids)
 def batch(self,ids):return self.index.batch([self.ids[i] for i in ids])
@torch.inference_mode()
def rollout(m,row):
 m.eval();notes,_=unpack_record(row);timing=[list(t) for t in row['observed_timing']];events=[];labels=[]
 for _ in range(24):
  z=m(torch.tensor([features(notes,timing,64)]));delta=int(z[0].argmax())-127;pitch=notes[-1][2]+delta;gap=int(z[1][0,:49].argmax());dur=1+int(z[2][0,1:97].argmax());vel=min(127,int(z[3].argmax())*8+4);n=(notes[-1][0]+notes[-1][3]+gap,0,pitch,dur,vel);mid,phase=timing[-1];num=(mid-1)//4+1;den=(2,4,8,16)[(mid-1)%4];timing.append([mid,(phase+notes[-1][3]+gap)%(num*96//den)]);notes.append(n);events.append(n);labels.append([delta+127,gap,dur,vel//8])
 return dict(pattern=trajectory_pattern_summary(labels),pitches=[n[2] for n in events],gaps=[v[1] for v in labels],durations=[n[3] for n in events])
