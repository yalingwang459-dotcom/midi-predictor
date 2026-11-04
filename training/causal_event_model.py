"""Direct event prediction with causal attention and observed meter/phase."""
import torch
from .capacity_note_model import CapacityNoteModel
from .temporal_note_model import features
from .native_note_records import unpack_record

def event_batch(rows):
 xs=[];ys=[];valid=[]
 for row in rows:
  notes,target=unpack_record(row);notes=notes[-64:];timing=row['observed_timing'][-64:];events=notes+[target]
  labels=[[b[2],b[0]-a[0]-a[3],b[3],min(15,b[4]//8)] for a,b in zip(events,events[1:])]
  if any(not (0<=p<=127 and 0<=g<=768 and 1<=d<=768 and 0<=v<=15) for p,g,d,v in labels):raise ValueError('Invalid source event target')
  xs.append(features(notes,timing,64));ys.append(labels+[[0,0,1,0]]*(64-len(labels)));valid.append([True]*len(labels)+[False]*(64-len(labels)))
 return torch.tensor(xs),torch.tensor(ys),torch.tensor(valid)
class CausalEventModel(CapacityNoteModel):
 def forward(self,x,all_positions=False):
  lengths=(x[:,:,2]>0).sum(-1)
  if (lengths==0).any():raise ValueError('Empty observed context')
  embedded=torch.cat([layer(x[:,:,i]) for i,layer in enumerate((self.pitch,self.interval,self.duration,self.gap,self.velocity))],-1)
  embedded=embedded+self.timing_projection(torch.cat((self.meter(x[:,:,5]),self.phase(x[:,:,6])),-1));embedded=self.input_projection(embedded)+self.positions
  count=x.shape[1];mask=torch.triu(torch.ones(count,count,dtype=torch.bool,device=x.device),diagonal=1);padding=torch.arange(count,device=x.device)[None,:]>=lengths[:,None]
  h=self.norm(self.encoder(embedded,mask=mask,src_key_padding_mask=padding));z=[self.absolute_pitch(h),*[head(h) for head in self.event_heads]]
  if all_positions:return z
  return [v[torch.arange(len(x),device=x.device),lengths-1] for v in z]
