"""Same parameters, genuine longer observed history; preserve last16 positional indexing."""
import math,torch
from fractions import Fraction as Q
from torch.nn.utils.rnn import pack_padded_sequence
from training.forecast_fusion_v363 import ForecastFusionModel
from training.observed_progress_v357 import array_progress,history_progress

class HistoryWindowModel(ForecastFusionModel):
 def __init__(self,vocab,seed,window):
  super().__init__(len(vocab['duration_quarters']),len(vocab['wait_quarters']),seed,'forecast');assert window in (16,64);self.window=window
 def encode_base(self,pitch,interval,numeric,lengths,progress=None):
  width=pitch.shape[1];positions=(torch.arange(width)[None]-(lengths[:,None]-16).clamp_min(0)).remainder(16);x=torch.cat([self.pitch_emb(pitch),self.interval_emb(interval),self.numeric(numeric)],-1);x=self.input(x).tanh()+self.position(positions);packed=pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False);_,h=self.rnn(packed)
  if progress is None:progress=array_progress(pitch,numeric,lengths)
  if not self.enabled:progress=torch.zeros_like(progress)
  return h[-1]+self.progress(progress)
def make(vocab,state,seed,window):
 m=HistoryWindowModel(vocab,seed,window);m.load_state_dict(state,strict=True);return m

def arrays(history,window):
 notes=history[-window:];p=torch.zeros(64,dtype=torch.long);i=torch.full((64,),255,dtype=torch.long);n=torch.zeros(64,3)
 for j,x in enumerate(notes):
  p[j]=x['pitch'];i[j]=255 if j==0 else x['pitch']-notes[j-1]['pitch']+127;n[j]=torch.tensor([math.log1p(float(Q(x['duration_quarters']))),0. if j==0 else math.log1p(float(Q(x['wait_quarters']))),x['velocity']/127])
 return dict(pitch=p,interval=i,numeric=n,lengths=torch.tensor(len(notes)),progress=history_progress(history)[0])
def source_features(rows,window):
 fs=[dict(arrays(x['input_full'],window),target=torch.tensor(x['positive'][0]['pitch'])) for x in rows];return {k:torch.stack([x[k] for x in fs]) for k in fs[0]}
