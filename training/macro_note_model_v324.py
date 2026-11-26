"""Small complete-note predictor. No note-off sampling, pitch caps or repairs."""
import functools,gzip,json,math
from fractions import Fraction
from pathlib import Path
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence

class MacroNoteModel(nn.Module):
 def __init__(self,durations,waits):
  super().__init__();self.pitch_emb=nn.Embedding(128,48);self.interval_emb=nn.Embedding(256,24);self.numeric=nn.Sequential(nn.Linear(3,32),nn.Tanh());self.input=nn.Linear(104,128);self.position=nn.Embedding(16,128);self.rnn=nn.GRU(128,128,2,batch_first=True,dropout=.1);self.pitch=nn.Linear(128,128);self.interval=nn.Linear(128,255);self.next_pitch=nn.Embedding(128,128);self.duration=nn.Linear(128,durations);self.duration_emb=nn.Embedding(durations,128);self.wait=nn.Linear(128,waits)
 def encode(self,pitch,interval,numeric,lengths):
  x=torch.cat([self.pitch_emb(pitch),self.interval_emb(interval),self.numeric(numeric)],-1);x=self.input(x).tanh()+self.position(torch.arange(16))[None];packed=pack_padded_sequence(x,lengths,batch_first=True,enforce_sorted=False);_,h=self.rnn(packed);return h[-1]
 def heads(self,h,next_pitch,next_duration):
  c=h+self.next_pitch(next_pitch);return self.pitch(h),self.duration(c.tanh()),self.wait((c+self.duration_emb(next_duration)).tanh()),self.interval(h)
 def sample_heads(self,h,generator):
  p=int(torch.multinomial(self.pitch(h).softmax(-1)[0],1,generator=generator));c=h+self.next_pitch(torch.tensor([p]));d=int(torch.multinomial(self.duration(c.tanh()).softmax(-1)[0],1,generator=generator));w=int(torch.multinomial(self.wait((c+self.duration_emb(torch.tensor([d]))).tanh()).softmax(-1)[0],1,generator=generator));return p,d,w

@functools.lru_cache(None)
def qfloat(value):return float(Fraction(value))
def note_arrays(notes):
 notes=notes[-16:];p=torch.zeros(16,dtype=torch.long);i=torch.full((16,),255,dtype=torch.long);n=torch.zeros(16,3);previous=None
 for j,note in enumerate(notes):
  p[j]=note['pitch'];i[j]=255 if previous is None else note['pitch']-previous+127;wait=0. if j==0 else qfloat(note['wait_quarters']);n[j]=torch.tensor([math.log1p(qfloat(note['duration_quarters'])),math.log1p(wait),float(note['velocity'])/127]);previous=note['pitch']
 return p,i,n,len(notes)
def load_data(root):
 archive=root/'training/research-archives/macro-notes-v323';records=json.loads(gzip.decompress((archive/'rows.json.gz').read_bytes()));vocab=json.loads((archive/'train-vocabulary.json').read_text());dm={x:i for i,x in enumerate(vocab['duration_quarters'])};wm={x:i for i,x in enumerate(vocab['wait_quarters'])};p=[];inter=[];num=[];length=[];ys=[]
 for r in records:
  a,b,c,l=note_arrays(r['input']['notes']);p.append(a);inter.append(b);num.append(c);length.append(l);t=r['target'];ys.append([t['pitch'],dm.get(t['duration_quarters'],-1),wm.get(t['wait_quarters'],-1),t['interval_from_previous']+127])
 tensors=dict(pitch=torch.stack(p),interval=torch.stack(inter),numeric=torch.stack(num),lengths=torch.tensor(length),y=torch.tensor(ys));return records,vocab,tensors
def encode_batch(model,tensors,ids):return model.encode(tensors['pitch'][ids],tensors['interval'][ids],tensors['numeric'][ids],tensors['lengths'][ids])
def loss_batch(model,tensors,ids):
 y=tensors['y'][ids];assert bool((y>=0).all());h=encode_batch(model,tensors,ids);p,d,w,inter=model.heads(h,y[:,0],y[:,1]);f=nn.functional.cross_entropy;return f(p,y[:,0])+.25*(f(d,y[:,1])+f(w,y[:,2])+f(inter,y[:,3]))
def metrics(model,tensors,ids):
 was=model.training;model.eval();rows=[]
 with torch.inference_mode():
  for start in range(0,len(ids),256):
   idx=ids[start:start+256];y=tensors['y'][idx];h=encode_batch(model,tensors,idx);p,d,w,inter=model.heads(h,y[:,0],y[:,1]);rows.append((p,d,w,inter,y))
 logits=[torch.cat([r[j] for r in rows]) for j in range(5)];p,d,w,inter,y=logits;lp=p.log_softmax(-1);valid=y[:,2]>=0;out=dict(n=len(ids),correct=int((p.argmax(-1)==y[:,0]).sum()),pitch_nll=float(-lp[torch.arange(len(ids)),y[:,0]].mean()),duration_correct=int((d.argmax(-1)==y[:,1]).sum()),duration_teacher_nll=float(nn.functional.cross_entropy(d,y[:,1])),wait_correct_including_oov_as_wrong=int((w.argmax(-1)==y[:,2]).sum()),wait_oov=int((~valid).sum()),covered_wait_teacher_nll=float(nn.functional.cross_entropy(w[valid],y[valid,2])),interval_aux_correct=int((inter.argmax(-1)==y[:,3]).sum()))
 model.train(was);return out
