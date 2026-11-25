"""Resumable complete source-position permutations, never inferred target labels."""
import torch
class CompleteSourceSampler:
 def __init__(self,lines,seed):
  self.positions=[(li,i) for li,l in enumerate(lines) for i in range(len(l['targets']))]
  if not self.positions:raise ValueError('Empty source pool')
  self.generator=torch.Generator().manual_seed(seed);self.order=torch.empty(0,dtype=torch.long);self.cursor=0;self.epochs=0;self.draws=0
 def draw(self,count):
  if type(count) is not int or count<1:raise ValueError('Positive count required')
  result=[]
  for _ in range(count):
   if self.cursor==len(self.order):self.order=torch.randperm(len(self.positions),generator=self.generator);self.cursor=0;self.epochs+=1
   result.append(self.positions[int(self.order[self.cursor])]);self.cursor+=1;self.draws+=1
  return result
 def state_dict(self):return dict(generator=self.generator.get_state(),order=self.order.clone(),cursor=self.cursor,epochs=self.epochs,draws=self.draws,size=len(self.positions))
 def load_state_dict(self,state):
  if state['size']!=len(self.positions):raise ValueError('Source pool changed')
  order=state['order'];assert len(order) in (0,len(self.positions));assert len(order)==0 or torch.equal(order.sort().values,torch.arange(len(self.positions)))
  assert 0<=state['cursor']<=len(order);self.generator.set_state(state['generator']);self.order=order.clone();self.cursor=state['cursor'];self.epochs=state['epochs'];self.draws=state['draws']
