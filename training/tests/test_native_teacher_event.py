import types,unittest
import torch
from training.native_teacher_event import next_native_event

class TokenizerFixture:
 def __init__(self):
  self.events={'note':['time1','time2','track','channel','pitch','velocity','duration']};self.event_ids={'note':0};self.bos_id=1;self.pad_id=2;self.max_token_seq=8;self.parameter_ids={};cursor=3
  for name,size in [('time1',128),('time2',16),('track',4),('channel',16),('pitch',128),('velocity',128),('duration',2048)]:self.parameter_ids[name]=list(range(cursor,cursor+size));cursor+=size
  self.vocab=cursor
 def event2tokens(self,event):return [0]*8

class ModelFixture:
 def __init__(self,tok):self.tok=tok;self.calls=0
 def __call__(self,x):self.calls=0;return torch.zeros(1,len(x[0]),4)
 def forward_token(self,hidden,x,cache):
  name=['event',*self.tok.events['note']][self.calls];self.calls+=1;z=torch.zeros(1,1,self.tok.vocab)
  if name=='event':z[0,0,0]=10
  else:
   value={'time1':0,'time2':0,'track':3,'channel':15,'pitch':77,'velocity':0,'duration':1000}[name];z[0,0,self.tok.parameter_ids[name][value]]=10
  return z

class NativeEventTests(unittest.TestCase):
 def engine(self):
  tok=TokenizerFixture();return types.SimpleNamespace(tokenizer=tok,model=ModelFixture(tok),device='cpu')
 def test_one_event_time_velocity_and_duration_masks_only(self):
  e=self.engine();event,q,end,note=next_native_event(e,[['note',0,0,1,0,77,80,8]],0,8)
  self.assertEqual(len(event),8);self.assertEqual(event[0],'note');self.assertEqual(event[3:5],[1,0]);self.assertEqual(note[2],77);self.assertGreaterEqual(note[0],8);self.assertTrue(1<=note[3]<=64);self.assertTrue(1<=note[4]<=127);self.assertEqual(end,note[0]+note[3])
 def test_no_hidden_repeat_limit(self):
  e=self.engine();events=[['note',0,0,1,0,77,80,8]];q=0;end=8
  for _ in range(24):
   event,q,end,note=next_native_event(e,events,q,end);events.append(event);self.assertEqual(note[2],77)
 def test_unrepresentable_rest_fails_explicitly(self):
  with self.assertRaises(ValueError):next_native_event(self.engine(),[],0,16*128)
