import unittest,torch
from torch import nn
from training.event_history_training import continuation_loss

class RecordedModel(nn.Module):
 def __init__(self):super().__init__();self.logits=nn.Parameter(torch.zeros(255));self.seen=[]
 def forward(self,x):
  self.seen.append(x.detach().clone());n=len(x);pitch=self.logits[None,:].expand(n,-1);pitch=pitch+torch.nn.functional.one_hot(torch.full((n,),129),255)*10
  heads=[]
  for size,choice in ((769,6),(769,12),(16,9)):
   z=self.logits[0]+torch.zeros(n,size);z=z+torch.nn.functional.one_hot(torch.full((n,),choice),size)*10;heads.append(z)
  return [pitch,*heads]

class EventHistoryTrainingTests(unittest.TestCase):
 def fixture(self):
  x=torch.zeros(1,64,7,dtype=torch.long)
  for i,p in enumerate((60,61,63,64,66,68)):x[0,i]=torch.tensor([p,127 if i==0 else p-int(x[0,i-1,0])+127,24,0,8,14,i*24%96])
  return x,torch.tensor([[129,0,24,8]])
 def test_self_fed_inputs_ignore_all_withheld_source_attributes(self):
  x,y=self.fixture();changed=x.clone();changed[0,2:6,0]=80;changed[0,2:6,1]=233;changed[0,2:6,5]=23;changed[0,2:6,2]=36;changed[0,2:6,3]=12;changed[0,2:6,4]=4;changed[0,2:6,6]=7
  a=RecordedModel();b=RecordedModel();continuation_loss(a,x,y,4,True);continuation_loss(b,changed,torch.tensor([[100,12,36,4]]),4,True)
  for u,v in zip(a.seen,b.seen):torch.testing.assert_close(u,v)
  lengths=[int((u[:,:,2]>0).sum()) for u in a.seen];self.assertEqual(lengths,[2,2,3,3,4,4,5,5,6])
  self.assertEqual(a.seen[2][0,2].tolist(),[63,129,12,6,9,14,54])
 def test_teacher_forcing_reveals_only_the_already_appended_true_event(self):
  x,y=self.fixture();a=RecordedModel();loss,counts=continuation_loss(a,x,y,4,False)
  torch.testing.assert_close(a.seen[2][0,2],x[0,2]);self.assertEqual(counts['supervised_steps'],5);self.assertEqual(counts['generated_events'],4);loss.backward();self.assertIsNotNone(a.logits.grad)
 def test_loss_and_inputs_do_not_mutate_source_and_mode_restored(self):
  x,y=self.fixture();original=x.clone();m=RecordedModel().eval();loss,_=continuation_loss(m,x,y,4,True);self.assertTrue(torch.isfinite(loss));self.assertFalse(m.training);torch.testing.assert_close(x,original)
 def test_invalid_horizon_or_empty_prefix_rejected(self):
  x,y=self.fixture()
  for steps in (0,25,6):
   with self.assertRaises(ValueError):continuation_loss(RecordedModel(),x,y,steps)

 def test_full_24_event_horizon_has_no_source_suffix_leak(self):
  x=torch.zeros(1,64,7,dtype=torch.long)
  for i in range(40):x[0,i]=torch.tensor([60,127,12,0,8,14,i*12%96])
  y=torch.tensor([[127,0,12,8]]);m=RecordedModel();loss,counts=continuation_loss(m,x,y,24,True)
  self.assertEqual(counts['generated_events'],24);self.assertEqual(counts['supervised_steps'],25);self.assertEqual(int((m.seen[0][:,:,2]>0).sum()),16);self.assertEqual(int(m.seen[-1][0,39,0]),108);self.assertTrue(torch.isfinite(loss))
