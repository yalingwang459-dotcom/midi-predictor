import unittest,torch
from training.tokenizer import tid,encode_events
from training.future_note_supervision import future_labels,FutureNoteModel
from training.exposure_note_model import ExposureNoteModel

class FutureTaskTests(unittest.TestCase):
 def row(self,song,pitches,times):
  events=[(round((t-times[0])*24),0,p,12,80) for t,p in zip(times,pitches)]
  tokens=[tid('BOS'),tid('CONDITION')]+encode_events(events[:-1])+[tid('TARGET')]
  return dict(song_id=song,context_notes=len(events)-1,target_start=len(tokens),tokens=tokens+encode_events(events[-1:])+[tid('EOS')],source_context_onsets=times[:-1],source_target_start=times[-1])
 def test_real_source_edges_only_and_missing_horizons_masked(self):
  rows=[self.row('a',[60,62,64],[0,.5,1]),self.row('a',[62,64,65],[.5,1,1.5]),self.row('a',[64,65,67],[1,1.5,2]),self.row('b',[60,62,64],[0,.5,1])]
  labels,p=future_labels(rows);self.assertEqual(labels[0].tolist(),[65,67,-100]);self.assertEqual(labels[3].tolist(),[-100]*3)
 def test_conflicting_successor_never_chosen_arbitrarily(self):
  rows=[self.row('a',[60,62,64],[0,.5,1]),self.row('a',[62,64,65],[.5,1,1.5]),self.row('a',[62,64,66],[.5,1,1.5])]
  y,p=future_labels(rows);self.assertEqual(y[0].tolist(),[-100]*3);self.assertEqual(p['conflicting_successors'],1)
 def test_future_heads_do_not_modify_main_scores(self):
  base=ExposureNoteModel().eval();m=FutureNoteModel(base.state_dict()).eval();x=torch.zeros(2,64,7,dtype=torch.long);x[:,:4,0]=60;x[:,:4,1]=127;x[:,:4,2]=12;x[:,:4,5]=14
  with torch.no_grad():
   for a,b in zip(base(x),m(x)):torch.testing.assert_close(a,b,atol=0,rtol=0)
  z,extra=m(x,True);loss=sum(torch.nn.functional.cross_entropy(a,torch.tensor([64,67])) for a in extra);loss.backward();self.assertTrue(any(p.grad is not None for p in m.rnn.parameters()))
  self.assertEqual(len(m(x)),4)
