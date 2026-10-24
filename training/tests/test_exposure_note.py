import unittest
import torch
from torch import nn
from training.temporal_note_model import features
from training.exposure_note_model import self_feed_pitch,behavior_labels,ExposureNoteModel

class ConstantPitch(nn.Module):
    def __init__(self):super().__init__();self.seen=None
    def forward(self,x):
        self.seen=x.clone();lengths=(x[:,:,2]>0).sum(-1);last=x[torch.arange(len(x)),lengths-1,0]
        logits=torch.full((len(x),255),-1000.)
        logits[torch.arange(len(x)),70-last+127]=0
        return [logits]

class ExposureNoteTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):torch.set_num_threads(1)
    def example(self):
        x=torch.tensor([features([(0,0,60,12,80),(12,0,64,12,80)],[[14,0],[14,12]])])
        return x,torch.tensor([[130,0,12,10]]) # absolute next pitch67
    def test_pitch_context_changes_but_absolute_target_and_timing_stay(self):
        x,y=self.example();model=ConstantPitch();global_state=torch.get_rng_state().clone()
        xx,yy,count=self_feed_pitch(model,x,y,1.,torch.Generator().manual_seed(1))
        self.assertEqual(xx[0,1,0],70);self.assertEqual(xx[0,1,1],137)
        self.assertEqual(int(xx[0,1,0]+yy[0,0]-127),67)
        self.assertTrue(x[:,:,2:].equal(xx[:,:,2:]));self.assertTrue(y[:,1:].equal(yy[:,1:]))
        self.assertEqual(x[0,1,0],64);self.assertEqual(count,dict(attempted=1,changed=1))
        self.assertEqual(int((model.seen[:,:,2]>0).sum()),1) # model never sees replaced note or target
        self.assertTrue(model.training);self.assertTrue(global_state.equal(torch.get_rng_state()))
    def test_no_exposure_leaves_inputs_and_labels_identical(self):
        x,y=self.example();model=ConstantPitch();xx,yy,count=self_feed_pitch(model,x,y,0.,torch.Generator())
        self.assertTrue(x.equal(xx));self.assertTrue(y.equal(yy));self.assertIsNone(model.seen)
    def test_single_note_prefix_not_emptied(self):
        x=torch.tensor([features([(0,0,60,12,80)],[[14,0]])]);y=torch.tensor([[128,0,12,10]])
        model=ConstantPitch();_,_,count=self_feed_pitch(model,x,y,1.,torch.Generator())
        self.assertEqual(count['attempted'],0);self.assertIsNone(model.seen)
    def test_behavior_labels_are_observable_event_changes_not_phrase_ends(self):
        x,y=self.example();self.assertEqual(behavior_labels(x,y).tolist(),[[0,1,0]])
        y[0,0]=127;y[0,1]=3;y[0,2]=24
        self.assertEqual(behavior_labels(x,y).tolist(),[[1,0,3]])
    def test_auxiliary_outputs_do_not_change_next_event(self):
        x,_=self.example();model=ExposureNoteModel().eval()
        with torch.inference_mode():a=model(x);b,aux=model(x,return_behavior=True)
        self.assertTrue(all(p.equal(q) for p,q in zip(a,b)));self.assertEqual([z.shape[-1] for z in aux],[2,4,4])
